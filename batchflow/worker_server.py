import json
import logging
import os
import sys
import threading
import time
import io
from typing import Any, Dict, List, Optional, Tuple
from venv import logger

import grpc
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import torch
import torchvision.transforms as T
import lz4.frame
import redis
import hydra
from omegaconf import DictConfig
from google.protobuf.any_pb2 import Any as AnyMsg

# --- Project Imports ---
from batchflow.core.args import CacheConfig
from batchflow.protos import worker_pb2, worker_pb2_grpc
from batchflow.protos import batchflow_pb2, batchflow_pb2_grpc
from batchflow.core.s3helper import ImageFolderS3Loader
import multiprocessing
import time

from collections import OrderedDict
import threading

class FIFOCache(OrderedDict):
    def __init__(self, max_items=100):
        super().__init__()
        self.max_items = max_items
        self.lock = threading.Lock()

    def put(self, key, value):
        with self.lock:
            if key in self:
                self.move_to_end(key)
            self[key] = value
            if len(self) > self.max_items:
                self.popitem(last=False)  # FIFO eviction

    def get(self, key):
        with self.lock:
            return super().get(key)
        
    def __contains__(self, key):
        with self.lock:
            return key in self  #


# ------------------- Logging -------------------
def setup_logger(name: str,
                 log_file: str = "batchflow.log",
                 level=logging.INFO) -> logging.Logger:
    """Configure a logger with both console + file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.hasHandlers():
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File handler
        if log_file:
            fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


# ------------------- Transform Registry -------------------
class TransformRegistry:
    """Safe registry for torchvision transforms."""

    REGISTRY = {
        "Resize": T.Resize,
        "RandomCrop": T.RandomCrop,
        "ColorJitter": T.ColorJitter,
        "RandomHorizontalFlip": T.RandomHorizontalFlip,
        "RandomVerticalFlip": T.RandomVerticalFlip,
        "CenterCrop": T.CenterCrop,
        "Grayscale": T.Grayscale,
    }

    @classmethod
    def build(cls, config: Dict[str, Any]) -> T.Compose:
        transforms_list = []

        if "resize" in config:
            transforms_list.append(T.Resize(config["resize"]))

        for aug in config.get("augmentations", []):
            if isinstance(aug, str):
                aug_name, aug_args = aug, {}
            elif isinstance(aug, dict):
                aug_name, aug_args = next(iter(aug.items()))
            else:
                raise ValueError(f"Unsupported augmentation format: {aug}")

            if aug_name not in cls.REGISTRY:
                raise ValueError(f"Unsupported augmentation: {aug_name}")
            transforms_list.append(cls.REGISTRY[aug_name](**aug_args))

        transforms_list.append(T.ToTensor())

        if "normalize" in config:
            norm = config["normalize"]
            transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(transforms_list)


# ------------------- Batch Builder -------------------
class BatchBuilder:
    """Handles dataset loading, transformation, and batch creation."""

    @staticmethod
    def build_batch(
        batch_id: str,
        samples: List[Tuple[str, int]],
        transform_pipeline,
        dataset_prefix: str,
        use_compression: bool,
        use_dummy: bool = False):
        try:
            start_time = time.perf_counter()

            # samples = parse_samples(samples)

            if use_dummy:
                batch_size = len(samples) if samples else 4
                inputs = torch.randn(batch_size, 3, 224, 224)
                labels = torch.randint(0, 10, (batch_size,))
                return inputs, labels

            pipeline_cfg = (json.loads(transform_pipeline)if isinstance(transform_pipeline, str)else transform_pipeline)

            transforms = TransformRegistry.build(pipeline_cfg)

            loader = ImageFolderS3Loader(dataset_location=dataset_prefix,use_local_folder=False, num_workers=4)
            batch_samples = loader.load_samples(samples)

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda p: (transforms(p[0]), p[1]), batch_samples))
            batch_inputs, batch_labels = zip(*results)

            batch_inputs = torch.stack(batch_inputs)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)

            blob = Serializer.dump(batch_inputs, batch_labels, use_compression)

            elapsed_ms = int((time.perf_counter() - start_time) * 1000)

            return (batch_id, blob, elapsed_ms, True)   # True = success
        except Exception as e:
            logging.error(f"Batch build failed for {batch_id}: {e}", exc_info=True)
            return (batch_id, b"", elapsed_ms, False)



# ------------------- Serializer -------------------
class Serializer:
    """Handles compression and serialization of torch tensors."""

    # def __init__(self, tensor_format: str = "torch"):
    #     self.tensor_format = tensor_format
    @staticmethod
    def dump(inputs: torch.Tensor, labels: torch.Tensor, use_compression: bool) -> bytes:
        with io.BytesIO() as buf:
            torch.save((inputs, labels), buf)
            data = buf.getvalue()
        return lz4.frame.compress(data) if use_compression else data
    
    @staticmethod
    def load(stream: bytes, use_compression: bool = True):
        if use_compression:
            stream = lz4.frame.decompress(stream)
        with io.BytesIO(stream) as buf:
            return torch.load(buf, map_location="cpu")
        
# ------------------- Utilities -------------------
def parse_samples(sample_msgs) -> List[tuple]:
    """Convert proto Sample messages -> list of (uri, int(label))."""
    parsed = []
    for s in sample_msgs:
        try:
            parsed.append((s.uri, int(s.label)))
        except ValueError:
            parsed.append((s.uri, -1))  # fallback
    return parsed


class WorkerService(worker_pb2_grpc.WorkerServiceServicer):
    def __init__(self, worker_id, dispatcher_address, cache_cfg: CacheConfig, logger=None):
        self.worker_id = worker_id
        self.dispatcher_address = dispatcher_address
        self.logger = logger or logging.getLogger("worker_service")

        # Do NOT create grpc or redis connections yet
        self.channel = None
        self.dispatcher_stub = None

        #FIFIO local cache queue
        self.local_cache = FIFOCache(max_items=50)

        self.cache_cfg = cache_cfg
        self.cache_client = self._init_redis(cache_cfg)

        self.fetch_in_progress = set()

           # gRPC setup
        self._init_dispatcher()

        # worker loop
        self._stop_event = threading.Event()
        threading.Thread(target=self.worker_prefetch_entry, daemon=True).start()

        self.use_any_local_cached_batch = True

        # self.logger.info(f"[Worker {self.worker_id}] Spawned {self.num_subprocs} subprocesses.")

    def worker_prefetch_entry(self):
        self.logger.info(f"[Worker-{self.worker_id}] process started (pid={os.getpid()})")
        # Init connections inside this process
        channel = grpc.insecure_channel(self.dispatcher_address)
        dispatcher = batchflow_pb2_grpc.BatchFlowServiceStub(channel)

        # Now your loop can run safely
        while True:
            try:
                req = batchflow_pb2.WorkerRequestBatchRequest(worker_id=f"{self.worker_id}")
                resp = dispatcher.WorkerRequestBatch(req)
                if not resp or not resp.HasField("batch"):
                    self.logger.info(f"[Worker-{self.worker_id}] no work available, sleeping...")
                    time.sleep(5)
                    continue
                start_time = time.perf_counter()
                batch_id = resp.batch.batch_id

                self.logger.info(f"[Worker-{self.worker_id}] got work: {batch_id}")

                if batch_id in self.local_cache:
                    response = self._make_batch_build_response(batch_id, batchflow_pb2.CacheStatus.NOT_CACHED, start_time)
                
                elif self._batch_exists_in_redis(batch_id):
                    response = self._make_batch_build_response(batch_id, batchflow_pb2.CacheStatus.CACHED, start_time)
                else:
                    self.fetch_in_progress.add(batch_id)
                    #must create the batch
                    try:
                        batch_id, blob, elapsed_ms, success = BatchBuilder.build_batch(
                            resp.batch.batch_id,
                            parse_samples(resp.batch.samples),
                            resp.batch.transform_pipeline,
                            resp.dataset_path,
                            resp.use_compression,
                            resp.dataset_path == "dummy-dataset",
                        )

                        self.local_cache.put(batch_id, blob)
                        self.fetch_in_progress.remove(batch_id)

                        if resp.cache_on_miss and self.cache_client:
                            is_cached = self._try_cache_batch_redis(batch_id, blob)
                            status = batchflow_pb2.CacheStatus.CACHED if is_cached else batchflow_pb2.CacheStatus.NOT_CACHED
                        else:
                            status = batchflow_pb2.CacheStatus.NOT_CACHED

                        response = self._make_batch_build_response(batch_id, status, start_time)
                    except Exception as e:
                        self.logger.error(f"[Worker-{self.worker_id}] failed to build {batch_id}: {e}", exc_info=True)
                        response = self._make_batch_build_response(batch_id, batchflow_pb2.CacheStatus.FAILED, start_time)

                # Send response
                response = dispatcher.PrefetchBatchResult(response, timeout=30)

                self.logger.info(f"[Worker-{self.worker_id}] processed {batch_id}")
                
            except grpc.RpcError as e:
                self.logger.error(f"[Worker-{self.worker_id}] gRPC error: {e}")
                time.sleep(10)
            except KeyboardInterrupt:
                self.logger.info(f"[Worker-{self.worker_id}] shutting down")
                break
            except Exception as e:
                self.logger.error(f"[Worker-{self.worker_id}] failed: {e}", exc_info=True)
                time.sleep(5)

            except grpc.RpcError as e:
                self.logger.error(f"[Worker-{self.worker_id}] gRPC error: {e}")
                time.sleep(5)


    # --- Init helpers ---
    def _init_redis(self, cache_cfg: CacheConfig):
        if not cache_cfg.use_cache or self.cache_client is not None:
            return None
        try:
            client = redis.Redis(host=cache_cfg.cache_host, port=cache_cfg.cache_port)
            client.ping()
            self.logger.info(f"[Worker-{self.worker_id}] connected to Redis cache")
            return client
        except redis.RedisError as e:
            self.logger.warning(f"[Worker-{self.worker_id}] Redis disabled: {e}")
            return None

    def _init_dispatcher(self):
        self.channel = grpc.insecure_channel(self.dispatcher_address)
        self.dispatcher_stub = batchflow_pb2_grpc.BatchFlowServiceStub(self.channel)
        self.logger.info(f"[Worker {self.worker_id}] Connected to {self.dispatcher_address}")

    # --- Heartbeat ---
    def _heartbeat_loop(self):
        while not self._stop_event.is_set():
            try:
                req = batchflow_pb2.WorkerHeartbeatRequest(
                    worker_address=self.worker_id,
                    num_workers=self.num_subprocs,
                )
                self.dispatcher_stub.WorkerHeartbeat(req, timeout=10)
                self.logger.debug(f"[Worker {self.worker_id}] Heartbeat sent")
            except Exception as e:
                self.logger.warning(f"[Worker {self.worker_id}] Heartbeat failed: {e}")
            self._stop_event.wait(self.heartbeat_interval)

    # --- Cleanup ---
    def stop(self):
        self.logger.info(f"[Worker {self.worker_id}] Shutting down...")
        self._stop_event.set()

        if self.channel:
            self.channel.close()

        if self.cache_client:
            try:
                self.cache_client.close()
            except Exception:
                pass

        self.logger.info(f"[Worker {self.worker_id}] Shutdown complete")

    def _batch_exists_in_redis(self, batch_id: str) -> bool:
        """Check if a batch exists in Redis."""
        if self.cache_client:
            return self.cache_client.exists(batch_id) > 0
        return False

    # --- StreamBatch ---
    def StreamBatch(self, request, context):

        batch = request.batch
        batch_id = batch.batch_id

        if batch_id in self.local_cache:
            blob = self.local_cache.get(batch_id)

        elif self.use_any_local_cached_batch and len(self.local_cache) > 0:
            blob = next(iter(self.local_cache.values()))
    
        elif batch_id in self.fetch_in_progress:
            wait_start = time.perf_counter()
            while batch_id not in self.local_cache:
                if time.perf_counter() - wait_start > 10:
                    self.logger.warning(f"[Worker] Timeout waiting for batch {batch_id} to be ready")
                    break
                time.sleep(0.05)
            if batch_id in self.local_cache:
                blob = self.local_cache.get(batch_id)

        if not blob and self.cache_client:
            try:
                blob = self.cache_client.get(batch_id)
            except redis.RedisError as e:
                self.logger.error(f"[Worker] Redis error fetching {batch_id}: {e}")
                blob = None

        if not blob:
            batch_id, blob, elapsed_ms, success = BatchBuilder.build_batch(
                            batch_id,
                            parse_samples(batch.samples),
                            batch.transform_pipeline,
                            request.dataset_path,
                            request.use_compression,
                            request.dataset_path == "dummy-dataset")

        self.logger.info(f"[Worker] StreamBatch for {batch_id}")


        if not blob:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(f"Batch {batch_id} not found")
            return
        
        #if there ar no jobs associated with this batch after this job, remove it from local cache
        if len(self.local_cache[batch_id][1]) == 1 and self.local_cache[batch_id][1][0] == job_id:
            del self.local_cache[batch_id]

        chunk_size = 4 * 1024 * 1024
        for i in range(0, len(blob), chunk_size):
            yield worker_pb2.BatchData(
                tensor_chunk=blob[i: i + chunk_size],
                chunk_index=i // chunk_size,
                last_chunk=(i + chunk_size >= len(blob)),
                compression="lz4" if i == 0 else "",
            )
            
    def send_eviction_request(self, batch_key: str):
        """Ask coordinator for eviction and return response."""
        req = batchflow_pb2.EvictBatchRequest(batch_id=batch_key)
        resp = self.dispatcher_stub.RequestEviction(req)
        return resp

    def _try_cache_batch_redis(self, batch_key: str, data: bytes, max_retries: int = 1) -> bool:
        """ Try to cache a batch in Redis. If cache is full, request eviction via gRPC.
        Retries eviction+insert cycle up to max_retries times.
        """
        for attempt in range(max_retries + 1):  # total attempts = max_retries + 1
            try:
                self.cache_client.set(batch_key, data)
                self.logger.debug(f"Cached batch {batch_key} successfully")
                return True
            except Exception as e:
                err_str = str(e).lower()
                self.logger.warning(f"[Attempt {attempt}] Cache insert failed for {batch_key}: {e}")
                if "oom" in err_str or "memory" in err_str:
                    resp = self.send_eviction_request(batch_key)
                    if resp and getattr(resp, "did_evict_batch", False):
                        self.logger.info(
                            f"Coordinator evicted {resp.evicted_batch_id} to make space for {batch_key}"
                        )
                        continue  # retry insert
                    else:
                        msg = getattr(resp, "message", "no response")
                        self.logger.warning(f"Eviction denied/failed for {batch_key}: {msg}")
                        return False
                else:
                    self.logger.error(f"Non-eviction error inserting {batch_key}: {e}", exc_info=True)
                    return False
        # If loop exits without success
        self.logger.error(f"Failed to cache batch {batch_key} after {max_retries + 1} attempts.")
        return False

    # --- Helpers ---
    def _batch_in_cache(self, batch_id: str) -> bool:
        return self.cache_client and self.cache_client.exists(batch_id)


    def _make_batch_build_response(self, batch_id: str, status: batchflow_pb2.CacheStatus, start_time: float, job_id: Optional[str] = None):
        elapsed = time.perf_counter() - start_time
        return batchflow_pb2.BatchBuildResponse(
            worker_id=self.worker_id,
            job_id=job_id or "",
            batch_id=batch_id,
            cache_status=status,
            build_time=elapsed,
        )

    # def _make_prepare_response(self, batch_id, start_time, status):
    #     return worker_pb2.PrepareBatchForJobResponse(
    #         worker_id=self.worker_id,
    #         batch_id=batch_id,
    #         cache_status=status,
    #         build_time_ms=time.perf_counter() - start_time
    #     )



def launch_single_worker(cfg: DictConfig, port_offset: int):
    """Launch one gRPC WorkerService instance."""
    worker_port = cfg.worker.base_port + port_offset
    worker_id = f"{cfg.worker.host}:{worker_port}"
    dispatcher_addr = f"{cfg.dispatcher.host}:{cfg.dispatcher.port}"

    cache_cfg = CacheConfig(
        use_cache=cfg.cache.use_cache,
        cache_host=cfg.cache.host,
        cache_port=cfg.cache.port,
        cache_policy=cfg.cache.policy,
    )
    logger = setup_logger(f"worker_{worker_id}", log_file=cfg.logging.file, level=getattr(logging, cfg.logging.level))

    worker_service = WorkerService(
        worker_id=worker_id,
        dispatcher_address=dispatcher_addr,
        cache_cfg=cache_cfg,
        logger=logger,
    )
    #create a new logger for each worker

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=cfg.worker.max_threads))
    worker_pb2_grpc.add_WorkerServiceServicer_to_server(worker_service, server)
    listen_addr = f"{cfg.worker.host}:{worker_port}"
    server.add_insecure_port(listen_addr)
    server.start()

    logger.info(f"[Worker {worker_id}] Listening on {listen_addr}")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.warning(f"[Worker {worker_id}] Shutting down...")
        worker_service.stop()
        server.stop(0)


@hydra.main(config_path="./conf", config_name="config", version_base="1.1")
def serve(cfg: DictConfig):
    logger = setup_logger("worker_manager", log_file=cfg.logging.file, level=getattr(logging, cfg.logging.level))

    num_instances = cfg.worker.num_workers
    base_port = cfg.worker.base_port

    logger.info(f"Starting {num_instances} worker(s) from base port {base_port}...")

    processes = []
    for i in range(num_instances):
        p = multiprocessing.Process(target=launch_single_worker, args=(cfg, i), daemon=True)
        p.start()
        processes.append(p)
        time.sleep(0.5)  # stagger startup slightly to avoid Redis/gRPC races

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        logger.warning("⛔ Shutting down all workers...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.join()


# # ------------------- Entrypoint -------------------
# @hydra.main(config_path="./conf", config_name="config", version_base="1.1")
# def serve(cfg: DictConfig):
#     logger = setup_logger("worker", log_file=cfg.logging.file, level=getattr(logging, cfg.logging.level))

#     worker_id = f"{cfg.worker.host}:{cfg.worker.port}"
#     dispatcher_addr = f"{cfg.dispatcher.host}:{cfg.dispatcher.port}"

#     cache_cfg = CacheConfig(
#         use_cache=cfg.cache.use_cache,
#         cache_host=cfg.cache.host,
#         cache_port=cfg.cache.port,
#         cache_policy=cfg.cache.policy,
#     )

#     worker_service = WorkerService(
#         worker_id=worker_id,
#         dispatcher_address=dispatcher_addr,
#         cache_cfg=cache_cfg,
#         logger=logger,
#     )

#     server = grpc.server(futures.ThreadPoolExecutor(max_workers=cfg.worker.max_threads))
#     worker_pb2_grpc.add_WorkerServiceServicer_to_server(worker_service, server)
#     listen_addr = f"{cfg.worker.host}:{cfg.worker.port}"
#     server.add_insecure_port(listen_addr)
#     server.start()

#     logger.info(f"[Worker] Listening on {listen_addr}")
#     try:
#         server.wait_for_termination()
#     except KeyboardInterrupt:
#         logger.warning("[Worker] Shutting down...")
#         worker_service.stop()
#         server.stop(0)


if __name__ == "__main__":
    serve()
