import logging
import sys
import hydra
from omegaconf import DictConfig
from concurrent import futures
import grpc
from omegaconf import DictConfig, OmegaConf
from batchflow.core import batch
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc

import os
from threading import Lock
from batchflow.core.args import CacheConfig, DatasetConfig
from batchflow.core.batch_manager import BatchManager
from batchflow.core.batch import Batch, BatchCacheStatus
import json
from batchflow.core.utils import setup_logger
from google.protobuf import empty_pb2
import time
from batchflow.protos import worker_pb2
# ------------- Batch Manager Service -------------
class BatchFlowServicer(pb_grpc.BatchFlowServiceServicer):
    def __init__(self, 
                 dataset_cfg: DatasetConfig,
                 cache_cfg: CacheConfig,
                 logger: logging.Logger): 
        
        self.logger = logger
        self.cache_cfg = cache_cfg
    
        # NEW: dynamic worker registry
        self.worker_registry = {}

        self.batch_manager = BatchManager(
            logger=logger,
            dataset_cfg=dataset_cfg,
            cache_cfg=cache_cfg,
        )
        self.lock = Lock()
        
    def WorkerHeartbeat(self, request, context):
        try:
            self.logger.info(
                f"[Dispatcher] Heartbeat from {request.worker_address} "
                f"({request.num_workers} workers)"
            )

            # update worker registry
            self.worker_registry[request.worker_address] = {
                "num_workers": request.num_workers,
                "last_seen": int(time.time() * 1000),
            }

            # Tell batch manager to refresh WorkerClients from registry
            self.batch_manager.update_workers(self.worker_registry)
            return empty_pb2.Empty()

        except Exception as e:
            self.logger.error(f"Error handling worker heartbeat: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()

    def RegisterJob(self, request, context):
        with self.lock:
            try:
               job_id = self.batch_manager.register_job()
            except Exception as e:
                msg = f"Failed to register job: {e}"
                self.logger.error(msg, exc_info=True)
                return pb.RegisterJobResponse(job_id=None, error_message=msg)
            self.logger.info(f"Registered job {job_id}")
            return pb.RegisterJobResponse(job_id=job_id, error_message="")
        
    def GetDatasetInfo(self, request, context):
        try:
            dataset_info = self.batch_manager.dataset.get_details()
            if not dataset_info:
                msg = "Dataset information is not available."
                self.logger.warning(msg)
                return pb.DatasetInfo(name="", location="", num_samples=0, num_batches=0, cache_host="", cache_port=0, preprocesing_pipeline="")
            return pb.DatasetInfo(
                name=dataset_info["name"],
                location=dataset_info["path"],
                num_samples=dataset_info["num_samples"],
                num_batches=dataset_info["num_batches"],
                transform_pipeline=dataset_info["transform_pipeline"],
                use_compression=dataset_info["use_compression"],

            )
        except Exception as e:
            self.logger.error(f"Error retrieving dataset info: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.DatasetInfo(name="", location="", num_samples=0, num_batches=0, cache_host="", cache_port=0, preprocesing_pipeline="")
        

        
    # Normal path: trainer consumed the batch successfully
    def NotifyBatchConsumed(self, request, context):
        
        job_id = request.job_id
        batch_id = request.batch_id
        worker_address = request.worker_address

        self.logger.info(f"[Job {job_id}] Batch {batch_id} consumed by trainer (worker={worker_address})")
        # Mark batch as consumed in job manager
        self.batch_manager.mark_batch_consumed_by_job(job_id, batch_id)
        return empty_pb2.Empty() 
    
     # Error path: trainer couldn’t consume assigned batch
    def ReportBatchUnavailable(self, request, context):
        job_id = request.job_id
        batch_id = request.batch_id
        worker_address = request.worker_address
        reason = request.reason

        self.logger.warning(
            f"[Job {job_id}] Batch {batch_id} reported unavailable from worker {worker_address}: {reason}")

        # Dispatcher strategy: requeue the batch or drop it
        # Example 1: Requeue for retry
        self.batch_manager.mark_consumption_failed_for_job(job_id, batch_id)

        return empty_pb2.Empty()


    def ReportTrainingMetrics(self, request, context):
        try:
            self.batch_manager.report_training_metrics(
                job_id=request.job_id,
                wait_for_data_time=[request.wait_for_data_time],
                gpu_time=[request.gpu_processing_time]
            )

            return empty_pb2.Empty()
        except Exception as e:
            self.logger.error(f"Error reporting training metrics: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()

    def GetNextBatch(self, request, context):
        try:
            self.logger.debug(f"Received request for next batch for job {request.job_id}")
            next_batch, dataset_prefix, transform_pipeline_json, use_compression = self.batch_manager.assign_next_batch_to_job(request.job_id)
            next_batch:Batch = next_batch

            if next_batch is not None:
                  # Build response with batch metadata
                return pb.NextBatchResponse(
                    batch=pb.Batch(
                            batch_id=next_batch.batch_id,
                            samples=[pb.Sample(uri=s[0], label=s[1]) for s in next_batch.samples],
                            transform_pipeline=transform_pipeline_json,
                            cache_status=next_batch.cache_status.name  # Convert enum to string
                        ),
                    dataset_path=dataset_prefix,
                    use_compression=use_compression,
                    worker_address=next_batch.assigned_worker,  
                    redis_host=self.cache_cfg.cache_host or "",
                    redis_port=str(self.cache_cfg.cache_port) or "",
                    error_message=""
                )   
            else:
                # No batch could be assigned
                self.logger.warning(f"No batch available for job {request.job_id}")

                return pb.NextBatchResponse(
                    batch = None,
                    dataset_path="",
                    use_compression=False,
                    worker_address="",
                    redis_host=self.cache_cfg.cache_host or "",
                    redis_port=str(self.cache_cfg.cache_port) or "",
                    error_message="No batch available for the requested job." 
                )

        except Exception as e:
            self.logger.error(f"Error in GetNextBatch for job {request.job_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.NextBatchResponse(
                    batch = None,
                    dataset_path="",
                    use_compression=False,
                    worker_address="",
                    redis_host=self.cache_cfg.cache_host or "",
                    redis_port=str(self.cache_cfg.cache_port) or "",
                    error_message="No batch available for the requested job." 
                )

    
    def RequestEviction(self, request, context):
        batch_id = request.batch_id
        job_id = request.job_id
        self.logger.info(f"Received eviction request for batch {batch_id} from job {job_id}")
        try:
            evicted_batch_id = self.batch_manager.request_eviction(batch_id, job_id)
            if evicted_batch_id:
                self.logger.info(f"Evicted batch {evicted_batch_id} to make space for {batch_id}")
                return pb.EvictBatchResponse(success=True, evicted_batch_id=evicted_batch_id, message="")
            else:
                self.logger.warning(f"No batch was evicted for {batch_id}")
                return pb.EvictBatchResponse(success=False, evicted_batch_id="", message="No batch evicted")
        except Exception as e:
            self.logger.error(f"Error processing eviction request: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.EvictBatchResponse(success=False, evicted_batch_id="", message=str(e))
        

    def WorkerRequestBatch(self, request, context):
        """Handle worker requesting the next batch to build/cache."""
        worker_id = request.worker_id
        self.logger.debug(f"Worker {worker_id} requested a new batch task")
        try:
            batch = None

            # Ask the prefetch manager for the next task
            batch, dataset_path, transform_pipeline_json, use_compression = self.batch_manager.prefetch_manager.get_next_batch_for_prefetch_worker(worker_id)
            
            if not batch:
                # No work available right now → return empty task
                return pb.WorkerRequestBatchResponse(
                    batch_available=False
                )
            
             # Build response with batch metadata
            return pb.WorkerRequestBatchResponse(
                batch=pb.Batch(
                        batch_id=batch.batch_id,
                        samples=[pb.Sample(uri=s[0], label=s[1]) for s in batch.samples],
                        transform_pipeline=transform_pipeline_json,
                        cache_status=batch.cache_status.name  # Convert enum to string
                    ),
                cache_on_miss=False,
                dataset_path=dataset_path,
                use_compression=use_compression,
                batch_available=True
            )
        
        except Exception as e:
            self.logger.error(f"Error in WorkerRequestBatch: {e}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return pb.WorkerRequestBatchResponse(
                batch_available=False)
    
    def PrefetchBatchResult(self, request, context):
        """Dispatcher receives prefetch completion report from a worker."""
        worker_address = request.worker_id
        batch_id = request.batch_id
        cache_status = request.cache_status
        build_time = request.build_time

        self.logger.info(f"[Dispatcher] Prefetch result for batch {batch_id}, build_time={build_time:.2f}s")
        
        try:
            status_str = pb.CacheStatus.Name(cache_status)
            self.logger.info(
                f"[Dispatcher] Worker {worker_address} reported prefetch result "
                f"for batch {batch_id}: {status_str}"
            )

            # Update internal batch manager state
            self.batch_manager.notify_is_batched_cached(
                batch_id=batch_id,
                is_cached=status_str == 'CACHED',
                worker_address=worker_address
            )

            return empty_pb2.Empty()

        except Exception as e:
            self.logger.error(f"[Dispatcher] Error handling PrefetchBatchResult: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()

    # def PrepareBatchForJobResult(self, request, context):
    #     worker_address = request.worker_id
    #     batch_id = request.batch_id
    #     cache_status = request.cache_status

    #     try:
    #         status_str = worker_pb2.CacheStatus.Name(cache_status)
        
    #         # Update internal batch manager state
    #         self.batch_manager.notify_is_batched_cached(
    #             batch_id=batch_id,
    #             is_cached=status_str == 'CACHED',
    #             worker_address=worker_address
    #         )
    #         return empty_pb2.Empty()
    #     except Exception as e:
    #         self.logger.error(f"[Dispatcher] Error handling PrepareBatchForJobResult: {e}", exc_info=True)
    #         context.set_details(str(e))
    #         context.set_code(grpc.StatusCode.INTERNAL)
    #         return empty_pb2.Empty()



        
    

def load_all_datasets():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.join(script_dir, "../conf/dataset")
    datasets = []
    for fname in os.listdir(config_dir):
        if fname.endswith(".yaml"):
            ds_cfg = OmegaConf.load(os.path.join(config_dir, fname))
            datasets.append(ds_cfg)
    return datasets


@hydra.main(config_path="./conf", config_name="config", version_base="1.1")
def serve(cfg: DictConfig):
    logger = setup_logger(name="disdl", log_file="disdl.log")
    logger.info("Starting Batch Flow Service")

    # Dispatcher settings
    grpc_host = cfg.dispatcher.host
    grpc_port = cfg.dispatcher.port
    max_threads = cfg.dispatcher.max_threads

    # Cache settings
    cache_cfg = CacheConfig(
        use_cache=cfg.cache.use_cache,
        cache_host=cfg.cache.host,
        cache_port=cfg.cache.port,
        cache_policy=cfg.cache.policy
    )
    # Dataset settings
    dataset_info = cfg.dataset
    dataset_cfg = DatasetConfig(
        name=dataset_info.get("name"),
        path=dataset_info.get("path"),
        type=dataset_info.get("type"),
        batch_size=dataset_info.get("batch_size"),
        num_partitions=dataset_info.get("num_partitions"),
        shuffle=dataset_info.get("shuffle"),
        drop_last=dataset_info.get("drop_last"),
        transform_pipeline=dataset_info.get("transform_pipeline", {}),
        trim_to_batches=dataset_info.get("trim_to_batches", None),
        max_sampling_lookahead=dataset_info.get("max_sampling_lookahead", 0),
        consider_bottleneck_sensitivity=dataset_info.get("consider_bottleneck_sensitivity", False),
        use_dynamic_partition_scheduling=dataset_info.get("use_dynamic_partition_scheduling", False),
        use_compression=dataset_info.get("use_compression", True),
        use_prefetching=dataset_info.get("use_prefetching", False)
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_threads))
    pb_grpc.add_BatchFlowServiceServicer_to_server(
        BatchFlowServicer(
            dataset_cfg=dataset_cfg,
            cache_cfg=cache_cfg,
            logger=logger
        ),
        server
    )
    server.add_insecure_port(f"[::]:{grpc_port}")
    server.start()
    logger.info(f"Server listening on {grpc_host}:{grpc_port}")

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.warning("⛔ Shutting down dispatcher...")
        server.stop(0)
    # Optionally, perform resource cleanup here

if __name__ == "__main__":
    serve()
