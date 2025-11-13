import logging
import hydra
from concurrent import futures
import grpc
from omegaconf import DictConfig, OmegaConf
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc

import os
from batchflow.core.args import CacheConfig, DatasetConfig
from batchflow.core.batch_manager import BatchManager
from batchflow.core.utils import setup_logger
from google.protobuf import empty_pb2
# ------------- Batch Manager Service -------------
class BatchFlowServicer(pb_grpc.BatchFlowServiceServicer):
    def __init__(self, 
                 dataset_config: DatasetConfig,
                 cache_config: CacheConfig,
                 logger: logging.Logger):
        
        self.logger = logger
        self.cache_config = cache_config
        self.batch_manager = BatchManager(
            logger=logger,
            dataset_cfg=dataset_config,
            cache_cfg=cache_config,
            max_sampling_lookahead=dataset_config.max_sampling_lookahead
        )

    def JobCreate(self, request, context):
        try:
            dataset_name = request.dataset_name
            job_id = self.batch_manager.register_job(dataset_name)
        except Exception as e:
            msg = f"Failed to create job: {e}"
            self.logger.error(msg, exc_info=True)
            return pb.JobCreateResponse(job=None, message=msg)

        self.logger.info(f"Job created successfully: id={job_id}, dataset={dataset_name}")

        return pb.JobCreateResponse(job=pb.Job(id=job_id), message="")
    
    def GetDatasetDetails(self, request, context):
        try:
            name = request.dataset_name
            dataset_info = self.batch_manager.dataset.get_details()
            if not dataset_info:
                msg = "Dataset information is not available."
                self.logger.warning(msg)
                return pb.DatasetDetailsResponse(dataset=None, message=msg)
            
            return pb.DatasetDetailsResponse(
                dataset=pb.Dataset(
                    name=dataset_info["name"],
                    path=dataset_info["path"],
                    batch_size=dataset_info["batch_size"],
                    num_partitions=dataset_info["num_partitions"],
                    shuffle=dataset_info["shuffle"],
                    drop_last=dataset_info["drop_last"],
                    num_samples=dataset_info["num_samples"],
                    num_batches=dataset_info["num_batches"],
                    transform_pipeline=dataset_info["transform_pipeline"],
                    use_compression=dataset_info["use_compression"],
                    use_cache=self.cache_config.use_cache,
                    cache_host=self.cache_config.cache_host or "",
                    cache_port=self.cache_config.cache_port or 0,
                ), message=""
        )
        except Exception as e:
            self.logger.error(f"Error retrieving dataset details: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.DatasetDetailsResponse(dataset=None, message=str(e))  
    
    def JobNextBatch(self, request, context):
        job_id = request.job_id
        try:
            next_batch = self.batch_manager.select_batch_for_job(job_id)
            if not next_batch:
                return pb.JobNextBatchResponse(
                    batch=None,
                    message="No more batches available"
                )

            pb_batch = pb.Batch(
                batch_id=next_batch.batch_id,
                samples=[
                    pb.Sample(path=s[0], label=s[1])
                    for s in next_batch.samples
                ],
                cache_status=pb.BatchCacheStatus.Value(next_batch.cache_status.name)
            )

            self.logger.debug(f"Next batch retrieved for job {job_id}: {next_batch.batch_id}")

            return pb.JobNextBatchResponse(
                batch=pb_batch,
                message=""
            )
        except Exception as e:
            self.logger.error(f"Error retrieving next batch for job {job_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.JobNextBatchResponse(
                batch=None,
                cache_endpoint=None,
                message=str(e)
            )
        
    def JobAcknowledgeBatch(self, request, context):
        try:
            job_id = request.job_id
            batch_id = request.batch_id
            self.logger.debug(f"[Job {job_id}] completed Batch {batch_id}")
            # Mark batch as acknowledged in job manager
            self.batch_manager.mark_batch_acknowledged_by_job(job_id, batch_id)
            return empty_pb2.Empty()
        
        except Exception as e:
            self.logger.error(f"Error acknowledging batch for job {job_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()


    def JobReportMetrics(self, request, context):  
        try:
            self.batch_manager.update_job_performance_metrics(
                job_id=request.job_id,
                gpu_time=request.gpu_time,
                data_stall_time=request.data_stall_time,
                was_cache_hit=request.was_cache_hit
            )

            return empty_pb2.Empty()
        except Exception as e:
            self.logger.error(f"Error reporting training metrics: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()
    
    def WorkerNextBatch(self, request, context):
        worker_id = request.worker_id
        try:
            next_batch = self.batch_manager.select_batch_for_worker()
            if not next_batch:
                return pb.WorkerNextBatchResponse(
                    batch=None,
                    message="No more batches available"
                )

            pb_batch = pb.Batch(
                batch_id=next_batch.batch_id,
                samples=[
                    pb.Sample(path=s[0], label=s[1])
                    for s in next_batch.samples
                ],
                cache_status=pb.BatchCacheStatus.Value(next_batch.cache_status.name)
            )

            self.logger.debug(f"Next batch retrieved for worker {worker_id}: {next_batch.batch_id}")

            return pb.WorkerNextBatchResponse(
                batch=pb_batch,
                message=""
            )
        except Exception as e:
            self.logger.error(f"Error retrieving next batch for worker {worker_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.WorkerNextBatchResponse(
                batch=None,
                message=str(e)
            )
    
    def WorkerAcknowledgeBatch(self, request, context):
        try:
            worker_id = request.worker_id
            batch_id = request.batch_id
            batch_is_cached = request.batch_is_cached
            was_cache_hit = request.was_cache_hit
            creation_time = request.batch_creation_time
            self.logger.debug(f"[Worker {worker_id}] completed Batch {batch_id} (cached={batch_is_cached})")
            # Mark batch as acknowledged in job manager
            self.batch_manager.mark_batch_acknowledged_by_worker(worker_id, batch_id, batch_is_cached, was_cache_hit, creation_time)
            return empty_pb2.Empty()
        
        except Exception as e:
            self.logger.error(f"Error acknowledging batch for worker {worker_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()
    

def load_all_datasets():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.join(script_dir, "../conf/dataset")
    datasets = []
    for fname in os.listdir(config_dir):
        if fname.endswith(".yaml"):
            ds_cfg = OmegaConf.load(os.path.join(config_dir, fname))
            datasets.append(ds_cfg)
    return datasets


@hydra.main(config_path="../conf", config_name="config", version_base="1.1")
def serve(cfg: DictConfig):
    logger = setup_logger(name="disdl", 
                          log_file="disdl.log",
                          level=cfg.logging.level)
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
        use_prefetching=dataset_info.get("use_prefetching", False),
        enable_cross_job_batch_reuse=dataset_info.get("enable_cross_job_batch_reuse", True)
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_threads))
    pb_grpc.add_BatchFlowServiceServicer_to_server(
        BatchFlowServicer(
            dataset_config=dataset_cfg,
            cache_config=cache_cfg,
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
