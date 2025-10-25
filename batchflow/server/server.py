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
        )

    def JobCreate(self, request, context):
        try:
            job_name = request.job_name
            dataset_name = request.dataset_name
            job_id = self.batch_manager.register_job(job_name=job_name)
        except Exception as e:
            msg = f"Failed to create job: {e}"
            self.logger.error(msg, exc_info=True)
            return pb.JobCreateResponse(job=None, message=msg)

        self.logger.info(f"Job created successfully: id={job_id}, name={job_name}, dataset={dataset_name}")

        return pb.JobCreateResponse(job=pb.Job(id=job_id, name=job_name), message="")
    
    def JobAttach(self, request, context):
        try:
            job_id = self.batch_manager.attach_worker(request.job_name, request.worker_id)
            if not job_id:
                # If job doesn't exist yet, you can either:
                # 1) auto-create it here, OR
                # 2) return NOT_FOUND. I'll return NOT_FOUND to make rank-0 responsible for creation.
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details(f"Job '{request.job_name}' not found; create it first.")
                return pb.JobAttachResponse(job_id="", message="job not found")
            self.logger.info(f"JobAttach: name={request.job_name} <- worker={request.worker_id} (id={job_id})")
            return pb.JobAttachResponse(job_id=str(job_id), message="")
        except Exception as e:
            self.logger.error(f"JobAttach error: {e}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return pb.JobAttachResponse(job_id="", message=str(e))






    def GetDatasetInfo(self, request, context):
        try:
            name = request.dataset_name
            dataset_info = self.batch_manager.dataset.get_details(name=name)
            if not dataset_info:
                msg = "Dataset information is not available."
                self.logger.warning(msg)
                return pb.DatasetInfoResponse(dataset=None, message=msg)

            return pb.DatasetInfoResponse(
                dataset=pb.DatasetInfo(
                    name=dataset_info["name"],
                    path=dataset_info["path"],
                    batch_size=dataset_info["batch_size"],
                    num_partitions=dataset_info["num_partitions"],
                    shuffle=dataset_info["shuffle"],
                    drop_last=dataset_info["drop_last"],
                    num_samples=dataset_info["num_samples"],
                    num_batches=dataset_info["num_batches"],
                    transform_pipeline=dataset_info["transform_pipeline"],
                    use_compression=dataset_info["use_compression"]
                ), message=""
            )
        except Exception as e:
            self.logger.error(f"Error retrieving dataset info: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.DatasetInfoResponse(dataset=None, message=str(e))
    
    def JobNextBatch(self, request, context):
        job_id = request.job_id
        try:
            next_batch = self.batch_manager.select_batch_for_job(job_id)
            if not next_batch:
                return pb.JobNextBatchResponse(
                    batch=None,
                    cache_endpoint=None,
                    message="No more batches available"
                )

            if getattr(self, "cache_config", None) and self.cache_config.use_cache:
                cache_endpoint = pb.CacheEndpoint(
                    host=self.cache_config.cache_host or "",
                    port=self.cache_config.cache_port or 0
                )
            else:
                cache_endpoint = None

            pb_batch = pb.Batch(
                batch_id=next_batch.batch_id,
                samples=[
                    pb.Sample(path=s.path, label=s.label)
                    for s in next_batch.samples
                ],
                cache_status=pb.BatchCacheStatus.Value(next_batch.cache_status.name)
            )

            return pb.JobNextBatchResponse(
                batch=pb_batch,
                cache_endpoint=cache_endpoint,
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
        job_id = request.job_id
        batch_id = request.batch_id

        self.logger.info(f"[Job {job_id}] completed Batch {batch_id}")
        # Mark batch as acknowledged in job manager
        self.batch_manager.mark_batch_acknowledged_by_job(job_id, batch_id)
        return empty_pb2.Empty()







        
    # Normal path: trainer consumed the batch successfully
    def NotifyJobConsumedBatch(self, request, context):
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
                worker_address=worker_address,
                build_time=build_time
            )

            return empty_pb2.Empty()

        except Exception as e:
            self.logger.error(f"[Dispatcher] Error handling PrefetchBatchResult: {e}", exc_info=True)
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
