import logging
import sys
import hydra
from omegaconf import DictConfig
from concurrent import futures
import grpc
from omegaconf import DictConfig, OmegaConf
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc
import os
from threading import Lock
from batchflow.core.args import DatasetConfig
from batchflow.core.batch_manager import BatchManager
from batchflow.core.batch import Batch, BatchCacheStatus
import json
from batchflow.core.utils import setup_logger
from google.protobuf import empty_pb2

# ------------- Batch Manager Service -------------
class BatchFlowServicer(pb_grpc.BatchFlowServiceServicer):
    def __init__(self, 
                 dataset_cfg: DatasetConfig,
                 cache_host: str,
                 cache_port: int,
                 cache_policy: str,
                 use_remote_prefetching: bool,
                 logger: logging.Logger): 
        self.logger = logger
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.cache_policy = cache_policy

        self.batch_manager = BatchManager(
            logger=logger,
            dataset_cfg=dataset_cfg,
            cache_host=cache_host,
            cache_port=cache_port,
            cache_policy=cache_policy,
            max_sampling_lookahead=dataset_cfg.max_sampling_lookahead,
            consider_bottleneck_sensitivity=dataset_cfg.consider_bottleneck_sensitivity,
            use_remote_prefetching=use_remote_prefetching,
            use_dynamic_partition_scheduling=dataset_cfg.use_dynamic_partition_scheduling
        )
        self.lock = Lock()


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
                pipeline_json = json.dumps(OmegaConf.to_container(dataset_info["preprocessing_pipeline"], resolve=True)),
                use_compression=dataset_info["use_compression"],
                num_samples=dataset_info["num_samples"],
                num_batches=dataset_info["num_batches"],
                cache_host=dataset_info[self.cache_host],
                cache_port=dataset_info[self.cache_port],
            )
        except Exception as e:
            self.logger.error(f"Error retrieving dataset info: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.DatasetInfo(name="", location="", num_samples=0, num_batches=0, cache_host="", cache_port=0, preprocesing_pipeline="")
        
    
    def NotifyBatchConsumed(self, request, context):
        try:
            self.batch_manager.notify_batch_consumed(
                job_id=request.job_id,
                batch_id=request.batch_id,
                batch_is_cached=request.is_cached,
            )
            return empty_pb2.Empty()
        except Exception as e:
            self.logger.error(f"Error notifying batch consumed: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return empty_pb2.Empty()

    def ReportTrainingMetrics(self, request, context):
        try:
            # metrics = request.metrics
            # if not metrics:
            #     self.logger.warning("Received empty training metrics.")
            #     return empty_pb2.Empty()
            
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
            next_batch, cache_on_miss, current_cache_status = self.batch_manager.assign_next_batch_to_job(request.job_id)
            if next_batch:
                # next_batch should be a dict/object with fields matching your proto (batch_id, samples, is_cached, etc.)
                return pb.NextBatchResponse(
                    batch=pb.Batch(
                        batch_id=next_batch.batch_id,
                        samples=json.dumps(next_batch.samples),  # If using JSON string; else use proper type
                        cache_status=current_cache_status  # Convert enum to string
                    ),
                    # is_cached=next_batch.cache_status == BatchCacheStatus.CACHED
                    cache_on_miss=cache_on_miss,
                    error_message=""
                )
            else:
                # No batch could be assigned
                self.logger.warning(f"No batch available for job {request.job_id}")
                return pb.NextBatchResponse(
                    batch=None,
                    cache_on_miss=False,
                    error_message="No batch available for the requested job.")

        except Exception as e:
            self.logger.error(f"Error in GetNextBatch for job {request.job_id}: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return pb.NextBatchResponse(
                batch=None,
                cache_on_miss=False,
                error_message=str(e)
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

            if self.batch_manager.use_remote_prefetching and self.batch_manager.prefetch_manager:
            # Ask the prefetch manager for the next task
                batch = self.batch_manager.assign_batch_to_worker(worker_id)
            
            if not batch:
                # No work available right now → return empty task
                return pb.WorkerRequestBatchResponse(
                    batch_available=False
                )
            
             # Build response with batch metadata
            return pb.WorkerRequestBatchResponse(
                batch=pb.Batch(
                        batch_id=batch.batch_id,
                        samples=json.dumps(batch.samples),
                        cache_status=batch.cache_status.name  # Convert enum to string
                    ),
                pipeline_json=json.dumps(OmegaConf.to_container(self.batch_manager.dataset.preprocessing_pipeline,resolve=True)),
                dataset_path=self.batch_manager.dataset.path,
                cache_host=self.batch_manager.cache_host,
                cache_port=self.batch_manager.cache_port,
                use_compression=True,
                batch_available=True
            )
        except Exception as e:
            self.logger.error(f"Error in WorkerRequestBatch: {e}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return pb.WorkerRequestBatchResponse(
                batch_available=False)
        

    def NotifyBatchIsCached(self, request, context):
        """Worker reports whether a batch was successfully cached."""
        try:
            self.logger.debug(
                f"Worker reported batch {request.batch_id} cached={request.is_cached}"
            )
            self.batch_manager.notify_batch_is_cached(
                batch_id=request.batch_id, is_cached=request.is_cached
            )
            return empty_pb2.Empty()
        except Exception as e:
            self.logger.error(f"Error handling NotifyBatchIsCached: {e}", exc_info=True)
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


@hydra.main(config_path="./conf", config_name="config", version_base="1.1")
def serve(cfg: DictConfig):
    logger = setup_logger(name="disdl", log_file="disdl.log")
    logger.info("Starting Batch Flow Service")

    grpc_port = cfg.get("grpc_port", 50051)
    grpc_host = cfg.get("grpc_host", "localhost")
    cache_host = cfg.get("cache_host", "localhost")
    cache_port = cfg.get("cache_port", 6379)
    cache_policy = cfg.get("cache_policy", "reuse_score")
    use_remote_prefetching = cfg.get("use_remote_prefetching", False)
    # logger.info(f"Loaded Config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    dataset_info = cfg.get("dataset", {})
    #create dataset config  
    dataset_cfg = DatasetConfig(
        name=dataset_info.get("name"),
        path=dataset_info.get("path"),
        type=dataset_info.get("type"),
        batch_size=dataset_info.get("batch_size"),
        num_partitions=dataset_info.get("num_partitions"),
        shuffle=dataset_info.get("shuffle"),
        drop_last=dataset_info.get("drop_last"),
        pipeline=dataset_info.get("pipeline", {}),
        trim_to_batches=dataset_info.get("trim_to_batches", None),
        max_sampling_lookahead=dataset_info.get("max_sampling_lookahead", 0),
        consider_bottleneck_sensitivity=dataset_info.get("consider_bottleneck_sensitivity", False),
        use_dynamic_partition_scheduling=dataset_info.get("use_dynamic_partition_scheduling", False),
        use_compression=dataset_info.get("use_compression", True)
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    pb_grpc.add_BatchFlowServiceServicer_to_server(
        BatchFlowServicer(
            dataset_cfg=dataset_cfg,
            cache_host=cache_host,
            cache_port=cache_port,
            cache_policy=cache_policy,
            use_remote_prefetching=use_remote_prefetching,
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
