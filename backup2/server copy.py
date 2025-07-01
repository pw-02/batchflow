import logging
import sys
import hydra
from omegaconf import DictConfig
from concurrent import futures
import grpc
from omegaconf import DictConfig, OmegaConf
from disdl.protos import batchservice_pb2 as pb, batchservice_pb2_grpc as pb_grpc
import os
from threading import Lock
from args import DatasetConfig
from disdl.batch_manager import BatchManager


def setup_logger(name, log_file=None, level=logging.INFO):
    """Set up a logger that logs to both console and file (if given)."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    # logger.propagate = False  
    # Prevent duplicated logs if called multiple times
    if not logger.hasHandlers():
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )

        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        ch.stream.reconfigure(encoding='utf-8')  # Python 3.7+

        logger.addHandler(ch)

        # File handler
        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger



# ------------- Batch Manager Service -------------
class BatchManagerServicer(pb_grpc.BatchServiceServicer):
    def __init__(self, 
                 dataset_cfg: DatasetConfig,
                 cache_host: str,
                 cache_port: int,
                 cache_policy: str,
                 logger: logging.Logger):
        
        self.logger = logger
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.cache_policy = cache_policy
        self.batch_manager = BatchManager(
            logger=logger,
            cache_host=cache_host,
            cache_port=cache_port,
            cache_policy=cache_policy,
            dataset_cfg=dataset_cfg
        )
        self.lock = Lock()


    # ----- gRPC: Register a training job -----
    def RegisterJob(self, request, context):
        with self.lock:
            if request.job_id in self.batch_manager.jobs:
                msg = f"Job {request.job_id} already registered in dataset {request.dataset}."
                self.logger.warning(msg)
                return pb.RegisterJobReply(success=False, message=msg)
            try:
               self.batch_manager.register_job(request.job_id)
            except Exception as e:
                msg = f"Failed to initialize dataset '{request.dataset}': {e}"
                self.logger.error(msg, exc_info=True)
                return pb.RegisterJobReply(success=False, message=msg)
            msg = f"Registered job {request.job_id} for dataset {request.dataset}"
            self.logger.info(msg)
            return pb.RegisterJobReply(success=True, message=msg)
    
    def GetNextBatch(self, request, context):
        job_id = request.job_id
        if job_id not in self.batch_manager.jobs:
            msg = f"Job {job_id} not found."
            self.logger.warning(msg)
            return pb.BatchAssignmentReply(success=False, message=msg)
        next_batch = self.batch_manager.next_batch_for_job(job_id)
        if not next_batch:
            return pb.BatchAssignmentReply(done=True)

        return pb.BatchAssignmentReply(batch_id=next_batch.id, data=next_batch.data, metadata_json="", done=False)
    
    def AssignBatchWork(self, request, context):
        worker_id = request.worker_id
        batch_id, json_samples, json_transforms = self.batch_manager.get_batch_to_build()
        if batch_id is None:
            return pb.BatchAssignment(assigned=False)
        # Pack info for worker
        return pb.BatchAssignment(
            assigned=True,
            batch_id=batch_id,
            samples=json_samples,
            transforms=json_transforms,
            #s3_cache_bucket=self.cfg.manager['manager']['s3_cache_bucket'],
            redis_cache_url=self.cfg.manager['manager']['redis_cache_uri'],
            s3_cache_bucket =self.batch_manager.dataset.s3_bucket
        )

    def NotifyBatchReady(self, request, context):
        batch_id = request.batch_id
        loaction = request.location
        self.logger.info(f"Received notification for batch {batch_id} ready at {loaction}")
        with self.lock:
            self.batch_manager.mark_batch_ready(batch_id, loaction)


        if not self.batch_manager.is_batch_ready(batch_id):
            msg = f"Batch {batch_id} is not ready."
            self.logger.warning(msg)
            return pb.BatchReadyReply(success=False, message=msg)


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
    logger.info("Starting Batch Manager Service")

    grpc_port = cfg.get("grpc_port", 50051)
    grpc_host = cfg.get("grpc_host", "localhost")
    cache_host = cfg.get("cache_host", "localhost")
    cache_port = cfg.get("cache_port", 6379)
    cache_policy = cfg.get("cache_policy", "reuse_score")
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
        pipeline=dataset_info.get("pipeline",{})
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_BatchServiceServicer_to_server(
        BatchManagerServicer(
            dataset_cfg=dataset_cfg,
            cache_host=cache_host,
            cache_port=cache_port,
            cache_policy=cache_policy,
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
