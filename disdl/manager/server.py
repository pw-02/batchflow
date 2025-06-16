import logging
from typing import Dict
import hydra
from omegaconf import DictConfig
from disdl.utils.utils import setup_logger
import threading
from concurrent import futures
import queue
import grpc
from omegaconf import DictConfig, OmegaConf
from disdl.protos import batchservice_pb2 as pb, batchservice_pb2_grpc as pb_grpc
import os
from disdl.manager.dataset import ImageFolderDataset
from disdl.manager.coordinator import BatchManager
from disdl.manager.state import Job

# ------------- Batch Manager Service -------------
class BatchManagerServicer(pb_grpc.BatchServiceServicer):
    def __init__(self, cfg: DictConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger
        self.batch_manager = self._load_dataset(cfg.dataset)
        from threading import Lock
        self.lock = Lock()

    def _load_dataset(self, ds_cfg):
        """Create (if needed) and return the BatchManager for a dataset config."""
        ds_name = ds_cfg.get("name")
        ds_type = ds_cfg.get("type")

        if ds_type == "image_folder":
            batch_manager = BatchManager(
                dataset=ImageFolderDataset(
                    path=ds_cfg.get("path"),
                    batch_size=ds_cfg.get("batch_size"),
                    num_partitions=ds_cfg.get("num_partitions"),
                    shuffle=ds_cfg.get("shuffle", False),
                    drop_last=ds_cfg.get("drop_last", False),
                    pipeline=ds_cfg.get("pipeline")
                ),
            )
            self.logger.info(f"Initialized dataset: {ds_name}")
            return batch_manager
        raise ValueError(f"Unknown dataset type '{ds_type}' for {ds_name}")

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

@hydra.main(config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    logger = setup_logger(name="disdl", log_file="disdl.log")
    logger.info(f"Starting Batch Manager with dataset: {cfg.dataset.name}")
    logger.info(f"Starting Batch Manager..")

    # dataset_cfs = load_all_datasets()
    # logger.info(f"Supported datasets: {dataset_cfs}")
    # logger.info(f"Manager config: {cfg.manager}")
    batch_service = BatchManagerServicer(cfg, logger)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    pb_grpc.add_BatchServiceServicer_to_server(batch_service, server)
    server.add_insecure_port('[::]:50051')
    server.start()
    logger.info("Server listening on port 50051")
    server.wait_for_termination()
if __name__ == "__main__":
    main()
