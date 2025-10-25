import torch
from batchflow.client.client import BatchFlowClient
from batchflow.client.dataset import BatchFlowIterableDataset


def main():

    job_name = "exp1"
    dataset_name = "cifar10"
    bfclient = BatchFlowClient("localhost:50051")
    shared_job_id = bfclient.create_job(job_name, dataset_name)
    dataset = BatchFlowIterableDataset(bfclient, job_name, dataset_name)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)

    #enumerate through the dataloader
    for idx, (data, labels) in enumerate(dataloader):
        print(f"Batch {idx}: data shape {data.shape}, labels shape {labels.shape}")
        


        
if __name__ == "__main__":
    main()