






if __name__ == "__main__":
    dataloader_system  = 'DisDL' #'CoorDL', TensorSocket, DisDL
    workload_name = 'imagenet_128_nas' #'imagenet_128_hpo', 'imagenet_128_resnet50', imagenet_128_nas, imagenet_slowfast, '20_jobs'
    workload_jobs = dict(workloads[workload_name])

    simulation_time_sec = None #3600 # None  #3600 * 1 # Simulate 1 hour
    batches_per_epoch = 391 # batches
    epochs_per_job = 3 #np.inf
    batches_per_job = batches_per_epoch * epochs_per_job
    cache_capacity = 245 #0.25 * batches_per_epoch  #np.inf #5.0 * batches_per_epoch #number of batches as a % of the total number of batches
    cache_policy = "noevict" # "lru", "fifo", "mru", "random", "noevict", "reuse_score"
    hourly_ec2_cost = 12.24
    hourly_cache_cost = 3.25
    prefetcher_speed = 3
    cache_hit_delay = get_cache_hit_delay() #0.229358515 + 0.053807673
    cache_miss_delay = get_cache_miss_delay()
    num_torch_workers = 1
    num_partitions = 1
    batch_size = 1
    throughput = np.inf

    # while throughput > 11:
    throughput = run_simulation(
    dataloader_system = dataloader_system,
    workload_name = workload_name,
    workload_jobs = workload_jobs,
    cache_capacity = cache_capacity,
    cache_policy = cache_policy,
    cache_hit_delay=cache_hit_delay,
    cache_miss_delay=cache_miss_delay,
    hourly_cache_cost = hourly_cache_cost,
    hourly_ec2_cost = hourly_ec2_cost,
    simulation_time_sec=simulation_time_sec,
    batches_per_epoch=batches_per_epoch,
    epochs_per_job=epochs_per_job,
    use_prefetcher=False,
    prefetch_delay=prefetcher_speed,
    num_partitions=num_partitions,
    batch_size= batch_size,
    num_torch_workers=num_torch_workers)