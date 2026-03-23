import numpy as np

def shufflenet_v2_x2_0_hpo(num_jobs: int):
    return {
        f'J{i}': {'gpu_time': 0.117858082, 'start_delay': 0} for i in range(1, num_jobs + 1)
    }
def vgg16_hpo(num_jobs: int):
    return {
        f'J{i}': {'gpu_time': 0.587271165, 'start_delay': 0} for i in range(1, num_jobs + 1)
    }
def resnet50_hpo(num_jobs: int):
    return {
        f'J{i}': {'gpu_time': 0.33606359, 'start_delay': 0} for i in range(1, num_jobs + 1)
    }
def mobilenetv3_hpo(num_jobs: int):
    return {
        f'J{i}': {'gpu_time': 0.044528408, 'start_delay': 0} for i in range(1, num_jobs + 1)
    }
def resnet18_hpo(num_jobs: int):
    return {
        f'J{i}': {'gpu_time': 0.104419951, 'start_delay': 0} for i in range(1, num_jobs + 1)
    }

def cnn_nas():
    return {
        'MOBILENET': {'processing_speed': 0.044663904, 'start_time': 0},
        'RESNET18': {'processing_speed': 0.104419951, 'start_time': 0},
        'RESNET50': {'processing_speed': 0.33606359, 'start_time': 0},
        'VGG16': {'processing_speed': 0.587271165, 'start_time': 0},
    }


workloads = {
    'partitioning_test': {
        'FAST': {'gpu_time':0.1, 'start_delay': 0},
        'SLOW': {'gpu_time':1.2, 'start_delay': 0},   # Starts 2 seconds after FAST
    },

    'shufflenet_v2_x2_0_hpo_4_jobs': {
       'J1': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J2': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J3': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J4': {'gpu_time': 0.118386892, 'start_delay': 0}
   },

    'shufflenet_v2_x2_0_hpo_20_jobs': {
        'J1': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J2': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J3': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J4': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J5': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J6': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J7': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J8': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J9': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J10': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J11': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J12': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J13': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J14': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J15': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J16': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J17': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J18': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J19': {'gpu_time': 0.118386892, 'start_delay': 0},
       'J20': {'gpu_time': 0.118386892, 'start_delay': 0}
   },



   'mobilenetv3_hpo': {
       'J1': {'gpu_time': 0.044528408, 'start_delay': 0},
       'J2': {'gpu_time': 0.044528408, 'start_delay': 0},
       'J3': {'gpu_time': 0.044528408, 'start_delay': 0},
       'J4': {'gpu_time': 0.044528408, 'start_delay': 0}
   },

    #model and GPU time per batch size of 128
    'imagenet_128_nas': {
        'MOBILENET': {'gpu_time': 0.044663904, 'start_delay': 0},
        'RESNET18': {'gpu_time': 0.104419951, 'start_delay': 0},
        'RESNET50': {'gpu_time': 0.33606359, 'start_delay': 0},
        'VGG16': {'gpu_time': 0.587271165, 'start_delay': 0},
    },
}



def create_workload(num_jobs=100,
                    min_gpu_time=0.005,
                    max_gpu_time=0.5,
                    seed=42):
    rng = np.random.default_rng(seed)

    gpu_times = rng.uniform(
        low=min_gpu_time,
        high=max_gpu_time,
        size=num_jobs
    )

    workload = {
        f'J{i+1}': {
            'gpu_time': float(gpu_times[i]),
            'start_delay': 0
        }
        for i in range(num_jobs)
    }

    times_only =[]
    for i in range(num_jobs):
        times_only.append(float(gpu_times[i]))

    #print out some statistics, min, max, mean, median
    print(f"Workload GPU time statistics (seconds per batch):")
    print(f"Min: {min(times_only):.6f}")
    print(f"Max: {max(times_only):.6f}")
    print(f"Mean: {np.mean(times_only):.6f}")
    print(f"Median: {np.median(times_only):.6f}")

    return times_only
    # return workload