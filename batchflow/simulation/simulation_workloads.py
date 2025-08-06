

workloads = {
    'partitioning_test': {
        'FAST': {'gpu_time':0.1, 'start_delay': 0},
        'SLOW': {'gpu_time':1.2, 'start_delay': 0},   # Starts 2 seconds after FAST
    },

    'imagenet_128_nas': {
        'MOBILENET': {'gpu_time': 0.04466, 'start_delay': 0},
        'RESNET18': {'gpu_time': 0.1044, 'start_delay': 5.0},  # starts 5s later
        'RESNET50': {'gpu_time': 0.3360, 'start_delay': 10.0},
        'VGG16': {'gpu_time': 0.5872, 'start_delay': 20.0},
    },
    'imagenet_128_mobilenet': {
        'MOBILENET': {'gpu_time': 0.04466, 'start_delay': 0}
    },
    'imagenet_128_vgg16': {
        'VGG16': {'gpu_time': 1.58727, 'start_delay': 0}
    },
    #model and GPU time per batch size of 128
    'imagenet_128_nas': {
        'MOBILENET': {'gpu_time': 0.044663904, 'start_delay': 0},
        'RESNET18': {'gpu_time': 0.104419951, 'start_delay': 5.0},
        'RESNET50': {'gpu_time': 0.33606359, 'start_delay': 10.0},
        'VGG16': {'gpu_time': 0.587271165, 'start_delay': 20.0},
    },
    'mobile_rn18_128_nas': {
        'MOBILENET': {'gpu_time': 0.044663904, 'start_delay': 0},
        'RESNET18': {'gpu_time': 0.104419951, 'start_delay': 5.0}
    },
    'imagenet_128_hpo': {
        'RESNET18_1': {'gpu_time': 0.104419951, 'start_delay': 0},
        'RESNET18_2': {'gpu_time': 0.104419951, 'start_delay': 0},
        'RESNET18_3': {'gpu_time': 0.104419951, 'start_delay': 0},
        'RESNET18_4': {'gpu_time': 0.104419951, 'start_delay': 0}
    },
      'imagenet_128_resnet50': {
        'RESNET50': {'gpu_time': 0.33947309, 'start_delay': 0},
    },
     'imagenet_slowfast': {
        'SHUFFLENETV2': {'gpu_time': 0.062516984, 'start_delay': 0},
        'VGG16': {'gpu_time': 0.514980298, 'start_delay': 0},

    },
    
    'imagenet_128_nas_cache': {
        'CACGE': {'gpu_time': 0.052516984, 'start_delay': 0},
        'SHUFFLENETV2': {'gpu_time': 0.062516984, 'start_delay': 0},
        'RESNET18': {'gpu_time': 0.104419951, 'start_delay': 0},
        'RESNET50': {'gpu_time': 0.33947309, 'start_delay': 0},
        'VGG16': {'gpu_time': 0.514980298, 'start_delay': 0},
    },

    #dict of 20 jobs operating at different speeds, labels 1-20
    '20_jobs': {
        'job_1': {'gpu_time': 0.062516984, 'start_delay': 0},
        'job_2': {'gpu_time': 0.104419951, 'start_delay': 0},
        'job_3': {'gpu_time': 0.33947309, 'start_delay': 0},
        'job_4': {'gpu_time': 0.514980298, 'start_delay': 0},
        'job_5': {'gpu_time': 0.062516984, 'start_delay': 0},
        'job_6': {'gpu_time': 0.104419951, 'start_delay': 0},
        'job_7': {'gpu_time': 0.33947309, 'start_delay': 0},
        'job_8': {'gpu_time': 0.514980298, 'start_delay': 0},
        'job_9': {'gpu_time': 0.062516984, 'start_delay': 0},
        'job_10': {'gpu_time': 0.104419951, 'start_delay': 0},
        'job_11': {'gpu_time': 0.33947309, 'start_delay': 0},
        'job_12': {'gpu_time': 0.514980298, 'start_delay': 0},
        'job_13': {'gpu_time': 0.062516984, 'start_delay': 0},
        'job_14': {'gpu_time': 0.104419951, 'start_delay': 0},
        'job_15': {'gpu_time': 0.33947309, 'start_delay': 0},
        'job_16': {'gpu_time': 0.514980298, 'start_delay': 0},
        'job_17': {'gpu_time': 0.062516984, 'start_delay': 0},
        'job_18': {'gpu_time': 0.104419951, 'start_delay': 0},
        'job_19': {'gpu_time': 0.33947309, 'start_delay': 0},
        'job_20': {'gpu_time': 0.14980298, 'start_delay': 0}

    },
}


# imagenet_128_batch_size = {
#     'RESNET18': 0.104419951,
#     'RESNET50': 0.33947309,
#     'VGG16': 0.514980298,
#     'SHUFFLENETV2': 0.062516984
# }


