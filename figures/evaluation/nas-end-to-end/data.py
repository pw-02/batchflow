mobilenet_label = "MobileNetV2"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
vgg16_label = "VGG16"


W1 = {
    "dataloader_system": {
        "BatchFlow": {
            "aggregate_metrics": {
                "throughput": 0,
                "cost_efficiency": 0,
                "cache_hit": 0,
                "io_stalls": 0,
                "prep_stalls": 0,
                "cpu_util": 0,
                "gpu_util": 0
            },
          
        },

        "TensorSocket": {
                "throughput":6.49459574958296,
                "cost_efficiency": 0,
                "cache_hit": 0.628256513026052,
                "io_stalls_pct": 0.396659853974254,
                "prep_stall_pct": 0.125654718230214,
                "gpu_time_pct": 0.477685427795532,
                "cache_hit_pct": 0.906316263741075,
                "cpu_util": 25.32,
                "gpu_util":47.75
            },
        },

        "CoorDL": {
            "aggregate_metrics": {
                "throughput": 6.63789132003256,
                "cost_efficiency": 0,
                "cache_hit": 0,
                "io_stalls_pct": 0.497334596742309,
                "prep_stall_pct": 0.038928138157393,
                "gpu_time_pct": 0.462325854348797,
                "cache_hit_pct": 0.75,
                "cpu_util": 33.16,
                "gpu_util": 34.50
            },
        },
        
        "Pytorch": {
            "aggregate_metrics": {
                "throughput": 7.32674980083795,
                "cost_efficiency": 0,
                "cache_hit": 0,
                "io_stalls_pct": 0.497334596742309,
                "prep_stall_pct": 0.038928138157393,
                "gpu_time_pct": 0.462325854348797,
                "cache_hit_pct": 0.75,
                "cpu_util": 33.16,
                "gpu_util": 34.50
            },
        }
    }

