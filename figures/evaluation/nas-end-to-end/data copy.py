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
            "models": [
                 {
                    "model_id": mobilenet_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet18_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet50_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
                ,
                {
                    "model_id": vgg16_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
            ]
        },

        "TensorSocket": {
            "aggregate_metrics": {
                "throughput": 0,
                "cost_efficiency": 0,
                "cache_hit": 0,
                "io_stalls": 0,
                "prep_stalls": 0,
                "cpu_util": 0,
                "gpu_util": 0
            },
            "models": [
                 {
                    "model_id": mobilenet_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet18_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet50_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
                ,
                {
                    "model_id": vgg16_label,
                    "throughput": 0,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
            ]
        },

        "CoorDL": {
            "aggregate_metrics": {
                "throughput": 0,
                "cost_efficiency": 0,
                "cache_hit": 0,
                "io_stalls": 0,
                "prep_stalls": 0,
                "cpu_util": 0,
                "gpu_util": 0
            },
            "models": [
                 {
                    "model_id": mobilenet_label,
                    "throughput": 1.5929919627096,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet18_label,
                    "throughput": 1.67103839832789,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                },
                {
                    "model_id": resnet50_label,
                    "throughput": 1.67431345494646,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
                ,
                {
                    "model_id": vgg16_label,
                    "throughput": 1.618254002,
                    "data_stall_pct": 0,
                    "prep_stall_pct": 0,
                    "cost_per_hour": 0
                }
            ]
        }
    }
}
