mobilenet_label = "MobileNetV2"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
vgg16_label = "VGG16"


# Unified structure for all workloads
ablation_results = {
    "W1": {
        "workload_id": "W1",
        "dataset": "ImageNet-1K",
        "task": "Image Classification",
        "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput": 7.3267,
                }
            },
            "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 10,
                }
            },
            "+ Caching": {
                "aggregate_metrics": {
                    "throughput": 16,
                }
            },

        }
    },
    "W2": {
        "workload_id": "W2",
        "dataset": "OpenImages",
        "task": "Vision Transformer",
        "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput":  4.97019011465463,
                }
            },
            "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 8,
                }
            },
            "+ Caching": {
                "aggregate_metrics": {
                    "throughput": 12,
                }
            },

        },
            
    },
    "W3": {
        "workload_id": "W3",
        "dataset": "COCO",
        "task": "Multi-modal (finetune)",
       "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput": 2,
                }
            },
            "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 4,
                }
            },
            "+ Caching": {
                "aggregate_metrics": {
                    "throughput": 8,
                }
            },

        }
    }
}

