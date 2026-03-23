mobilenet_label = "MobileNetV2"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
vgg16_label = "VGG16"


# Unified structure for all workloads
ablation_results = {
    "W1": {
        "workload_id": "W1",
        "dataset": "ImageNet-1K",
        "task": "Image Classification (W1)",
        "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput": 7.3267,
                }
            },
            "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 9.5,
                }
            },
            "+ Coordination": {
                "aggregate_metrics": {
                    "throughput": 13,
                }
            },
            "+ Caching (full)": {
                "aggregate_metrics": {
                    "throughput": 18.0325,
                }
            },

        }
    },
    "W2": {
        "workload_id": "W2",
        "dataset": "OpenImages",
        "task": "Vision Transformer (W2)",
        "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput":  6.97019011465463,
                }
            },
             "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 9.45,
                }
            },
            "+ Coordination": {
                "aggregate_metrics": {
                    "throughput": 13.89,
                }
            },
            "+ Caching (full)": {
                "aggregate_metrics": {
                    "throughput": 18.6,
                }
            },

        },
            
    },
    "W3": {
        "workload_id": "W3",
        "dataset": "COCO",
        "task": "Multi-modal Retrieval (W3)",
       "ablation_results": {
            "Baseline": {
                "aggregate_metrics": {
                    "throughput": 5.03,
                }
            },
             "+ Disaggregation": {
                "aggregate_metrics": {
                    "throughput": 7.85,
                }
            },
            "+ Coordination": {
                "aggregate_metrics": {
                    "throughput": 10.64,
                }
            },
            "+ Caching (full)": {
                "aggregate_metrics": {
                    "throughput": 12.76,
                }
            },

        }
    }
}

