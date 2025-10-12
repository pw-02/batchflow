mobilenet_label = "MobileNetV2"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
vgg16_label = "VGG16"



# Unified structure for all workloads
workloads = {
    "W1": {
        "workload_id": "W1",
        "dataset": "ImageNet-1K",
        "task": "Image Classification",
        "dataloader_systems": {
            "PyTorch": {
                "aggregate_metrics": {
                    "throughput": 7.3267,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.2534,
                    "prep_stall_pct": 0.1928,
                    "gpu_time_pct": 0.5487,
                    "cache_hit_pct": 0,
                    "cpu_util": 81.86,
                    "gpu_util": 38.25
                }
            },
            "CoorDL": {
                "aggregate_metrics": {
                    "throughput": 6.6379,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.4973,
                    "prep_stall_pct": 0.0389,
                    "gpu_time_pct": 0.4623,
                    "cache_hit_pct": 0.75,
                    "cpu_util": 33.16,
                    "gpu_util": 34.50
                }
            },
            "TensorSocket": {
                "aggregate_metrics": {
                    "throughput": 6.4946,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.3966,
                    "prep_stall_pct": 0.1257,
                    "gpu_time_pct": 0.4777,
                    "cache_hit_pct": 0.9063,
                    "cpu_util": 25.32,
                    "gpu_util": 47.75
                }
            },

            "tf.data service": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },

            "BatchFlow-torch": {
                "aggregate_metrics": {
                    "throughput": 19.0325,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.1024,
                    "prep_stall_pct": 0.1203,
                    "gpu_time_pct": 0.7773,
                    "cache_hit_pct": 0.9988,
                    "cpu_util": 46.50,
                    "gpu_util": 76.10
                }
            },

            "BatchFlow-tf": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },
        }
    },
    "W2": {
        "workload_id": "W2",
        "dataset": "OpenImages",
        "task": "Vision Transformer",
        "dataloader_systems": {
            "PyTorch": {
                "aggregate_metrics": {
                    "throughput": 4.97019011465463,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.425840355886144,
                    "prep_stall_pct": 0.275525190059762,
                    "gpu_time_pct": 0.296091714725558,
                    "cache_hit_pct": 0,
                    "cpu_util": 97.13,
                    "gpu_util": 21.71
                }
            },
    
            "CoorDL": {
                "aggregate_metrics": {
                    "throughput": 7.91798003127872,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.538961465595581,
                    "prep_stall_pct": 0.0911621904155732,
                    "gpu_time_pct": 0.368289960666126,
                    "cache_hit_pct": 0.75,
                    "cpu_util": 46.55,
                    "gpu_util": 25.81
                }
            },
                 "TensorSocket": {
                "aggregate_metrics": {
                    "throughput": 11.34639930212140,
                    "cost_efficiency": 0.0802277927882202,
                    "io_stalls_pct": 0.283139917,
                    "prep_stall_pct": 0.103968921,
                    "gpu_time_pct": 0.634350403105742,
                    "cache_hit_pct": 0.875583527842614,
                    "cpu_util": 32.33,
                    "gpu_util":33.76
                }
            },
             "tf.data service": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },
            "BatchFlow-torch": {
                "aggregate_metrics": {
                    "throughput": 18.64999465,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0.141699668,
                    "prep_stall_pct": 0.139288544,
                    "gpu_time_pct": 0.719011788,
                    "cache_hit_pct": 0,
                    "cpu_util": 51,
                    "gpu_util": 67.84053156146179
                }
            },

             "BatchFlow-tf": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },  
        }
    },
    "W3": {
        "workload_id": "W3",
        "dataset": "COCO",
        "task": "Multi-modal (finetune)",
        "dataloader_systems": {
            "PyTorch": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },
      
            "CoorDL":{
                "aggregate_metrics":  {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            }, 
            "TensorSocket": {
                "aggregate_metrics":{
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },  
             "tf.data service": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },
            "BatchFlow-torch": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },

             "BatchFlow-tf": {
                "aggregate_metrics": {
                    "throughput": 0,
                    "cost_efficiency": 0,
                    "io_stalls_pct": 0,
                    "prep_stall_pct": 0,
                    "gpu_time_pct": 0,
                    "cache_hit_pct": 0,
                    "cpu_util": 0,
                    "gpu_util": 0
                }
            },  
        }
    }
}

