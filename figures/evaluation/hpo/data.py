# Data

pytorch_label = "PyTorch"
coordl_label = "CoorDL"
batchflow_label = "BatchFlow"
tensorsocket_label = "TensorSocket"
optimal_label = "Ideal"

mobilenet_label = "MobileNetV3"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
shufflenet_label = "ShuffleNetV2"
vgg16_label = "VGG16"
albef_label = "ALBEF (2 vision layers)"
vit_small_patch32_224_label = "ViT-S"

hpo_results = {
    mobilenet_label: {"Throughput": {
        pytorch_label: 7.01505044479339,
        coordl_label: 7.28797720225152,
        tensorsocket_label: 10.5705794145473,
        batchflow_label: 22.6825396825397,
        optimal_label: 23.1225904703047,
    }},
    resnet18_label: {"Throughput": {
        pytorch_label: 7.02408633907227,
        coordl_label: 7.14456651375137,
        tensorsocket_label: 10.9140041401867,
        batchflow_label: 19.876422764228,
        optimal_label: 20.2274974744097,
    }},
    resnet50_label: {"Throughput": {
        pytorch_label: 6.82734011021935,
        coordl_label: 7.2016431773782,
        tensorsocket_label: 10.3736831001571,
        batchflow_label: 11.351094672314,
        optimal_label: 11.351094672314,
    }},
 
       vit_small_patch32_224_label: {"Throughput": {
        pytorch_label: 6.51012351183651,
        coordl_label: 7.29992554373807,
        tensorsocket_label: 10.5555322018072,
        batchflow_label: 18.1692307692308,
        optimal_label: 18.4937276629987,
    }},
    
       albef_label: {"Throughput": {
        pytorch_label: 8.30353403062251,
        coordl_label: 9.61875799487009,
        tensorsocket_label: 10.84,
        batchflow_label: 12.4,
        optimal_label: 12.4,
    }},
}

   # shufflenet_label: {"Throughput": {
    #     pytorch_label: 7.03192296599806,
    #     coordl_label: 7.36633896926937,
    #     tensorsocket_label: 0,
    #     batchflow_label: 0,
    #     optimal_label: 31.13901104,
    # }},
    #  vgg16_label: {"Throughput": {
    #     pytorch_label: 6.48026520790642,
    #     coordl_label: 6.4943053878802,
    #     tensorsocket_label: 6.4534613362287,
    #     batchflow_label: 6.516202630790642,
    #     optimal_label: 6.52300752476818,
    # }},


# results = {
#     "MobNV3": {"Throughput": {
#         pytorch_label: 5.866762283,
#         coordl_label: 8.674217882,
#         batchflow_label: 29.52903939,
#         optimal_label: 29.5090197059718,
#     }},
#     "RN18": {"Throughput": {
#         pytorch_label: 5.882838473,
#         coordl_label: 9.111463893,
#         batchflow_label: 29.55293648,
#         optimal_label: 29.886380190516,
#     }},
#     "RN50": {"Throughput": {
#         pytorch_label: 5.765160491,
#         coordl_label: 9.16005427,
#         batchflow_label: 11.31041034,
#         optimal_label: 11.3412652681111,
#     }},
#     "ShufNV2": {"Throughput": {
#         pytorch_label: 5.909713327,
#         coordl_label: 9.860837808,
#         batchflow_label: 27.4404514403475,
#         optimal_label: 27.5160864759889,
#     }},
# }