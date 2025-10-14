# Data

pytorch_label = "PyTorch Dataloader"
coordl_label = "CoordL"
batchflow_label = "BatchFlow"
tensorsocket_label = "TensorSocket"
optimal_label = "Ideal"

mobilenet_label = "MobileNetV3"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
shufflenet_label = "ShuffleNetV2"

hpo_results = {
    mobilenet_label: {"Throughput": {
        pytorch_label:7.01505044479339,
        coordl_label:7.28797720225152,
        tensorsocket_label:0,
        batchflow_label:0,
        optimal_label:49.8225904703047,

    }},
    resnet18_label: {"Throughput": {
        pytorch_label:7.02408633907227,
        coordl_label:7.14456651375137,
        tensorsocket_label:0,
        batchflow_label:0,
        optimal_label:35.2274974744097,
    }},
    resnet50_label: {"Throughput": {
        pytorch_label:6.82734011021935,
        coordl_label:7.2016431773782,
        tensorsocket_label:0,
        batchflow_label:0,
        optimal_label:11.351094672314,
    }},
    shufflenet_label: {"Throughput": {
        pytorch_label:7.03192296599806,
        coordl_label:7.36633896926937,
        tensorsocket_label:0,
        batchflow_label:0,
        optimal_label:31.13901104,
    }},
        shufflenet_label: {"VGG16": {
        pytorch_label:6.48026520790642,
        coordl_label:6.4943053878802,
        tensorsocket_label:0,
        batchflow_label:0,
        optimal_label:6.58262415703302,
    }}
}