#based on batch size of 128 and imagenet dataset

#imagenet dataset
#batch size of 128
import os
import csv
import logging


# --- Logging Setup (to both file and console) ---
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename='simulation.log',
        filemode='w'
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)
    return logging.getLogger()


def calculate_elasticache_serverless_cost(
    average_gb_usage: float,
    duration_hours: float = 1,  # default to one hour
    price_per_gb_hour: float = 0.125,
    ecpu_cost: float = 0.0
) -> dict:
    gb_hours = average_gb_usage * duration_hours
    storage_cost = gb_hours * price_per_gb_hour
    total_cost = storage_cost + ecpu_cost
    return total_cost

def save_dict_list_to_csv(dict_list, output_file):
    if not dict_list:
        print("No data to save.")
        return
    headers = dict_list[0].keys()
    file_exists = os.path.isfile(output_file)
    with open(output_file, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers, delimiter=',')
        if not file_exists:
            writer.writeheader()
        for data in dict_list:
            writer.writerow(data)

def get_dataload_time(cache_hit: bool) -> float:
    if cache_hit:
        return 2.896688613
    return 2.836423608

def get_data_fetch_time(cache_hit: bool) -> float:
    # return 0
    if cache_hit:
        return 0.2
    return 1.567030507

def get_preprocessing_time(cache_hit: bool) -> float:
    # return 0
    if cache_hit:
        return 0.065703283
    return 1.167296445





workloads = {
      'partitioning_test': {
        'FAST': 0.1,
        'SLOW': 0.4,
    },

     'imagenet_128_mobilenet': {
        'MOBILENET': 0.044663904
    },
      'imagenet_128_vgg16': {
        'VGG16': 1.587271165
    },
    #model and GPU time per batch size of 128
    'imagenet_128_nas': {
        'MOBILENET': 0.044663904,
        'RESNET18': 0.104419951,
        'RESNET50': 0.33606359,
        'VGG16': 0.587271165,
    },
    'mobile_rn18_128_nas': {
        'MOBILENET': 0.044663904,
        'RESNET18': 0.104419951
    },
    'imagenet_128_hpo': {
        'RESNET18_1': 0.104419951,
        'RESNET18_2': 0.104419951,
        'RESNET18_3': 0.104419951,
        'RESNET18_4': 0.104419951
    },
      'imagenet_128_resnet50': {
        'RESNET50': 0.33947309,
    },
     'imagenet_slowfast': {
        'SHUFFLENETV2': 0.062516984,
        'VGG16': 0.514980298,

    },
    
    'imagenet_128_nas_cache': {
        'CACGE': 0.052516984,
        'SHUFFLENETV2': 0.062516984,
        'RESNET18': 0.104419951,
        'RESNET50': 0.33947309,
        'VGG16': 0.514980298,
    },

    #dict of 20 jobs operating at different speeds, labels 1-20
    '20_jobs': {
        'job_1': 0.062516984,
        'job_2': 0.104419951,
        'job_3': 0.33947309,
        'job_4': 0.514980298,
        'job_5': 0.062516984,
        'job_6': 0.104419951,
        'job_7': 0.33947309,
        'job_8': 0.514980298,
        'job_9': 0.062516984,
        'job_10': 0.104419951,
        'job_11': 0.33947309,
        'job_12': 0.514980298,
        'job_13': 0.062516984,
        'job_14': 0.104419951,
        'job_15': 0.33947309,
        'job_16': 0.514980298,
        'job_17': 0.062516984,
        'job_18': 0.104419951,
        'job_19': 0.33947309,
        'job_20': 0.14980298

    },
}


# imagenet_128_batch_size = {
#     'RESNET18': 0.104419951,
#     'RESNET50': 0.33947309,
#     'VGG16': 0.514980298,
#     'SHUFFLENETV2': 0.062516984
# }


