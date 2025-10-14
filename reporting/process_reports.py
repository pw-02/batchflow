import glob
import pandas as pd
import os
import csv
from pathlib import Path



def convert_csv_to_dict(csv_file, start_timestamp = None, end_timestamp = None):
    df = pd.read_csv(csv_file)

    # Drop the first row (index 0) as it is warmup
    df = df.iloc[1:].reset_index(drop=True)

    if 'bill.csv' in csv_file:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        # Filter the DataFrame based on the timestamp range
        # filtered_df = df[(df['Timestamp'] >= start_timestamp) & (df['Timestamp'] <= end_timestamp)]
        return df.to_dict(orient='list')

    return df.to_dict(orient='list')

def save_dict_list_to_csv(dict_list, output_file):
    if not dict_list:
        print("No data to save.")
        return
    headers = dict_list[0].keys()
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        writer.writeheader()
        for data in dict_list:
            writer.writerow(data)

def safe_div(a, b):
    """Safe division that avoids ZeroDivisionError."""
    return a / b if b else 0.0

import os
import glob
from pathlib import Path

def safe_div(a, b):
    """Safe division that avoids ZeroDivisionError."""
    return a / b if b else 0.0

def gen_workload_level_report(exp_folder_path, global_resource_log=None):
    # Get the list of all CSV files in the directory
    job_summaries = []
    workload_summary = {}
    csv_files = glob.glob(os.path.join(exp_folder_path, '**', '*metrics.csv'), recursive=True)

    for job_level_report in csv_files:
        model_name = Path(job_level_report).parents[2].name
        dataloader_name = Path(job_level_report).parents[4].name  # Adjust index depending on folder depth
        dataset_name = Path(job_level_report).parents[6].name
        workload_type = Path(job_level_report).parents[5].name

        job_metrics = convert_csv_to_dict(job_level_report)

        # Precompute sums
        transform_sum = sum(job_metrics['transform_time_s'])
        fetch_sum = sum(job_metrics['fetch_time_s'])
        wait_sum = sum(job_metrics['wait_for_data_time_s'])
        iter_sum = sum(job_metrics['iteration_time_s'])
        gpu_sum = sum(job_metrics['gpu_time_s'])

        # Job-level summary
        job_summaries.append({
            'model_name': model_name,
            'batch_size': job_metrics['batch_size'][0],
            'batches_processed': len(job_metrics['batch_index']),
            'total_time(s)': iter_sum,
            'total_gpu_time(s)': gpu_sum,
            'total_data_delay(s)': wait_sum,
            'total_data_fetch_time(s)': fetch_sum,
            'total_transformation_time(s)': transform_sum,
            'total_cache_polling_time (s)': sum(job_metrics['cache_polling_time']),
            'total_grpc_overhead(s)': sum(job_metrics['grpc_overhead_s']),
            'total_cache_hits': sum(job_metrics['cache_hit']),
            'total_cache_misses': len(job_metrics['cache_hit']) - sum(job_metrics['cache_hit']),
            'cache_hit(%)': safe_div(sum(job_metrics['cache_hit']), len(job_metrics['cache_hit'])),
            'gpu_time(%)': safe_div(gpu_sum, iter_sum),
            'delay_time(%)': safe_div(wait_sum, iter_sum),
            'transformation_time(%)': safe_div(transform_sum, transform_sum + fetch_sum) * safe_div(wait_sum, iter_sum),
            'data_fetch_time(%)': safe_div(fetch_sum, transform_sum + fetch_sum) * safe_div(wait_sum, iter_sum),
            'optimal_throughput(batches/s)': safe_div(len(job_metrics['gpu_time_s']), gpu_sum),
            'throughput(batches/s)': safe_div(len(job_metrics['batch_index']), iter_sum),
            'num_torch_workers': job_metrics['num_torch_workers'][0],
            'max_cache_length': max(job_metrics['cache_length']) if 'cache_length' in job_metrics else 0,
        })

        # Rename CSV file if needed
        if Path(job_level_report).name == 'metrics.csv':
            job_level_report_folder = os.path.dirname(job_level_report)
            job_level_report_rename = os.path.join(job_level_report_folder, f'{model_name}_{dataloader_name}_metrics.csv')
            os.rename(job_level_report, job_level_report_rename)

    # Workload-level summary
    workload_summary['num_jobs'] = len(job_summaries)
    workload_summary['model_names'] = [job['model_name'] for job in job_summaries]
    workload_summary['total_batches'] = sum(job['batches_processed'] for job in job_summaries)
    workload_summary['total_time(s)'] = sum(job['total_time(s)'] for job in job_summaries)
    workload_summary['total_gpu_time(s)'] = sum(job['total_gpu_time(s)'] for job in job_summaries)
    workload_summary['total_data_delay(s)'] = sum(job['total_data_delay(s)'] for job in job_summaries)
    workload_summary['total_data_fetch_time(s)'] = sum(job['total_data_fetch_time(s)'] for job in job_summaries)
    workload_summary['total_transformation_time(s)'] = sum(job['total_transformation_time(s)'] for job in job_summaries)
    workload_summary['total_grpc_overhead(s)'] = sum(job['total_grpc_overhead(s)'] for job in job_summaries)
    workload_summary['total_cache_hits'] = sum(job['total_cache_hits'] for job in job_summaries)
    workload_summary['total_cache_misses'] = sum(job['total_cache_misses'] for job in job_summaries)
    workload_summary['cache_hit(%)'] = safe_div(sum(job['cache_hit(%)'] for job in job_summaries), len(job_summaries))
    workload_summary['gpu_time(%)'] = safe_div(sum(job['gpu_time(%)'] for job in job_summaries), len(job_summaries))
    workload_summary['delay_time(%)'] = safe_div(sum(job['delay_time(%)'] for job in job_summaries), len(job_summaries))
    workload_summary['transformation_time(%)'] = safe_div(sum(job['transformation_time(%)'] for job in job_summaries), len(job_summaries))
    workload_summary['data_fetch_time(%)'] = safe_div(sum(job['data_fetch_time(%)'] for job in job_summaries), len(job_summaries))
    workload_summary['optimal_throughput(batches/s)'] = sum(job['optimal_throughput(batches/s)'] for job in job_summaries)
    workload_summary['throughput(batches/s)'] = sum(job['throughput(batches/s)'] for job in job_summaries)
    workload_summary['max_cache_length'] = max((job['max_cache_length'] for job in job_summaries), default=0)
    workload_summary['num_torch_workers'] = list(set(job['num_torch_workers'] for job in job_summaries))
    workload_summary['total_cache_polling_time (s)'] = sum(job['total_cache_polling_time (s)'] for job in job_summaries)

    # Save reports
    job_summary_file = os.path.join(exp_folder_path, f'{dataloader_name}_{dataset_name}_{workload_type}_job_summary.csv')
    save_dict_list_to_csv(job_summaries, job_summary_file)

    workload_summary_file = os.path.join(exp_folder_path, f'{dataloader_name}_{dataset_name}_{workload_type}_summary.csv')
    save_dict_list_to_csv([workload_summary], workload_summary_file)


# def gen_workload_level_report(exp_folder_path, global_resource_log = None):
#     # Get the list of all CSV files in the directory
#     job_summaries = []
#     workload_summary = {}
#     csv_files = glob.glob(os.path.join(exp_folder_path, '**', '*metrics.csv'), recursive=True)
#     for job_level_report in csv_files:
#         model_name = model_folder = Path(job_level_report).parents[2].name
#         dataloader_name =  Path(job_level_report).parents[4].name # Adjust index depending on folder depth
#         dataset_name = Path(job_level_report).parents[6].name
#         workload_type = Path(job_level_report).parents[5].name
#         job_metrics = convert_csv_to_dict(job_level_report)
#         #rename csv file to job name
      
#         job_summaries.append({
#             'model_name': model_name,
#             # 'dataloader_name': job_metrics['dataloader_name'],
#             'batch_size': job_metrics['batch_size'][0],
#             'batches_processed': len(job_metrics['batch_index']),
#             'total_time(s)': sum(job_metrics['iteration_time_s']),
#             'total_gpu_time(s)': sum(job_metrics['gpu_time_s']),
#             # 'average_gpu_time(s)': sum(job_metrics['gpu_time_s']) / len(job_metrics['gpu_time_s']),
#             'total_data_delay(s)': sum(job_metrics['wait_for_data_time_s']),
#             #'total_data_delay(s)' : sum(job_metrics["iteration_time_s"]) - sum(job_metrics["gpu_time_s"]),
#             # 'average_data_delay(s)': sum(job_metrics['wait_for_data_time_s']) / len(job_metrics['wait_for_data_time_s']),
#             'total_data_fetch_time(s)': sum(job_metrics['fetch_time_s']),
#             # 'average_data_fetch_time(s)': sum(job_metrics['fetch_time_s']) / len(job_metrics['fetch_time_s']),
#             'total_transformation_time(s)': sum(job_metrics['transform_time_s']),
#             'total_cache_polling_time (s)': sum(job_metrics['cache_polling_time']),
#             # 'average_transformation_time(s)': sum(job_metrics['transform_time_s']) / len(job_metrics['transform_time_s']),
#             'total_grpc_overhead(s)': sum(job_metrics['grpc_overhead_s']),
#             'total_cache_hits': sum(job_metrics['cache_hit']),
#             'total_cache_misses': len(job_metrics['cache_hit']) - sum(job_metrics['cache_hit']),
#             'cache_hit(%)': sum(job_metrics['cache_hit']) / len(job_metrics['cache_hit']),
#             'gpu_time(%)': sum(job_metrics['gpu_time_s']) / sum(job_metrics['iteration_time_s']),
#             'delay_time(%)': sum(job_metrics['wait_for_data_time_s']) / sum(job_metrics['iteration_time_s']),
#             'transformation_time(%)': (sum(job_metrics['transform_time_s']) / (sum(job_metrics['transform_time_s']) + sum(job_metrics['fetch_time_s']))) * (sum(job_metrics['wait_for_data_time_s']) / sum(job_metrics['iteration_time_s'])),
#             'data_fetch_time(%)':  (sum(job_metrics['fetch_time_s']) / (sum(job_metrics['transform_time_s']) + sum(job_metrics['fetch_time_s']))) * (sum(job_metrics['wait_for_data_time_s']) / sum(job_metrics['iteration_time_s'])),
#             'optimal_throughput(batches/s)': 1 / (sum(job_metrics['gpu_time_s']) / len(job_metrics['gpu_time_s'])),
#             'throughput(batches/s)':  len(job_metrics['batch_index']) / sum(job_metrics['iteration_time_s']),
#             'num_torch_workers': job_metrics['num_torch_workers'][0],
#             'max_cache_length': max(job_metrics['cache_length']) if 'cache_length' in job_metrics else 0,
#             })
        
#         #rename csv file if name == 'metrics.csv'
#         if Path(job_level_report).name == 'metrics.csv':
#             job_level_report_folder = os.path.dirname(job_level_report)
#             job_level_report_rename = os.path.join(job_level_report_folder, f'{model_name}_{dataloader_name}_metrics.csv')
#             os.rename(job_level_report, job_level_report_rename)
#         # Append the data to the list
#     workload_summary['num_jobs'] = len(job_summaries)
#     workload_summary['model_names'] = [job['model_name'] for job in job_summaries]
#     workload_summary['total_batches'] = sum(job['batches_processed'] for job in job_summaries)
#     workload_summary['total_time(s)'] = sum(job['total_time(s)'] for job in job_summaries)
#     workload_summary['total_gpu_time(s)'] = sum(job['total_gpu_time(s)'] for job in job_summaries)
#     workload_summary['total_data_delay(s)'] = sum(job['total_data_delay(s)'] for job in job_summaries)
#     workload_summary['total_data_fetch_time(s)'] = sum(job['total_data_fetch_time(s)'] for job in job_summaries)
#     workload_summary['total_transformation_time(s)'] = sum(job['total_transformation_time(s)'] for job in job_summaries)
#     workload_summary['total_grpc_overhead(s)'] = sum(job['total_grpc_overhead(s)'] for job in job_summaries)
#     workload_summary['total_cache_hits'] = sum(job['total_cache_hits'] for job in job_summaries)
#     workload_summary['total_cache_misses'] = sum(job['total_cache_misses'] for job in job_summaries)
#     workload_summary['cache_hit(%)'] = sum(job['cache_hit(%)'] for job in job_summaries) / len(job_summaries)
#     workload_summary['gpu_time(%)'] = sum(job['gpu_time(%)'] for job in job_summaries) / len(job_summaries)
#     workload_summary['delay_time(%)'] = sum(job['delay_time(%)'] for job in job_summaries) / len(job_summaries)
#     workload_summary['transformation_time(%)'] = sum(job['transformation_time(%)'] for job in job_summaries) / len(job_summaries)
#     workload_summary['data_fetch_time(%)'] = sum(job['data_fetch_time(%)'] for job in job_summaries) / len(job_summaries)
#     workload_summary['optimal_throughput(batches/s)'] = sum(job['optimal_throughput(batches/s)'] for job in job_summaries)
#     workload_summary['throughput(batches/s)'] = sum(job['throughput(batches/s)'] for job in job_summaries)
#     workload_summary['max_cache_length'] = max(job['max_cache_length'] for job in job_summaries) if job_summaries else 0
#     workload_summary['num_torch_workers'] = list(set(job['num_torch_workers'] for job in job_summaries))
#     workload_summary['total_cache_polling_time (s)'] = sum(job['total_cache_polling_time (s)'] for job in job_summaries)


#     job_summary_file = os.path.join(exp_folder_path, f'{dataloader_name}_{dataset_name}_{workload_type}_job_summary.csv')
#     save_dict_list_to_csv(job_summaries, job_summary_file)

#     workload_summary_file = os.path.join(exp_folder_path, f'{dataloader_name}_{dataset_name}_{workload_type}_summary.csv')
#     save_dict_list_to_csv([workload_summary], workload_summary_file)



if __name__ == "__main__":
    example_folder = r"C:\Users\pw\Desktop\bf-p38xlarge\logs\coco\nas\tensorsocket\2025-09-16_22-14-17"
    global_resource_log = os.path.join(example_folder, "system_resource.log")
    gen_workload_level_report(example_folder, global_resource_log)