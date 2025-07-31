import math

# Workload Definition
# ------------------------
dataset_size_gb = 10000              # Dataset size in GB (10 TB)
mini_batch_size_gb = 0.005           # Mini-batch size in GB (5 MB)

num_jobs = 20                        # Number of parallel jobs
num_epochs_per_job = 1               # Epochs per job

# Mini-batches per epoch
mini_batches_per_epoch = math.ceil(dataset_size_gb / mini_batch_size_gb)
job_serving_requests = num_jobs * mini_batches_per_epoch * num_epochs_per_job

# Cache Configuration
# ------------------------
memory_per_lambda_gb = 5
warm_up_frequency_sec = 60
avg_request_duration_ms = 350
avg_warmup_duration_ms = 100

# Number of Lambdas needed
num_lambdas_needed = math.ceil(dataset_size_gb / memory_per_lambda_gb)

# Warm-up invocations per hour
warmup_invocations_per_hour = (3600 / warm_up_frequency_sec) * num_lambdas_needed

# AWS Pricing Parameters
# ------------------------
gb_seconds_cost = 0.0000166667
request_cost = 0.0000002

# Compute Cost Calculation
# ------------------------
# Warm-up
warmup_compute_seconds = warmup_invocations_per_hour * (avg_warmup_duration_ms / 1000)
warmup_gb_seconds = warmup_compute_seconds * memory_per_lambda_gb
hourly_warmup_compute_cost = warmup_gb_seconds * gb_seconds_cost
hourly_warmup_request_cost = warmup_invocations_per_hour * request_cost
hourly_warmup_cost = hourly_warmup_compute_cost + hourly_warmup_request_cost

# Job-serving
job_compute_seconds = job_serving_requests * (avg_request_duration_ms / 1000)
job_gb_seconds = job_compute_seconds * memory_per_lambda_gb
job_compute_cost = job_gb_seconds * gb_seconds_cost
job_request_cost = job_serving_requests * request_cost
total_job_serving_cost = job_compute_cost + job_request_cost

# ------------------------
# Total Cost Calculation
# ------------------------
total_cost = hourly_warmup_cost + total_job_serving_cost

# ------------------------
# Detailed Reporting
# ------------------------
print("=== AWS Lambda Cost Breakdown ===")
print(f"Dataset Size (GB):                   {dataset_size_gb:,}")
print(f"Mini-batches per Epoch:              {mini_batches_per_epoch:,}")
print(f"Total Job-serving Requests:          {job_serving_requests:,}")
print(f"Number of Lambdas Needed:            {num_lambdas_needed:,}")
print("\nWarm-up Costs (Hourly):")
print(f"  Compute Cost:                      ${hourly_warmup_compute_cost:,.2f}")
print(f"  Request Cost:                      ${hourly_warmup_request_cost:,.2f}")
print(f"  Total Warm-up Cost:                ${hourly_warmup_cost:,.2f}")
print("\nJob-serving Costs:")
print(f"  Compute Cost:                      ${job_compute_cost:,.2f}")
print(f"  Request Cost:                      ${job_request_cost:,.2f}")
print(f"  Total Job-serving Cost:            ${total_job_serving_cost:,.2f}")
print("\nTotal Combined Cost:                 ${total_cost:,.2f}")
print("="*50)
