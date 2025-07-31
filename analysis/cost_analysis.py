#!/usr/bin/env python3
import pandas as pd

# === CONFIGURE THESE TO YOUR SCENARIO ===
lookup_rates = [100, 500, 1000, 5000]      # lookups per second to sweep
latency_ms = 50                           # avg latency per lookup (ms)
memory_gb = 1                             # GB of memory allocated per Lambda
provisioned_concurrency = 50              # number of Lambdas kept warm
# AWS pricing (update as needed)
invocation_cost_per_call = 0.20 / 1_000_000     # $0.20 per 1M calls
duration_cost_per_gb_second = 0.000016667       # $ / GB-second
redis_hourly_cost = 9.98                        # $ per hour for one Redis node

# === DERIVED CONSTANTS ===
latency_sec = latency_ms / 1000.0
seconds_per_day = 24 * 3600

def compute_lambda_cost(rate):
    calls_per_day = rate * seconds_per_day
    # invocation fees
    cost_inv = calls_per_day * invocation_cost_per_call
    # compute (duration) fees
    cost_dur = calls_per_day * memory_gb * latency_sec * duration_cost_per_gb_second
    # provisioned concurrency idle fees
    idle_gb_s = provisioned_concurrency * memory_gb * seconds_per_day
    cost_idle = idle_gb_s * duration_cost_per_gb_second
    total = cost_inv + cost_dur + cost_idle
    return cost_inv, cost_dur, cost_idle, total

def compute_redis_cost():
    return redis_hourly_cost * 24

def main():
    rows = []
    redis_daily = compute_redis_cost()
    for rate in lookup_rates:
        inv, dur, idle, total = compute_lambda_cost(rate)
        rows.append({
            "Lookups/sec": rate,
            "Invocation ($/day)": round(inv, 2),
            "Compute ($/day)": round(dur, 2),
            "Provisioned Idle ($/day)": round(idle, 2),
            "Lambda Total ($/day)": round(total, 2),
            "Redis ($/day)": round(redis_daily, 2),
        })

    df = pd.DataFrame(rows)
    print("\n=== Daily Cost Comparison ===")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
