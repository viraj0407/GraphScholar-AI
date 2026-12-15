
import time
import gc
import os
import json

from pathlib import Path

import numpy as np
import psutil

from api.inference import (
    DATASETS,
    predict_dataset_node,
    load_model,
    load_benchmark_data,
    benchmark_probabilities
)


PROCESS = psutil.Process(os.getpid())

REPORT_DIR = Path("artifacts/metrics")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def memory_mb():

    return PROCESS.memory_info().rss / (1024 ** 2)


def clear_cache():

    benchmark_probabilities.cache_clear()
    load_benchmark_data.cache_clear()
    load_model.cache_clear()

    gc.collect()


def benchmark(dataset, repetitions=100):

    clear_cache()

    initial_memory = memory_mb()

    start = time.perf_counter()

    predict_dataset_node(dataset, 100)

    cold_latency = (
        time.perf_counter() - start
    ) * 1000

    loaded_memory = memory_mb()

    latencies = []

    for i in range(repetitions):

        node_id = i % DATASETS[dataset]["nodes"]

        start = time.perf_counter()

        predict_dataset_node(
            dataset,
            node_id
        )

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    result = {
        "dataset": dataset,
        "architecture": DATASETS[dataset]["architecture"],
        "requests": repetitions,
        "cold_latency_ms": round(cold_latency, 4),
        "warm_mean_ms": round(float(np.mean(latencies)), 4),
        "warm_median_ms": round(float(np.median(latencies)), 4),
        "warm_p95_ms": round(float(np.percentile(latencies, 95)), 4),
        "warm_p99_ms": round(float(np.percentile(latencies, 99)), 4),
        "initial_memory_mb": round(initial_memory, 2),
        "loaded_memory_mb": round(loaded_memory, 2),
        "final_memory_mb": round(memory_mb(), 2)
    }

    print(json.dumps(result, indent=4))

    return result


if __name__ == "__main__":

    results = []

    for dataset in DATASETS:

        print("\n" + "=" * 50)
        print("BENCHMARK:", dataset.upper())
        print("=" * 50)

        results.append(
            benchmark(dataset)
        )

    output = REPORT_DIR / "system_performance.json"

    output.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    clear_cache()

    print("\nReport saved:", output)
