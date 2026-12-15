import requests
import time
import statistics

url = "http://127.0.0.1:8000/predict/dataset_node"

times = []

for node_id in [100, 101, 102, 103, 104]:

    start = time.perf_counter()

    response = requests.post(
        url,
        json={
            "dataset": "cora",
            "node_id": node_id
        },
        timeout=60
    )

    response.raise_for_status()

    elapsed = (time.perf_counter() - start) * 1000

    result = response.json()

    times.append(elapsed)

    print(
        f"Node: {node_id} | "
        f"API latency: {elapsed:.2f} ms | "
        f"Lookup: {result['lookup_time_ms']:.4f} ms | "
        f"Correct: {result['correct']}"
    )

print("Median latency:", statistics.median(times), "ms")

import requests

url = "http://127.0.0.1:8000/predict/dataset_node"

for dataset in ["cora", "citeseer", "pubmed"]:

    response = requests.post(
        url,
        json={
            "dataset": dataset,
            "node_id": 100
        },
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    print(
        f"Dataset: {dataset} | "
        f"Model: {result['model']} | "
        f"Prediction: {result['predicted_class']} | "
        f"Actual: {result['actual_class']} | "
        f"Confidence: {result['confidence']:.2%} | "
        f"Time: {result['lookup_time_ms']:.2f} ms"
    )

    """
Example output:Node: 
100 | API latency: 1801.20 ms | Lookup: 523.0018 ms | Correct: True
Node: 101 | API latency: 11.03 ms | Lookup: 0.0454 ms | Correct: True
Node: 102 | API latency: 13.43 ms | Lookup: 0.0571 ms | Correct: True
Node: 103 | API latency: 30.60 ms | Lookup: 0.0625 ms | Correct: True
Node: 104 | API latency: 39.00 ms | Lookup: 0.1211 ms | Correct: True
Median latency: 30.600800000684103 ms
Dataset: cora | Model: GAT | Prediction: 0 | Actual: 0 | Confidence: 24.94% | Time: 0.06 ms
Dataset: citeseer | Model: GCN | Prediction: 3 | Actual: 3 | Confidence: 34.45% | Time: 665.72 ms
Dataset: pubmed | Model: GCN | Prediction: 1 | Actual: 1 | Confidence: 60.22% | Time: 563.56 ms
"""