
import time
from collections import deque
from threading import RLock

from pathlib import Path
from functools import lru_cache

import numpy as np
import onnxruntime as ort


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = BASE_DIR / "artifacts"

ONNX_DIR = ARTIFACTS_DIR / "onnx"

DATA_DIR = ARTIFACTS_DIR / "inference_data"

METRICS_DIR = ARTIFACTS_DIR / "metrics"


DATASETS = {

    "cora": {
        "name": "Cora",
        "nodes": 2708,
        "features": 1433,
        "classes": 7,
        "architecture": "GAT",
        "model": "cora_gat.onnx"
    },

    "citeseer": {
        "name": "CiteSeer",
        "nodes": 3327,
        "features": 3703,
        "classes": 6,
        "architecture": "GCN",
        "model": "citeseer_gcn.onnx"
    },

    "pubmed": {
        "name": "PubMed",
        "nodes": 19717,
        "features": 500,
        "classes": 3,
        "architecture": "GCN",
        "model": "pubmed_gcn.onnx"
    }

}


MAX_NODES = 500
MAX_EDGES = 10000
MAX_RETURNED_NODES = 100

# Serialize expensive inference to avoid CPU oversubscription.
_INFERENCE_LOCK = RLock()


# =====================================
# MODEL LOADING AND CACHING
# =====================================

@lru_cache(maxsize=1)
def load_model(dataset):

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")
    config = DATASETS[dataset]

    model_path = ONNX_DIR / config["model"]

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model unavailable: {model_path.name}"
        )

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2

    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


# =====================================
# DATASET LOADING
# =====================================

@lru_cache(maxsize=1)
def load_benchmark_data(dataset):
    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")

    path = DATA_DIR / f"{dataset}.npz"

    if not path.is_file():

        raise FileNotFoundError(
            f"Benchmark data unavailable: {dataset}"
        )

    with np.load(path, allow_pickle=False) as data:

        return {
            "node_features": data["node_features"],
            "edge_indices": data["edge_indices"],
            "labels": data["labels"]
        }


# =====================================
# FEATURE PREPROCESSING
# =====================================

def normalize_features(x):

    x = np.asarray(
        x,
        dtype=np.float32
    )

    if x.ndim != 2:
        raise ValueError("Node features must be a 2D matrix.")

    if not np.isfinite(x).all():

        raise ValueError(
            "Features contain NaN or infinity."
        )

    row_sum = np.abs(x).sum(
        axis=1,
        keepdims=True
    )

    normalized = x / np.maximum(
        row_sum,
        1e-12
    )

    if not np.isfinite(normalized).all():

        raise ValueError(
            "Feature normalization failed."
        )

    return np.ascontiguousarray(normalized)


# =====================================
# GRAPH INPUT VALIDATION
# =====================================

def validate_graph(
    dataset,
    node_features,
    edge_indices
):

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")
    config = DATASETS[dataset]

    x = np.asarray(
        node_features,
        dtype=np.float32
    )

    if x.ndim != 2:

        raise ValueError(
            "Node features must be a 2D matrix."
        )

    if x.shape[1] != config["features"]:

        raise ValueError(
            f"Expected {config['features']} "
            f"features, received {x.shape[1]}."
        )

    if not 1 <= x.shape[0] <= MAX_NODES:

        raise ValueError(
            f"Node count must be between "
            f"1 and {MAX_NODES}."
        )

    if not np.isfinite(x).all():

        raise ValueError(
            "Features must contain finite numbers."
        )

    if edge_indices is None:

        edges = np.empty(
            (2, 0),
            dtype=np.int64
        )

    else:

        edges = np.asarray(
            edge_indices,
            dtype=np.int64
        )

    if edges.ndim != 2 or edges.shape[0] != 2:

        raise ValueError(
            "Edge indices must have shape [2, E]."
        )

    if edges.shape[1] > MAX_EDGES:

        raise ValueError(
            f"Maximum {MAX_EDGES} edges allowed."
        )

    if edges.size:

        if edges.min() < 0:

            raise ValueError(
                "Negative node indices are invalid."
            )

        if edges.max() >= x.shape[0]:

            raise ValueError(
                "Edge index exceeds node count."
            )

    return (
        normalize_features(x),
        np.ascontiguousarray(edges)
    )


# =====================================
# SOFTMAX
# =====================================

def softmax(logits):

    shifted = logits - logits.max(
        axis=1,
        keepdims=True
    )

    exp = np.exp(shifted)

    return exp / exp.sum(
        axis=1,
        keepdims=True
    )


# =====================================
# ONNX INFERENCE
# =====================================

def run_inference(dataset, x, edges):

    with _INFERENCE_LOCK:
        return _run_inference(dataset, x, edges)


def _run_inference(dataset, x, edges):
    session = load_model(dataset)

    start = time.perf_counter()

    logits = session.run(
        ["logits"],
        {
            "node_features": np.asarray(
                x,
                dtype=np.float32
            ),
            "edge_indices": np.asarray(
                edges,
                dtype=np.int64
            )
        }
    )[0]

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    expected_shape = (
        x.shape[0],
        DATASETS[dataset]["classes"]
    )

    if logits.shape != expected_shape:

        raise RuntimeError(
            "Unexpected model output shape."
        )

    if not np.isfinite(logits).all():

        raise RuntimeError(
            "Model returned invalid predictions."
        )

    return softmax(logits), elapsed


# =====================================
# FORMAT PREDICTIONS
# =====================================

def format_prediction(probabilities, node_id):

    values = probabilities[node_id]

    predicted_class = int(
        np.argmax(values)
    )

    return {

        "node_id": int(node_id),

        "predicted_class": predicted_class,

        "class_name": f"Class_{predicted_class}",

        "confidence": float(
            values[predicted_class]
        ),

        "probabilities": [
            {
                "class_id": i,
                "probability": float(value)
            }
            for i, value in enumerate(values)
        ]

    }


# =====================================
# CUSTOM GRAPH PREDICTION
# =====================================

def predict_graph(
    dataset,
    node_features,
    edge_indices=None,
    node_indices=None
):

    x, edges = validate_graph(
        dataset,
        node_features,
        edge_indices
    )

    if node_indices is None:

        node_indices = list(
            range(
                min(
                    x.shape[0],
                    MAX_RETURNED_NODES
                )
            )
        )

    if len(node_indices) > MAX_RETURNED_NODES:

        raise ValueError(
            "Too many requested predictions."
        )

    for index in node_indices:

        if not 0 <= index < x.shape[0]:

            raise ValueError(
                f"Invalid node index: {index}"
            )

    probabilities, elapsed = run_inference(
        dataset,
        x,
        edges
    )

    return {

        "dataset": dataset,

        "model": DATASETS[dataset]["architecture"],

        "num_nodes": int(x.shape[0]),

        "num_edges": int(edges.shape[1]),

        "inference_time_ms": round(elapsed, 4),

        "predictions": [
            format_prediction(
                probabilities,
                index
            )
            for index in node_indices
        ]

    }


# =====================================
# BENCHMARK PREDICTION CACHE
# =====================================

@lru_cache(maxsize=3)
def benchmark_probabilities(dataset):

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")

    data = load_benchmark_data(dataset)

    x = normalize_features(
        data["node_features"]
    )

    edges = data["edge_indices"]

    probabilities, _ = run_inference(
        dataset,
        x,
        edges
    )

    probabilities.setflags(write=False)
    return probabilities


@lru_cache(maxsize=3)
def load_benchmark_labels(dataset):

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")

    path = DATA_DIR / f"{dataset}.npz"

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark data unavailable: {dataset}"
        )

    with np.load(path, allow_pickle=False) as data:

        labels = np.asarray(data["labels"], dtype=np.int64)
    if labels.shape != (DATASETS[dataset]["nodes"],):
        raise RuntimeError("Unexpected benchmark label shape.")
    labels.setflags(write=False)
    return labels


def predict_dataset_node(dataset, node_id):

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")

    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")
    config = DATASETS[dataset]

    if not 0 <= node_id < config["nodes"]:

        raise ValueError(
            "Node ID is outside dataset range."
        )

    start = time.perf_counter()

    with _INFERENCE_LOCK:
        probabilities = benchmark_probabilities(dataset)

    prediction = format_prediction(
        probabilities,
        node_id
    )

    labels = load_benchmark_labels(dataset)

    actual_class = int(labels[node_id])

    return {
        "dataset": dataset,

        "model": config["architecture"],

        **prediction,

        "actual_class": actual_class,

        "correct": (
            prediction["predicted_class"]
            == actual_class
        ),

        "lookup_time_ms": round(
            (time.perf_counter() - start) * 1000,
            4
        )
    }

   


# =====================================
# GRAPH ANALYTICS
# =====================================

def analyze_graph(num_nodes, edge_indices):

    edges = np.asarray(
        edge_indices,
        dtype=np.int64
    )

    if not 1 <= num_nodes <= MAX_NODES:

        raise ValueError("Invalid node count.")

    if edges.ndim != 2 or edges.shape[0] != 2:

        raise ValueError(
            "Edges must have shape [2, E]."
        )

    if edges.shape[1] > MAX_EDGES:

        raise ValueError("Too many edges.")

    if edges.size:

        if edges.min() < 0 or edges.max() >= num_nodes:

            raise ValueError("Invalid edge indices.")

    # Convert to a simple undirected graph.
    # Remove duplicate edges and self-loops.

    unique_edges = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in zip(edges[0], edges[1])
        if a != b
    }

    degree = np.zeros(
        num_nodes,
        dtype=np.int64
    )

    for a, b in unique_edges:

        degree[a] += 1
        degree[b] += 1

    possible_edges = (
        num_nodes * (num_nodes - 1) / 2
    )

    density = (
        len(unique_edges) / possible_edges
        if possible_edges else 0.0
    )

    return {

        "num_nodes": num_nodes,

        "edge_entries": int(edges.shape[1]),

        "unique_undirected_edges": len(unique_edges),

        "average_degree": float(degree.mean()),

        "maximum_degree": int(degree.max()),

        "minimum_degree": int(degree.min()),

        "isolated_nodes": int(
            np.sum(degree == 0)
        ),

        "graph_density": float(density),

        "node_degrees": degree.tolist()

    }

@lru_cache(maxsize=3)
def load_citation_graph(dataset):
    """Cache immutable adjacency lists without loading node features."""
    labels = load_benchmark_labels(dataset)
    path = DATA_DIR / f"{dataset}.npz"
    with np.load(path, allow_pickle=False) as data:
        edges = np.asarray(data["edge_indices"], dtype=np.int64)
    if labels.shape != (DATASETS[dataset]["nodes"],):
        raise RuntimeError("Unexpected benchmark label shape.")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise RuntimeError("Invalid benchmark edge shape.")
    if edges.size and (edges.min() < 0 or edges.max() >= len(labels)):
        raise RuntimeError("Invalid benchmark edge indices.")
    adjacency = [set() for _ in labels]
    for a, b in edges.T:
        a, b = int(a), int(b)
        if a != b:
            adjacency[a].add(b)
            adjacency[b].add(a)
    return labels, tuple(tuple(sorted(row)) for row in adjacency)


def citation_neighborhood(dataset, node_id, hops=2, limit=100):
    """Return a bounded, induced undirected citation neighborhood."""
    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset.")
    if not 1 <= hops <= 2:
        raise ValueError("Hops must be between 1 and 2.")
    if not 1 <= limit <= 100:
        raise ValueError("Node limit must be between 1 and 100.")
    if not 0 <= node_id < DATASETS[dataset]["nodes"]:
        raise ValueError("Node ID is outside dataset range.")
    labels, adjacency = load_citation_graph(dataset)
    seen = {node_id}
    queue = deque([(node_id, 0)])
    truncated = False
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        for neighbor in adjacency[node]:
            if neighbor in seen:
                continue
            if len(seen) >= limit:
                truncated = True
                continue
            seen.add(neighbor)
            queue.append((neighbor, depth + 1))
    return {
        "dataset": dataset,
        "center": int(node_id),
        "hops": int(hops),
        "truncated": truncated,
        "nodes": [{"id": int(n), "class_id": int(labels[n])} for n in sorted(seen)],
        "edges": [{"source": int(n), "target": int(m)}
                  for n in sorted(seen) for m in adjacency[n] if m in seen and n < m],
    }
