
from functools import lru_cache

import torch

from torch_geometric.datasets import Planetoid

from src.config import (
    DATASETS,
    RAW_DATA_DIR,
    create_directories
)

from src.utils import (
    configure_runtime,
    print_memory_usage
)


# ------------------------------------
# LOAD INDIVIDUAL DATASET
# ------------------------------------

@lru_cache(maxsize=1)
def load_dataset(name):

    name = name.lower()

    if name not in DATASETS:

        raise ValueError(
            f"Unsupported dataset: {name}"
        )

    config = DATASETS[name]

    dataset = Planetoid(

        root=str(RAW_DATA_DIR / "Planetoid"),

        name=config["name"],

        split="public"

    )

    data = dataset[0]

    return data


# ------------------------------------
# VALIDATE DATASET
# ------------------------------------

def validate_dataset(name, data):

    config = DATASETS[name]

    assert data.num_nodes == config["num_nodes"]

    assert (
        data.num_node_features
        == config["num_features"]
    )

    assert (
        data.edge_index.ndim == 2
        and data.edge_index.shape[0] == 2
    )

    assert data.y.shape[0] == data.num_nodes

    assert torch.isfinite(data.x).all()

    assert data.y.min().item() >= 0

    assert (
        data.y.max().item()
        < config["num_classes"]
    )

    assert data.edge_index.min().item() >= 0

    assert (
        data.edge_index.max().item()
        < data.num_nodes
    )

    assert not (
        data.train_mask & data.val_mask
    ).any()

    assert not (
        data.train_mask & data.test_mask
    ).any()

    assert not (
        data.val_mask & data.test_mask
    ).any()

    print(f"{config['name']} validation passed.")


# ------------------------------------
# LOAD ALL DATASETS
# ------------------------------------

def load_all_datasets():

    datasets = {}

    for name, config in DATASETS.items():

        print(f"\nLoading {config['name']}...")

        data = load_dataset(name)

        validate_dataset(name, data)

        datasets[name] = {

            "name": config["name"],

            "data": data,

            "num_features": config["num_features"],

            "num_classes": config["num_classes"]

        }

    return datasets


# ------------------------------------
# DATASET STATISTICS
# ------------------------------------

def describe_dataset(name, data):

    print("\n" + "=" * 50)

    print("Dataset:", DATASETS[name]["name"])

    print("=" * 50)

    print("Number of Nodes:", data.num_nodes)

    print("Number of Edges:", data.num_edges)

    print("Number of Features:", data.num_node_features)

    print("Number of Classes:", DATASETS[name]["num_classes"])

    print("\nDataset Splits")

    print("Training:", data.train_mask.sum().item())

    print("Validation:", data.val_mask.sum().item())

    print("Testing:", data.test_mask.sum().item())

    print("\nGraph Properties")

    print("Undirected:", data.is_undirected())

    print("Self Loops:", data.has_self_loops())

    print("Isolated Nodes:", data.has_isolated_nodes())

    print("\nTensor Shapes")

    print("Features:", data.x.shape)

    print("Edges:", data.edge_index.shape)

    print("Labels:", data.y.shape)

    print("\nClass Distribution")

    print(torch.bincount(data.y).tolist())


# ------------------------------------
# MAIN EXECUTION
# ------------------------------------

if __name__ == "__main__":

    configure_runtime()

    create_directories()

    datasets = load_all_datasets()

    total_nodes = 0
    total_edges = 0
    total_classes = 0

    for name, item in datasets.items():

        data = item["data"]

        describe_dataset(name, data)

        total_nodes += data.num_nodes

        total_edges += data.num_edges

        total_classes += item["num_classes"]

    print("\n" + "=" * 50)

    print("COMBINED DATASET STATISTICS")

    print("=" * 50)

    print("Total Nodes:", total_nodes)

    print("Total Edges:", total_edges)

    print("Total Source-Specific Classes:", total_classes)

    print_memory_usage()
