
import torch

from src.dataset import load_all_datasets
from src.config import PROCESSED_DATA_DIR, create_directories
from src.utils import configure_runtime, print_memory_usage


def build_combined_graph(datasets):

    features = {}
    metadata = {}

    edge_indices = []
    local_labels = []
    global_labels = []
    dataset_ids = []
    local_node_ids = []

    train_masks = []
    val_masks = []
    test_masks = []

    node_offset = 0
    class_offset = 0

    for dataset_id, (name, item) in enumerate(datasets.items()):

        data = item["data"]

        num_nodes = data.num_nodes
        num_classes = item["num_classes"]

        print(f"Processing {name.upper()}...")

        # Preserve original features
        features[name] = data.x

        # Convert local edges to global edges
        edge_indices.append(
            data.edge_index + node_offset
        )

        # Preserve local and global labels
        local_labels.append(data.y)

        global_labels.append(
            data.y + class_offset
        )

        # Dataset identifiers
        dataset_ids.append(
            torch.full(
                (num_nodes,),
                dataset_id,
                dtype=torch.long
            )
        )

        local_node_ids.append(
            torch.arange(num_nodes)
        )

        # Preserve original dataset splits
        train_masks.append(data.train_mask)
        val_masks.append(data.val_mask)
        test_masks.append(data.test_mask)

        # Store dataset metadata
        metadata[name] = {
            "dataset_id": dataset_id,
            "start_node": node_offset,
            "end_node": node_offset + num_nodes,
            "num_nodes": num_nodes,
            "num_features": data.num_node_features,
            "num_classes": num_classes,
            "class_offset": class_offset
        }

        node_offset += num_nodes
        class_offset += num_classes

    graph = {
        "features": features,
        "metadata": metadata,

        "edge_index": torch.cat(edge_indices, dim=1),

        "y_local": torch.cat(local_labels),
        "y_global": torch.cat(global_labels),

        "dataset_id": torch.cat(dataset_ids),

        "local_node_id": torch.cat(local_node_ids),
        "global_node_id": torch.arange(node_offset),

        "train_mask": torch.cat(train_masks),
        "val_mask": torch.cat(val_masks),
        "test_mask": torch.cat(test_masks),

        "num_nodes": node_offset,
        "num_classes": class_offset
    }

    return graph


def validate_combined_graph(graph):

    num_nodes = graph["num_nodes"]
    edge_index = graph["edge_index"]

    assert edge_index.ndim == 2
    assert edge_index.shape[0] == 2

    assert edge_index.min().item() >= 0
    assert edge_index.max().item() < num_nodes

    # Validate node-level tensors
    for key in [
        "y_local",
        "y_global",
        "dataset_id",
        "local_node_id",
        "global_node_id",
        "train_mask",
        "val_mask",
        "test_mask"
    ]:
        assert graph[key].shape[0] == num_nodes

    # Ensure no artificial cross-dataset edges
    source, target = edge_index

    assert torch.equal(
        graph["dataset_id"][source],
        graph["dataset_id"][target]
    )

    # Validate feature dimensions
    for name, info in graph["metadata"].items():

        assert graph["features"][name].shape == (
            info["num_nodes"],
            info["num_features"]
        )

    # Validate global labels
    assert graph["y_global"].min().item() >= 0

    assert (
        graph["y_global"].max().item()
        < graph["num_classes"]
    )

    # Ensure dataset splits do not overlap
    assert not (
        graph["train_mask"] & graph["val_mask"]
    ).any()

    assert not (
        graph["train_mask"] & graph["test_mask"]
    ).any()

    assert not (
        graph["val_mask"] & graph["test_mask"]
    ).any()

    print("Combined graph validation passed.")


def describe_combined_graph(graph):

    print("\n" + "=" * 50)
    print("COMBINED GRAPH STATISTICS")
    print("=" * 50)

    print("Total nodes:", graph["num_nodes"])

    print(
        "Total edge entries:",
        graph["edge_index"].shape[1]
    )

    print(
        "Total source-specific classes:",
        graph["num_classes"]
    )

    print(
        "Training nodes:",
        graph["train_mask"].sum().item()
    )

    print(
        "Validation nodes:",
        graph["val_mask"].sum().item()
    )

    print(
        "Testing nodes:",
        graph["test_mask"].sum().item()
    )

    print("\nDataset Metadata")

    for name, info in graph["metadata"].items():

        print(f"\n{name.upper()}")

        for key, value in info.items():
            print(f"{key}: {value}")

    print_memory_usage()


def main():

    configure_runtime()
    create_directories()

    datasets = load_all_datasets()

    graph = build_combined_graph(datasets)

    validate_combined_graph(graph)

    describe_combined_graph(graph)

    output_path = (
        PROCESSED_DATA_DIR / "combined_graph.pt"
    )

    torch.save(graph, output_path)

    print(f"\nGraph saved to: {output_path}")


if __name__ == "__main__":

    main()
