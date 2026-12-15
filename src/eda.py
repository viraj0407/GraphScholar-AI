
import gc
import json

import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx

from torch_geometric.utils import (
    degree,
    homophily,
    to_networkx
)

from src.dataset import load_dataset

from src.config import (
    DATASETS,
    FIGURES_DIR,
    METRICS_DIR,
    create_directories
)

from src.utils import (
    configure_runtime,
    print_memory_usage
)


def analyze_dataset(name, data):

    num_nodes = data.num_nodes
    num_edges = data.num_edges

    # Node degree
    node_degree = degree(
        data.edge_index[0],
        num_nodes=num_nodes
    )

    # NetworkX graph
    graph = to_networkx(
        data,
        to_undirected=True
    )

    components = list(
        nx.connected_components(graph)
    )

    # Class distribution
    class_counts = torch.bincount(
        data.y
    )

    # Feature sparsity
    nonzero_features = torch.count_nonzero(
        data.x
    ).item()

    sparsity = 1 - (
        nonzero_features / data.x.numel()
    )

    # Graph homophily
    edge_homophily = homophily(
        data.edge_index,
        data.y,
        method="edge"
    )

    statistics = {

        "dataset": name,

        "nodes": num_nodes,

        "edge_entries": num_edges,

        "unique_edges": graph.number_of_edges(),

        "features": data.num_node_features,

        "classes": len(class_counts),

        "average_degree": round(
            node_degree.mean().item(), 4
        ),

        "maximum_degree": int(
            node_degree.max().item()
        ),

        "minimum_degree": int(
            node_degree.min().item()
        ),

        "isolated_nodes": int(
            (node_degree == 0).sum().item()
        ),

        "graph_density": nx.density(graph),

        "connected_components": len(components),

        "largest_component": max(
            len(c) for c in components
        ),

        "feature_sparsity": round(
            sparsity, 4
        ),

        "edge_homophily": round(
            edge_homophily, 4
        ),

        "class_imbalance_ratio": round(
            class_counts.max().item()
            / class_counts.min().item(),
            4
        )

    }

    return statistics, node_degree, class_counts, graph


def plot_class_distribution(name, counts):

    plt.figure(figsize=(8, 5))

    plt.bar(
        range(len(counts)),
        counts.tolist()
    )

    plt.title(f"{name} - Class Distribution")

    plt.xlabel("Class ID")
    plt.ylabel("Number of Papers")

    plt.xticks(range(len(counts)))

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_classes.png",
        dpi=150
    )

    plt.close()


def plot_degree_distribution(name, degrees):

    plt.figure(figsize=(8, 5))

    plt.hist(
        degrees.numpy(),
        bins=50
    )

    plt.yscale("log")

    plt.title(f"{name} - Degree Distribution")

    plt.xlabel("Node Degree")
    plt.ylabel("Frequency (Log Scale)")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_degrees.png",
        dpi=150
    )

    plt.close()


def plot_citation_network(name, data, graph):

    # Select a small connected neighborhood
    # instead of visualizing the entire graph.

    start_node = max(
        graph.degree,
        key=lambda item: item[1]
    )[0]

    selected_nodes = [start_node]

    for _, node in nx.bfs_edges(
        graph,
        start_node
    ):

        selected_nodes.append(node)

        if len(selected_nodes) >= 150:
            break

    subgraph = graph.subgraph(
        selected_nodes
    )

    positions = nx.spring_layout(
        subgraph,
        seed=42,
        iterations=30
    )

    colors = [
        int(data.y[node])
        for node in subgraph.nodes()
    ]

    plt.figure(figsize=(10, 8))

    nx.draw_networkx(
        subgraph,
        pos=positions,
        node_color=colors,
        cmap=plt.cm.tab10,
        node_size=45,
        with_labels=False,
        width=0.4,
        alpha=0.8
    )

    plt.title(
        f"{name} - Sample Citation Network"
    )

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_network.png",
        dpi=150
    )

    plt.close()


def main():

    configure_runtime()

    create_directories()

    results = []

    for name in DATASETS:

        print("\n" + "=" * 50)
        print(f"Analyzing {name.upper()}")
        print("=" * 50)

        data = load_dataset(name)

        stats, degrees, counts, graph = (
            analyze_dataset(name, data)
        )

        results.append(stats)

        for key, value in stats.items():

            print(f"{key}: {value}")

        plot_class_distribution(
            name, counts
        )

        plot_degree_distribution(
            name, degrees
        )

        plot_citation_network(
            name, data, graph
        )

        del data, degrees, counts, graph

        load_dataset.cache_clear()

        gc.collect()

        print_memory_usage()

    # Save CSV report
    dataframe = pd.DataFrame(results)

    dataframe.to_csv(
        METRICS_DIR / "dataset_statistics.csv",
        index=False
    )

    # Save JSON report
    with open(
        METRICS_DIR / "dataset_statistics.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nEDA completed successfully.")

    print(f"Figures: {FIGURES_DIR}")

    print(f"Reports: {METRICS_DIR}")


if __name__ == "__main__":

    main()
