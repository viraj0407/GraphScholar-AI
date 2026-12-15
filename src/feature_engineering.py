
import json
import torch

from src.config import (
    PROCESSED_DATA_DIR,
    METRICS_DIR,
    EMBEDDING_DIM,
    DROPOUT,
    create_directories
)

from src.utils import (
    configure_runtime,
    print_memory_usage
)

from src.preprocessing import (
    preprocess_features,
    feature_statistics
)

from src.models.feature_encoder import (
    MultiDatasetEncoder
)


def main():

    configure_runtime()
    create_directories()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Load combined graph
    graph = torch.load(
        PROCESSED_DATA_DIR / "combined_graph.pt",
        map_location="cpu",
        weights_only=True
    )

    print("\nCombined graph loaded.")

    # Normalize features
    features = preprocess_features(
        graph["features"]
    )

    feature_dims = {
        name: x.shape[1]
        for name, x in features.items()
    }

    print("\nFeature dimensions:", feature_dims)

    # Calculate feature statistics
    report = {}

    for name, x in features.items():

        report[name] = {
            "original": feature_statistics(
                graph["features"][name]
            ),
            "normalized": feature_statistics(x)
        }

        print(f"\n{name.upper()}")

        print("Original:", graph["features"][name].shape)
        print("Normalized:", x.shape)

    # Initialize trainable encoders
    encoder = MultiDatasetEncoder(
        feature_dims=feature_dims,
        embedding_dim=EMBEDDING_DIM,
        dropout=DROPOUT
    ).to(device)

    features = {
        name: x.to(device)
        for name, x in features.items()
    }

    # Test forward pass
    encoder.eval()

    with torch.no_grad():

        embeddings = encoder(
            features,
            graph["metadata"]
        )

    # Validate output
    assert embeddings.shape == (
        graph["num_nodes"],
        EMBEDDING_DIM
    )

    assert torch.isfinite(embeddings).all()

    # Verify gradients can reach every encoder
    encoder.train()

    encoder.zero_grad()

    output = encoder(
        features,
        graph["metadata"]
    )

    test_loss = output.square().mean()

    test_loss.backward()

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in encoder.parameters()
        if p.requires_grad
    )

    encoder.zero_grad()

    total_parameters = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    original_memory = sum(
        x.numel() * x.element_size()
        for x in graph["features"].values()
    ) / 1024**2

    encoded_memory = (
        embeddings.numel()
        * embeddings.element_size()
        / 1024**2
    )

    print("\n" + "=" * 50)
    print("FEATURE ENGINEERING RESULTS")
    print("=" * 50)

    print("Combined nodes:", graph["num_nodes"])

    print("Embedding shape:", embeddings.shape)

    print("Trainable parameters:", total_parameters)

    print(
        "Original feature memory:",
        round(original_memory, 2),
        "MiB"
    )

    print(
        "Encoded feature memory:",
        round(encoded_memory, 2),
        "MiB"
    )

    print(
        "Feature tensor storage reduction:",
        round(
            (1 - encoded_memory / original_memory)
            * 100,
            2
        ),
        "%"
    )

    print("Gradient validation passed.")

    report["combined"] = {
        "embedding_shape": list(embeddings.shape),
        "trainable_parameters": total_parameters,
        "original_memory_mib": original_memory,
        "encoded_memory_mib": encoded_memory,
        "gradient_validation": True
    }

    with open(
        METRICS_DIR / "feature_statistics.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    print_memory_usage()

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":

    main()
