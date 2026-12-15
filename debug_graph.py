
import traceback
import time
import random

from api.inference import (
    DATASETS,
    load_benchmark_data,
    citation_neighborhood,
    predict_dataset_node
)


random.seed(42)

passed = 0
failed = 0

for dataset, config in DATASETS.items():

    print("\n" + "=" * 60)
    print("TESTING:", dataset.upper())
    print("=" * 60)

    try:

        data = load_benchmark_data(dataset)

        print("Available keys:", list(data.keys()))
        print("Labels:", data["labels"].shape)
        print("Edges:", data["edge_indices"].shape)

        predict_dataset_node(dataset, 100)

    except Exception:

        traceback.print_exc()
        continue

    node_ids = [
        0,
        100,
        config["nodes"] - 1
    ]

    node_ids += random.sample(
        range(config["nodes"]),
        10
    )

    for node_id in node_ids:

        try:

            start = time.perf_counter()

            result = citation_neighborhood(
                dataset=dataset,
                node_id=node_id,
                hops=2,
                limit=50
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            assert result["center"] == node_id
            assert len(result["nodes"]) <= 50

            print(
                f"[PASS] Node: {node_id} | "
                f"Nodes: {len(result['nodes'])} | "
                f"Edges: {len(result['edges'])} | "
                f"Time: {elapsed:.2f} ms"
            )

            passed += 1

        except Exception as error:

            failed += 1

            print(
                f"[FAIL] Node: {node_id}"
            )

            print(
                "Error type:",
                type(error).__name__
            )

            print("Error:", str(error))

            traceback.print_exc()


print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print("Passed:", passed)
print("Failed:", failed)
