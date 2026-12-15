
import traceback
import numpy as np

from api.inference import (
    DATASETS,
    load_model,
    load_benchmark_data,
    normalize_features,
    run_inference,
    predict_dataset_node
)


def test_dataset(dataset):

    print("\n" + "=" * 60)
    print(f"TESTING DATASET: {dataset.upper()}")
    print("=" * 60)

    try:

        print("\n[1] Loading benchmark data...")

        data = load_benchmark_data(dataset)

        print("Features:", data["node_features"].shape)
        print("Edges:", data["edge_indices"].shape)
        print("Labels:", data["labels"].shape)

        print("[PASS] Dataset loaded")

        print("\n[2] Loading ONNX model...")

        session = load_model(dataset)

        print("Providers:", session.get_providers())

        for item in session.get_inputs():

            print(
                "Input:",
                item.name,
                item.shape,
                item.type
            )

        for item in session.get_outputs():

            print(
                "Output:",
                item.name,
                item.shape,
                item.type
            )

        print("[PASS] Model loaded")

        print("\n[3] Normalizing features...")

        x = normalize_features(
            data["node_features"]
        )

        edges = np.asarray(
            data["edge_indices"],
            dtype=np.int64
        )

        print("Feature shape:", x.shape)
        print("Feature dtype:", x.dtype)
        print("Edge shape:", edges.shape)
        print("Edge dtype:", edges.dtype)
        print("Finite features:", np.isfinite(x).all())

        print("[PASS] Preprocessing")

        print("\n[4] Running ONNX inference...")

        probabilities, elapsed = run_inference(
            dataset,
            x,
            edges
        )

        print("Output shape:", probabilities.shape)
        print("Inference time:", elapsed, "ms")

        print("[PASS] ONNX inference")

        print("\n[5] Testing paper classification...")

        result = predict_dataset_node(
            dataset=dataset,
            node_id=100
        )

        print("Prediction:", result)

        print("[PASS] Paper classification")

    except Exception as error:

        print("\n[FAIL] Inference failed")

        print("Error type:", type(error).__name__)
        print("Error message:", str(error))

        traceback.print_exc()

    finally:

        load_model.cache_clear()
        load_benchmark_data.cache_clear()

        from api.inference import benchmark_probabilities

        benchmark_probabilities.cache_clear()


if __name__ == "__main__":

    for dataset in DATASETS:

        test_dataset(dataset)
