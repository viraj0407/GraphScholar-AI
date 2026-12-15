
import numpy as np
import pytest

from fastapi.testclient import TestClient

from api.main import app

from api.inference import (
    DATASETS,
    normalize_features,
    validate_graph,
    softmax,
    analyze_graph,
    citation_neighborhood,
    predict_dataset_node,
    load_model,
    load_benchmark_data,
    benchmark_probabilities
)


client = TestClient(app)


# =====================================
# UNIT TESTING
# =====================================

def test_feature_normalization():

    x = np.array([
        [1, 2, 3],
        [0, 0, 0]
    ], dtype=np.float32)

    result = normalize_features(x)

    assert np.isfinite(result).all()

    assert np.isclose(result[0].sum(), 1)

    assert np.all(result[1] == 0)


def test_invalid_features():

    with pytest.raises(ValueError):

        normalize_features(
            np.array([[np.nan, 1]])
        )


def test_softmax():

    logits = np.array([
        [1, 2, 3],
        [1000, 2000, 3000]
    ], dtype=np.float32)

    probabilities = softmax(logits)

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_graph_validation():

    x = np.ones(
        (3, DATASETS["cora"]["features"]),
        dtype=np.float32
    )

    edges = [
        [0, 1, 1, 2],
        [1, 0, 2, 1]
    ]

    features, edge_index = validate_graph(
        "cora", x, edges
    )

    assert features.shape == (3, 1433)

    assert edge_index.shape == (2, 4)


def test_invalid_feature_dimensions():

    with pytest.raises(ValueError):

        validate_graph(
            "cora",
            [[1, 2, 3]],
            None
        )


def test_invalid_edges():

    x = np.ones((3, 1433))

    with pytest.raises(ValueError):

        validate_graph(
            "cora",
            x,
            [[0, 1], [1, 10]]
        )


# =====================================
# GRAPH ALGORITHM TESTING
# =====================================

def test_graph_analysis():

    result = analyze_graph(
        6,
        [
            [0, 1, 1, 2, 2, 3, 3, 4],
            [1, 0, 2, 1, 3, 2, 4, 3]
        ]
    )

    assert result["num_nodes"] == 6

    assert result["unique_undirected_edges"] == 4

    assert result["isolated_nodes"] == 1

    assert result["node_degrees"] == [
        1, 2, 2, 2, 1, 0
    ]


def test_graph_duplicate_edges():

    result = analyze_graph(
        3,
        [
            [0, 1, 0, 1, 2],
            [1, 0, 1, 0, 2]
        ]
    )

    assert result["unique_undirected_edges"] == 1


# =====================================
# API INTEGRATION TESTING
# =====================================

@pytest.mark.parametrize(
    "endpoint",
    [
        "/",
        "/api",
        "/health",
        "/datasets",
        "/metrics",
        "/docs",
        "/static/style.css",
        "/static/script.js"
    ]
)
def test_api_endpoints(endpoint):

    response = client.get(endpoint)

    assert response.status_code == 200


def test_dataset_information():

    response = client.get("/datasets")

    datasets = response.json()["datasets"]

    assert len(datasets) == 3

    assert sum(
        d["nodes"] for d in datasets
    ) == 25752


def test_health():

    response = client.get("/health")

    result = response.json()

    assert result["status"] == "healthy"

    for model in result["models"].values():

        assert model["model_available"]

        assert model["dataset_available"]


# =====================================
# REAL ONNX MODEL TESTING
# =====================================

@pytest.mark.parametrize(
    "dataset",
    ["cora", "citeseer", "pubmed"]
)
def test_model_loading(dataset):

    session = load_model(dataset)

    inputs = {
        item.name
        for item in session.get_inputs()
    }

    assert "node_features" in inputs

    assert "edge_indices" in inputs

    assert "CPUExecutionProvider" in (
        session.get_providers()
    )


@pytest.mark.parametrize(
    "dataset",
    ["cora", "citeseer", "pubmed"]
)
def test_real_model_prediction(dataset):

    result = predict_dataset_node(
        dataset,
        node_id=100
    )

    num_classes = DATASETS[dataset]["classes"]

    assert 0 <= result["predicted_class"] < num_classes

    assert 0 <= result["confidence"] <= 1

    probabilities = [
        item["probability"]
        for item in result["probabilities"]
    ]

    assert len(probabilities) == num_classes

    assert np.isclose(
        sum(probabilities),
        1.0,
        atol=1e-5
    )

    assert result["lookup_time_ms"] >= 0


@pytest.mark.parametrize(
    "dataset",
    ["cora", "citeseer", "pubmed"]
)
def test_prediction_api(dataset):

    response = client.post(
        "/predict/dataset_node",
        json={
            "dataset": dataset,
            "node_id": 100
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["dataset"] == dataset

    assert result["node_id"] == 100


# =====================================
# CITATION EXPLORER TESTING
# =====================================

@pytest.mark.parametrize(
    "dataset",
    ["cora", "citeseer", "pubmed"]
)
def test_citation_neighborhood(dataset):

    result = citation_neighborhood(
        dataset,
        node_id=100,
        hops=2,
        limit=50
    )

    node_ids = {
        node["id"]
        for node in result["nodes"]
    }

    assert 100 in node_ids

    assert len(node_ids) <= 50

    for edge in result["edges"]:

        assert edge["source"] in node_ids

        assert edge["target"] in node_ids


# =====================================
# INPUT VALIDATION AND SECURITY
# =====================================

@pytest.mark.parametrize(
    "payload,expected_status",
    [
        ({"dataset": "invalid", "node_id": 100}, 422),
        ({"dataset": "cora", "node_id": -1}, 422),
        ({"dataset": "cora", "node_id": 999999}, 400),
        ({"dataset": "cora", "node_id": "abc"}, 422),
        ({"dataset": "cora", "node_id": True}, 422)
    ]
)
def test_invalid_prediction_requests(
    payload,
    expected_status
):

    response = client.post(
        "/predict/dataset_node",
        json=payload
    )

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    "params",
    [
        {"hops": 0},
        {"hops": 10},
        {"limit": 0},
        {"limit": 10000},
        {"node_id": -1}
    ]
)
def test_invalid_neighborhood_requests(params):

    response = client.get(
        "/graph/neighborhood",
        params=params
    )

    assert response.status_code == 422


# =====================================
# CACHE TESTING
# =====================================

def test_prediction_cache():

    benchmark_probabilities.cache_clear()

    first = benchmark_probabilities("cora")

    second = benchmark_probabilities("cora")

    assert first is second

    assert benchmark_probabilities.cache_info().hits >= 1


def test_dataset_cache():

    load_benchmark_data.cache_clear()

    first = load_benchmark_data("cora")

    second = load_benchmark_data("cora")

    assert first is second


# =====================================
# ADDITIONAL COVERAGE TESTS
# =====================================

@pytest.mark.parametrize("dataset", list(DATASETS))
def test_custom_graph_prediction(dataset):

    feature_count = DATASETS[dataset]["features"]
    num_classes = DATASETS[dataset]["classes"]

    x = np.ones(
        (5, feature_count),
        dtype=np.float32
    )

    response = client.post(
        "/predict",
        json={
            "dataset": dataset,
            "node_features": x.tolist(),
            "edge_indices": [
                [0, 1, 1, 2, 2, 3, 3, 4],
                [1, 0, 2, 1, 3, 2, 4, 3]
            ],
            "node_indices": [0, 2, 4]
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["num_nodes"] == 5
    assert result["num_edges"] == 8
    assert len(result["predictions"]) == 3

    for prediction in result["predictions"]:

        assert 0 <= prediction["predicted_class"] < num_classes

        assert len(
            prediction["probabilities"]
        ) == num_classes

        assert np.isclose(
            sum(
                p["probability"]
                for p in prediction["probabilities"]
            ),
            1.0,
            atol=1e-5
        )


@pytest.mark.parametrize("dataset", list(DATASETS))
def test_info_endpoint(dataset):

    response = client.get(
        "/info",
        params={"dataset": dataset}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["dataset"] == dataset
    assert result["features"] == DATASETS[dataset]["features"]
    assert result["classes"] == DATASETS[dataset]["classes"]


def test_graph_analysis_api():

    response = client.post(
        "/graph/analyze",
        json={
            "num_nodes": 4,
            "edge_indices": [
                [0, 1, 1, 2],
                [1, 0, 2, 1]
            ]
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["unique_undirected_edges"] == 2
    assert result["isolated_nodes"] == 1


def test_neighborhood_api():

    response = client.get(
        "/graph/neighborhood",
        params={
            "dataset": "cora",
            "node_id": 100,
            "hops": 2,
            "limit": 20
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["center"] == 100
    assert len(result["nodes"]) <= 20


def test_invalid_custom_prediction():

    response = client.post(
        "/predict",
        json={
            "dataset": "cora",
            "node_features": [[1, 2, 3]],
            "edge_indices": [[], []]
        }
    )

    assert response.status_code == 400


def test_invalid_graph_analysis():

    response = client.post(
        "/graph/analyze",
        json={
            "num_nodes": 3,
            "edge_indices": [[0, 1], [1, 99]]
        }
    )

    assert response.status_code == 400


def test_neighborhood_invalid_node():

    response = client.get(
        "/graph/neighborhood",
        params={
            "dataset": "cora",
            "node_id": 999999
        }
    )

    assert response.status_code == 400


def test_invalid_custom_node_index():

    x = np.ones((3, 1433)).tolist()

    response = client.post(
        "/predict",
        json={
            "dataset": "cora",
            "node_features": x,
            "edge_indices": [[], []],
            "node_indices": [99]
        }
    )

    assert response.status_code == 400

def test_multi_dataset_prediction_cache():

    benchmark_probabilities.cache_clear()

    for dataset in DATASETS:
        predict_dataset_node(dataset, 100)

    initial = benchmark_probabilities.cache_info()

    for dataset in DATASETS:
        predict_dataset_node(dataset, 101)

    final = benchmark_probabilities.cache_info()

    assert final.currsize == 3

    assert final.misses == initial.misses

    assert final.hits == initial.hits + 3