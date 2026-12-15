
import csv
import logging

from pathlib import Path
from typing import Literal

from fastapi import (
    FastAPI,
    Request,
    Query
)

from fastapi.responses import (
    JSONResponse,
    FileResponse
)

from fastapi.staticfiles import StaticFiles

from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    FiniteFloat
)

from api.inference import (
    DATASETS,
    ONNX_DIR,
    DATA_DIR,
    METRICS_DIR,
    MAX_NODES,
    MAX_EDGES,
    MAX_RETURNED_NODES,
    predict_graph,
    predict_dataset_node,
    analyze_graph,
    citation_neighborhood
)


# =====================================
# APPLICATION CONFIGURATION
# =====================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("graphscholar")

BASE_DIR = Path(__file__).resolve().parents[1]

STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="GraphScholar AI",
    description=(
        "Multi-domain research intelligence platform "
        "using Graph Neural Networks and ONNX Runtime."
    ),
    version="1.0.0"
)

DatasetName = Literal[
    "cora",
    "citeseer",
    "pubmed"
]


# =====================================
# STATIC FILE CONFIGURATION
# =====================================

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


# =====================================
# REQUEST SCHEMAS
# =====================================

class GraphPredictRequest(BaseModel):

    dataset: DatasetName = "cora"

    node_features: list[list[FiniteFloat]] = Field(
        min_length=1,
        max_length=MAX_NODES
    )

    edge_indices: list[list[StrictInt]] | None = Field(
        default=None,
        min_length=2,
        max_length=2
    )

    node_indices: list[StrictInt] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_RETURNED_NODES
    )


class DatasetNodeRequest(BaseModel):

    dataset: DatasetName = "cora"

    node_id: StrictInt = Field(ge=0)


class GraphAnalysisRequest(BaseModel):

    num_nodes: StrictInt = Field(
        ge=1,
        le=MAX_NODES
    )

    edge_indices: list[list[StrictInt]] = Field(
        min_length=2,
        max_length=2
    )


# =====================================
# EXCEPTION HANDLING
# =====================================

@app.exception_handler(ValueError)
async def validation_error(
    request: Request,
    exc: ValueError
):

    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)}
    )


@app.exception_handler(FileNotFoundError)
async def missing_artifact(
    request: Request,
    exc: FileNotFoundError
):

    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)}
    )


@app.exception_handler(Exception)
async def internal_error(
    request: Request,
    exc: Exception
):

    logger.error(
        "Unexpected application error: %s %s",
        request.method,
        request.url.path,
        exc_info=exc
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error."
        }
    )


# =====================================
# FRONTEND HOMEPAGE
# =====================================

@app.get("/", include_in_schema=False)
def dashboard():

    path = STATIC_DIR / "index.html"
    if not path.is_file():
        raise FileNotFoundError("Dashboard unavailable.")
    return FileResponse(path)


# =====================================
# APPLICATION INFORMATION
# =====================================

@app.get("/api")
def home():

    return {
        "application": "GraphScholar AI",
        "version": "1.0.0",
        "description": (
            "Multi-domain research intelligence platform"
        ),
        "datasets": list(DATASETS),
        "documentation": "/docs",
        "health": "/health",
        "dashboard": "/"
    }


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    models = {}

    for name, config in DATASETS.items():

        models[name] = {
            "model_available": (
                ONNX_DIR / config["model"]
            ).is_file(),

            "dataset_available": (
                DATA_DIR / f"{name}.npz"
            ).is_file()
        }

    ready = all(
        item["model_available"]
        and item["dataset_available"]
        for item in models.values()
    )

    return {
        "status": (
            "healthy" if ready else "degraded"
        ),

        "inference_provider": "CPUExecutionProvider",

        "models": models
    }


# =====================================
# DATASET INFORMATION
# =====================================

@app.get("/datasets")
def get_datasets():

    return {
        "datasets": [
            {
                "id": name,
                **config
            }
            for name, config in DATASETS.items()
        ]
    }


@app.get("/info")
def get_info(
    dataset: DatasetName = "cora"
):

    config = DATASETS[dataset]

    return {
        "dataset": dataset,

        **config,

        "model_available": (
            ONNX_DIR / config["model"]
        ).is_file(),

        "dataset_available": (
            DATA_DIR / f"{dataset}.npz"
        ).is_file(),

        "limits": {
            "max_nodes": MAX_NODES,
            "max_edges": MAX_EDGES,
            "max_returned_nodes": MAX_RETURNED_NODES
        }
    }


# =====================================
# CUSTOM GRAPH PREDICTION
# =====================================

@app.post("/predict")
def predict(
    request: GraphPredictRequest
):

    return predict_graph(
        dataset=request.dataset,
        node_features=request.node_features,
        edge_indices=request.edge_indices,
        node_indices=request.node_indices
    )


# =====================================
# BENCHMARK NODE CLASSIFICATION
# =====================================

@app.post("/predict/dataset_node")
def classify_dataset_node(
    request: DatasetNodeRequest
):

    return predict_dataset_node(
        dataset=request.dataset,
        node_id=request.node_id
    )


# =====================================
# GRAPH ANALYSIS
# =====================================

@app.post("/graph/analyze")
def graph_analysis(
    request: GraphAnalysisRequest
):

    return analyze_graph(
        num_nodes=request.num_nodes,
        edge_indices=request.edge_indices
    )


# =====================================
# CITATION NEIGHBORHOOD
# =====================================

@app.get("/graph/neighborhood")
def graph_neighborhood(

    dataset: DatasetName = "cora",

    node_id: int = Query(
        default=100,
        ge=0
    ),

    hops: int = Query(
        default=2,
        ge=1,
        le=2
    ),

    limit: int = Query(
        default=100,
        ge=1,
        le=100
    )

):

    return citation_neighborhood(
        dataset=dataset,
        node_id=node_id,
        hops=hops,
        limit=limit
    )


# =====================================
# RESEARCH PERFORMANCE REPORTS
# =====================================

@app.get("/metrics")
def get_metrics():

    reports = {}

    allowed_reports = [
        "baseline_results.csv",
        "gnn_results.csv",
        "final_results.csv",
        "onnx_verification.csv",
        "onnx_dynamic_shapes.csv",
        "onnx_benchmark.csv"
    ]

    for filename in allowed_reports:

        path = METRICS_DIR / filename

        if path.is_file():

            with path.open(
                encoding="utf-8",
                newline=""
            ) as file:

                reports[filename] = list(
                    csv.DictReader(file)
                )

    return reports

# GraphScholar release middleware
from api.security import ReleaseSecurity
from fastapi.responses import JSONResponse
app.add_middleware(ReleaseSecurity)

@app.get("/ready", include_in_schema=False)
def readiness():
    state = health()
    return JSONResponse(state, status_code=200 if state["status"] == "healthy" else 503)
