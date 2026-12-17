# GraphScholar AI

**Multi-domain graph neural networks for research-paper classification and citation-network exploration.**

GraphScholar AI is an independent applied machine learning project that compares feature-only classifiers, dataset-specific graph neural networks (GNNs), and shared-backbone multi-domain models on three citation-network benchmarks. It serves the strongest recorded validation model for each dataset through a CPU-based ONNX Runtime service and an interactive web dashboard.

[Live demo](https://graphscholar-ai.onrender.com) · [API documentation](https://graphscholar-ai.onrender.com/docs) · [GitHub repository](https://github.com/viraj0407/GraphScholar-AI)

**Author:** Viraj Chavan — Applied Machine Learning Engineer (Independent Project)

## Highlights

| Metric | Recorded result |
| --- | ---: |
| Benchmark datasets | 3 |
| Research-paper nodes | 25,752 |
| Citation edge entries | 108,308 |
| Dataset-specific class slots | 16 |
| Model configurations evaluated | 9 |
| Highest validation macro F1 | 81.05% (PubMed GCN) |
| PyTorch–ONNX prediction agreement | 100% across 3 full graphs and 15 dynamic-shape cases |
| Extended local HTTP load tests | 1,309 requests, 0 failures |
| Request-weighted mean latency | 20.24 ms across those two local runs |

The figures above are recorded experimental results, not test-set accuracy or production service-level guarantees. The hosted URL is the published project address; its current availability is not guaranteed.

## Problem statement

Research papers form citation networks, where neighboring papers can provide additional information beyond the features of an individual paper. GraphScholar AI evaluates whether message passing across citation edges improves node classification and whether multi-domain parameter sharing helps when datasets have different feature dimensions and label spaces.

The application supports benchmark node IDs and custom numerical graphs. It does not classify arbitrary raw paper text, search the live scholarly web, or assign a universal semantic class vocabulary.

## System architecture

The system separates **offline research and training** from **online CPU inference and visualization**. Only exported models, inference datasets, and approved reports are required by the serving tier.

```mermaid
flowchart TD
    subgraph OFF["Offline research and training"]
        A["Cora · CiteSeer · PubMed"] --> B["EDA · validation · feature normalization"]
        B --> C["Disjoint union and dataset-specific encoders"]
        C --> D["9 model configurations: baselines, GNNs, unified GNNs"]
        D --> E["Validation macro F1 and model selection"]
        E --> F["PyTorch checkpoint → ONNX export"]
        F --> G["Numerical parity and dynamic-shape tests"]
    end

    G --> H[("Approved artifacts: ONNX, NPZ, metrics")]

    subgraph ON["Online serving and graph exploration"]
        I["Browser dashboard — HTML, CSS, JS"] --> J["FastAPI + Pydantic validation"]
        J -->|"Benchmark node request"| K{"Cached probabilities?"}
        K -->|"Cache miss"| L["ONNX Runtime · CPU"]
        K -->|"Cache hit"| M["Read cached probability row"]
        L -->|"Benchmark softmax"| M
        J -->|"Custom numerical graph"| L
        J -->|"Citation neighborhood"| N["Adjacency cache + bounded BFS"]
        J -->|"Dataset info / health / metrics"| O["Metadata and report loading"]
        M --> P["JSON response"]
        L -->|"Custom graph prediction"| P
        N --> P
        O --> P
        P --> I
    end

    H -.-> L
    H -.-> N
    H -.-> O
```

### Architecture decisions

- **Disjoint union:** original citation links stay inside their respective datasets. Node IDs and class slots receive offsets; no cross-dataset edges or artificial semantic labels are introduced.
- **Common latent space:** row-normalized feature vectors enter dataset-specific linear projections to a 64-dimensional representation for shared-backbone experiments.
- **Independent deployment models:** GAT for Cora, GCN for CiteSeer and GCN for PubMed achieved the highest recorded validation macro F1 on their respective datasets.
- **Cache-aware inference:** the first benchmark classification computes full-graph probabilities; warmed requests return a cached probability row. Custom graph inference runs on demand. The graph explorer uses cached adjacency, not model inference.
- **Same-origin frontend:** FastAPI serves the HTML dashboard, JavaScript, CSS, and JSON endpoints.

## Datasets

| Dataset | Nodes | Feature dimension | Classes | Edge entries |
| --- | ---: | ---: | ---: | ---: |
| Cora | 2,708 | 1,433 | 7 | 10,556 |
| CiteSeer | 3,327 | 3,703 | 6 | 9,104 |
| PubMed | 19,717 | 500 | 3 | 88,648 |
| **Total** | **25,752** | Dataset-specific | **16** | **108,308** |

Data comes from the PyTorch Geometric Planetoid datasets using their public train, validation and test masks. Edge entries count the stored directed representations of undirected links; they are not unique citations. The combined graph retains the original feature matrices and class namespaces.

Exploratory analysis covers degree distributions, connected components, isolated nodes, feature sparsity, edge homophily and class imbalance.

## Model experimentation

- **Classical / feature-only:** Logistic Regression, Random Forest, Multilayer Perceptron (MLP).
- **Independent graph models:** Graph Convolutional Network (GCN), Graph Attention Network (GAT), Graph Sample and Aggregate (GraphSAGE).
- **Multi-domain graph models:** Unified GCN, Unified GAT, Unified GraphSAGE.

The unified variants use dataset-specific encoders, a shared graph backbone, and separate classification heads. The neural pipeline uses cross-entropy loss, Adam, seed 42, early stopping on validation macro F1 and a maximum of 100 epochs.

### Validation results

All numbers below are macro F1 scores (%), rounded to two decimals. Bold indicates the best configuration for each dataset.

| Model | Cora | CiteSeer | PubMed |
| --- | ---: | ---: | ---: |
| Logistic Regression | 55.86 | 55.58 | 74.73 |
| Random Forest | 55.24 | 51.93 | 76.14 |
| MLP | 57.26 | 49.89 | 72.07 |
| GCN | 78.77 | **67.95** | **81.05** |
| GAT | **79.26** | 65.83 | 79.86 |
| GraphSAGE | 78.20 | 66.89 | 80.77 |
| Unified GCN | 75.43 | 67.39 | 78.11 |
| Unified GAT | 77.20 | 65.66 | 79.02 |
| Unified GraphSAGE | 76.58 | 57.95 | 76.75 |

**Research finding:** the selected independent GNNs outperform the best feature-only baselines by approximately 22.01, 12.38 and 4.91 percentage points on Cora, CiteSeer and PubMed respectively. Shared-backbone variants recorded lower macro F1 than their independent counterparts in all nine matched comparisons. This is evidence of negative transfer in this run, not a general conclusion about multi-domain GNNs. The evaluation is single-seed validation; a multi-seed held-out test study remains future work.

## Dashboard and API features

- Benchmark paper classification with class ID, actual benchmark label, softmax distribution and lookup time.
- Custom numerical graph classification with shape, feature-dimension and edge-index validation.
- Interactive one- or two-hop citation neighborhoods with Cytoscape.js, node inspection, zoom and pan.
- Dataset information, model comparisons and inference benchmarking charts with Chart.js.
- JSON/CSV prediction export and graph statistics.
- Health/readiness checks, allowlisted metrics and documented REST endpoints.

Softmax scores are model scores, not calibrated confidence estimates. The deployment exposes class IDs rather than verified semantic topic names.

### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Interactive dashboard |
| GET | `/api` | Service metadata |
| GET | `/docs` | Swagger/OpenAPI documentation |
| GET | `/health`, `/ready` | Artifact checks and service readiness |
| GET | `/datasets` | Dataset metadata |
| GET | `/info?dataset=cora` | Model settings and request limits |
| POST | `/predict/dataset_node` | Classify an existing benchmark node |
| POST | `/predict` | Classify a custom numerical graph |
| GET | `/graph/neighborhood` | Explore bounded citation neighborhoods |
| POST | `/graph/analyze` | Analyze an undirected graph |
| GET | `/metrics` | Retrieve available evaluation reports |

```bash
curl -X POST http://127.0.0.1:8000/predict/dataset_node \
  -H "Content-Type: application/json" \
  -d '{"dataset":"cora","node_id":100}'

curl "http://127.0.0.1:8000/graph/neighborhood?dataset=cora&node_id=100&hops=2&limit=50"
```

In Windows PowerShell, use `curl.exe` rather than the PowerShell alias, or try the endpoints in `/docs`. The custom graph endpoint accepts up to 500 nodes and 10,000 edge entries, with up to 100 returned predictions; feature dimension must match the selected dataset.

## ONNX conversion and service performance

The selected PyTorch models were exported to ONNX and compared numerically on three complete graphs and 15 variable-sized graphs (1, 10, 50, 100 and 500 nodes per dataset). All recorded cases passed numerical parity and achieved 100% argmax prediction agreement.

| Dataset | Model | Maximum absolute logit error (full graph) | Warm cached mean lookup (ms) |
| --- | --- | ---: | ---: |
| Cora | GAT | 4.768e-7 | 0.0254 |
| CiteSeer | GCN | 3.576e-7 | 0.0341 |
| PubMed | GCN | 9.537e-7 | 0.0193 |

Warm lookup times are in-process measurements, not end-to-end HTTP or fresh graph inference. In the recorded full-graph CPU benchmark, raw ONNX inference was slower than PyTorch. ONNX is used for deployment portability and inference-only dependencies; the probability cache is what enables fast benchmark-node lookups.

### Local HTTP load testing

| Run | Requests | Failures | Mean latency | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 simulated users | 740 | 0 | 19.92 ms | 8 ms | 85 ms |
| 10 simulated users | 569 | 0 | 20.66 ms | 9 ms | 69 ms |

These are recorded local pre-release runs using Locust. Earlier runs exposed citation-exploration failures, which motivated debugging and regression checks. Repeat load tests after hardening and deployment; these figures do not establish public-cloud capacity.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Data and analysis | Python, NumPy, Pandas, NetworkX, Matplotlib, Seaborn |
| ML and graph learning | Scikit-learn, PyTorch, PyTorch Geometric |
| Training environment | Google Colab, GitHub |
| Model portability | ONNX, ONNX Runtime |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Chart.js, Cytoscape.js |
| Testing and delivery | Pytest, HTTPX, Locust, Docker, GitHub Actions, Render configuration |

## Repository structure

```text
GraphScholar-AI/
├── src/
│   ├── data_pipeline.py
│   ├── feature_engineering.py
│   ├── model_pipeline.py
│   └── models/
├── notebooks/
│   ├── 01_data_and_baselines.ipynb
│   └── 02_gnn_training_and_evaluation.ipynb
├── api/
│   ├── main.py
│   ├── inference.py
│   └── security.py
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── artifacts/
│   ├── onnx/
│   ├── inference_data/
│   ├── metrics/
│   └── figures/
├── tests/
│   ├── test_system.py
│   ├── test_release_security.py
│   └── performance_test.py
├── scripts/
│   ├── verify_onnx.py
│   └── smoke_live.py
├── .github/workflows/ci.yml
├── Dockerfile
├── render.yaml
├── requirements.txt
├── requirements-api.txt
├── release.ps1
└── README_RELEASE.md
```

The tree highlights the consolidated workflow; the repository may retain earlier notebook and diagnostic files.

## Getting started

### Run the dashboard locally (Windows PowerShell)

Use Python 3.12, clone the repository and install the inference dependencies.

```powershell
git clone https://github.com/viraj0407/GraphScholar-AI.git
cd GraphScholar-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-api.txt
```

Before starting, make sure the deployment artifacts are present:

- `artifacts/onnx/cora_gat.onnx`, `citeseer_gcn.onnx`, `pubmed_gcn.onnx` and any required `.onnx.data` sidecars.
- `artifacts/inference_data/cora.npz`, `citeseer.npz` and `pubmed.npz`.
- Approved report CSVs in `artifacts/metrics/` for comparison charts.

If these are missing, reproduce the training/export workflow or retrieve the matching authorized artifacts.

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

For Linux/macOS, create a venv with `python3 -m venv .venv` and activate it using `source .venv/bin/activate`.

### Reproduce training in Google Colab

1. Open [01_data_and_baselines](https://colab.research.google.com/github/viraj0407/GraphScholar-AI/blob/main/notebooks/01_data_and_baselines.ipynb).
2. Run the data, EDA, graph-construction and baseline cells.
3. Open [02_gnn_training_and_evaluation](https://colab.research.google.com/github/viraj0407/GraphScholar-AI/blob/main/notebooks/02_gnn_training_and_evaluation.ipynb).
4. Train independent and unified GNNs, compare validation metrics, export selected models, and verify numerical parity.
5. Preserve matching-checkpoint and ONNX/NPZ outputs using an approved artifact-storage workflow.

Do not commit the local virtual environment, secrets or large training artifacts indiscriminately. Keep original data and model licensing in mind.

### Testing and Docker

Install test dependencies separately, and run HTTP smoke scripts against the started API.

```powershell
python -m pip install pytest pytest-cov requests psutil locust
python -m pytest tests/test_system.py tests/test_release_security.py
python check_frontend.py
python debug_inference.py
python debug_graph.py
python -m tests.performance_test
python scripts/smoke_live.py http://127.0.0.1:8000
```

The release workflow includes PyTorch–ONNX parity verification; `python -m scripts.verify_onnx` requires CPU PyTorch/PyG and the original matching training checkpoints. The GitHub Actions configuration includes regression, numerical parity, an 85% API coverage gate, Docker build and container smoke tests. The following Docker commands require the inference artifacts and metrics directory to exist.

```bash
docker build -t graphscholar-ai .
docker run --rm -p 8000:8000 graphscholar-ai
```

See [README_RELEASE.md](README_RELEASE.md) for the integrated release checklist. Render configuration uses Docker, the `PORT` environment variable and `/ready` as the health-check route.

## Security and release status

The integrated release includes input validation, request-size and rate limits, custom inference concurrency limits, safe NPZ loading, error handling and response headers. These are baseline controls for a public research demo, not a full security audit, authentication layer or production security guarantee.

The recorded graph debug suite passed 39/39 cases. The previous project report also records 54 regression tests and 89% coverage, but a fresh complete post-hardening run was not evidenced. Docker, CI and Render configuration are present; successful latest-build execution and live-service smoke verification should be confirmed against the current commit before claiming a fully verified release.

## Future work

- Multi-seed evaluation and held-out test metrics.
- Domain-adaptive shared backbones and feature encoder ablations.
- Model calibration, graph explanations and semantic label verification.
- Post-hardening load testing, live smoke checks and reproducible CI artifact management.

## Author and contribution

**Viraj Chavan** — MSc Mathematics & Data Science, MIT World Peace University, Pune.

I designed and implemented the data and graph pipelines, benchmarked nine model configurations, analyzed multi-domain transfer, exported and verified ONNX inference, developed the API and interactive dashboard, and prepared regression, performance, security and deployment workflows.

[GitHub](https://github.com/viraj0407) · [LinkedIn](https://www.linkedin.com/in/viraj-chavan-ba8401327/)

## Acknowledgments

The project uses the Cora, CiteSeer and PubMed citation benchmarks through PyTorch Geometric's Planetoid dataset loader and builds on the open-source PyTorch, PyTorch Geometric, Scikit-learn, ONNX Runtime, FastAPI, Chart.js and Cytoscape.js ecosystems.
