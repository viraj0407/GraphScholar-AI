
from pathlib import Path


# ------------------------------------
# PROJECT PATHS
# ------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"

STATIC_DIR = BASE_DIR / "static"


# ------------------------------------
# DATASET CONFIGURATION
# ------------------------------------

DATASETS = {

    "cora": {
        "name": "Cora",
        "num_nodes": 2708,
        "num_features": 1433,
        "num_classes": 7
    },

    "citeseer": {
        "name": "CiteSeer",
        "num_nodes": 3327,
        "num_features": 3703,
        "num_classes": 6
    },

    "pubmed": {
        "name": "PubMed",
        "num_nodes": 19717,
        "num_features": 500,
        "num_classes": 3
    }

}


# ------------------------------------
# HARDWARE CONFIGURATION
# ------------------------------------

DEVICE = "cpu"

NUM_THREADS = 2

NUM_WORKERS = 0

SEED = 42


# ------------------------------------
# MODEL CONFIGURATION
# ------------------------------------

EMBEDDING_DIM = 64

HIDDEN_DIM = 32

NUM_LAYERS = 2

DROPOUT = 0.5


# ------------------------------------
# TRAINING CONFIGURATION
# ------------------------------------

LEARNING_RATE = 0.01

WEIGHT_DECAY = 5e-4

EPOCHS = 100

PATIENCE = 15


# ------------------------------------
# API CONFIGURATION
# ------------------------------------

MAX_CUSTOM_NODES = 500

MAX_CUSTOM_EDGES = 10000

MAX_RETURNED_NODES = 100

MODEL_CACHE_SIZE = 1


# ------------------------------------
# INITIALIZE DIRECTORIES
# ------------------------------------

def create_directories():

    directories = [

        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        CHECKPOINT_DIR

    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )
