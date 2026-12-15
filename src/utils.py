
import random

import numpy as np
import torch
import psutil

from src.config import SEED, NUM_THREADS


def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


def configure_runtime():

    torch.set_num_threads(NUM_THREADS)

    set_seed()


def get_memory_usage():

    process = psutil.Process()

    memory_mb = (
        process.memory_info().rss / 1024**2
    )

    return round(memory_mb, 2)


def print_memory_usage():

    print(
        f"Process Memory Usage: "
        f"{get_memory_usage()} MB"
    )
