
import sys
import platform

import torch
import torch_geometric
import numpy as np
import onnxruntime as ort
import psutil


def check_environment():

    print("=" * 50)
    print("GraphScholar AI - Environment Check")
    print("=" * 50)

    print("\nSoftware Information")

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("PyTorch Geometric:", torch_geometric.__version__)
    print("NumPy:", np.__version__)
    print("ONNX Runtime:", ort.__version__)

    print("\nHardware Information")

    print("Operating System:", platform.system())
    print("Processor:", platform.processor())

    print(
        "Physical CPU Cores:",
        psutil.cpu_count(logical=False)
    )

    print(
        "Logical CPU Cores:",
        psutil.cpu_count(logical=True)
    )

    memory = psutil.virtual_memory()

    print(
        f"Total RAM: {memory.total / 1024**3:.2f} GB"
    )

    print(
        f"Available RAM: {memory.available / 1024**3:.2f} GB"
    )

    print("CUDA Available:", torch.cuda.is_available())

    torch.set_num_threads(2)

    print("Training Device: CPU")
    print("PyTorch Threads:", torch.get_num_threads())

    print("\nONNX Providers:")

    print(ort.get_available_providers())

    print("\nTesting Tensor Operations")

    x = torch.rand(100, 64)
    w = torch.rand(64, 32)

    output = x @ w

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    print("\nEnvironment check completed successfully.")


if __name__ == "__main__":

    check_environment()
