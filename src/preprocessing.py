
import torch


def normalize_features(x, eps=1e-12):
    """
    Apply row-wise L1 normalization.

    Each nonzero feature row is scaled so that
    its absolute values sum to one.
    """

    x = x.float()

    row_sum = x.abs().sum(
        dim=1,
        keepdim=True
    )

    return x / row_sum.clamp_min(eps)


def validate_features(x):

    if x.ndim != 2:
        raise ValueError(
            "Features must be a 2D tensor."
        )

    if not torch.isfinite(x).all():
        raise ValueError(
            "Features contain NaN or infinity."
        )

    return True


def preprocess_features(features):

    processed = {}

    for name, x in features.items():

        validate_features(x)

        processed[name] = normalize_features(x)

        validate_features(processed[name])

    return processed


def feature_statistics(x):

    total = x.numel()

    nonzero = torch.count_nonzero(x).item()

    return {
        "shape": list(x.shape),
        "mean": x.mean().item(),
        "std": x.std().item(),
        "minimum": x.min().item(),
        "maximum": x.max().item(),
        "sparsity": 1 - nonzero / total,
        "zero_rows": int(
            (x.abs().sum(dim=1) == 0).sum().item()
        ),
        "memory_mib": (
            x.numel() * x.element_size()
            / 1024**2
        )
    }
