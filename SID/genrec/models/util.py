import random

import numpy as np
import torch


def compute_gini(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Gini coefficient for a 1D tensor.

    Args:
        x: Tensor of shape [K]
           e.g. token usage counts or probabilities
        eps: numerical stability

    Returns:
        gini: scalar tensor in [0, 1]
            0 -> perfectly uniform
            1 -> maximally imbalanced
    """
    if x.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got {x.dim()}D")

    # flatten
    x = x.float()

    # avoid negative values
    x = torch.clamp(x, min=0.)

    # handle all-zero case
    if x.sum() < eps:
        return torch.tensor(
            0.0,
            device=x.device,
            dtype=x.dtype
        )

    # sort ascending
    x_sorted, _ = torch.sort(x)

    n = x_sorted.numel()

    # index: 1 ... n
    index = torch.arange(
        1,
        n + 1,
        device=x.device,
        dtype=x.dtype
    )

    # Gini coefficient
    gini = (
        (2 * index - n - 1) * x_sorted
    ).sum() / (n * x_sorted.sum() + eps)

    return gini

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
