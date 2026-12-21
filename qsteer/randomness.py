"""Deterministic seed derivation independent of process order and GPU mapping."""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any

import numpy as np
import torch


def derive_seed(master_seed: int, *parts: Any) -> int:
    """Derive a stable 63-bit seed from the named experimental coordinates.

    Python's randomized ``hash()`` is intentionally not used. The same
    dataset/scenario/task receives the same seed after resume and under a
    different GPU assignment.
    """
    digest = hashlib.sha256()
    digest.update(str(int(master_seed)).encode("ascii"))
    for part in parts:
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "little") & ((1 << 63) - 1)


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch and enable deterministic CUDA behavior."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


def numpy_generator(seed: int) -> np.random.Generator:
    """Create a seeded NumPy generator for sampling."""
    return np.random.default_rng(seed)

