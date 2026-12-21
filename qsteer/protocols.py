"""Paper batch tasks and online streams with deterministic sample ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .randomness import derive_seed, numpy_generator


BATCH = {
    "b64_vlow": dict(batch_size=64, n_tasks=1000, class_min=1, class_max=4),
    "b64_low": dict(batch_size=64, n_tasks=1000, class_min=2, class_max=10),
    "b64_medium": dict(batch_size=64, n_tasks=1000, class_min=5, class_max=25),
    "b1000_medium": dict(batch_size=1000, n_tasks=1000, class_min=5, class_max=25),
    "b1000_high": dict(batch_size=1000, n_tasks=1000, class_min=25, class_max=50),
    "b1000_vhigh": dict(batch_size=1000, n_tasks=1000, class_min=50, class_max=100),
    "all": dict(batch_size=-1, n_tasks=1),
}
ONLINE = {
    "low": dict(batch_size=128, n_tasks=100, gamma=0.1, drop_last=True),
    "medium": dict(batch_size=128, n_tasks=100, gamma=0.01, drop_last=True),
    "high": dict(batch_size=128, n_tasks=100, gamma=0.001, drop_last=True),
    "separate": dict(batch_size=128, n_tasks=100, gamma=-1.0, drop_last=True),
}


def make_plan(labels, dataset, protocol, scenario, seed=1, n_tasks=None):
    spec = dict((BATCH if protocol == "batch" else ONLINE)[scenario])
    if n_tasks is not None:
        spec["n_tasks"] = min(n_tasks, spec["n_tasks"])
    builder = build_batch_plan if protocol == "batch" else build_online_plan
    return builder(labels, dataset=dataset, scenario=scenario, master_seed=seed, **spec)


@dataclass(frozen=True)
class TaskPlan:
    """Nested task/batch indices and their immutable protocol metadata."""

    protocol: str
    scenario: str
    tasks: list[list[np.ndarray]]
    metadata: dict[str, Any]


def _label_index(labels: torch.Tensor) -> tuple[list[int], dict[int, np.ndarray]]:
    """Map each sorted class ID to its ordered sample-index array."""
    labels_np = labels.detach().cpu().numpy().astype(np.int64, copy=False)
    classes = sorted(int(value) for value in np.unique(labels_np).tolist())
    return classes, {class_id: np.flatnonzero(labels_np == class_id) for class_id in classes}


def build_batch_plan(
    labels: torch.Tensor,
    *,
    scenario: str,
    batch_size: int,
    n_tasks: int,
    master_seed: int,
    dataset: str,
    class_min: int | None = None,
    class_max: int | None = None,
) -> TaskPlan:
    """Build the paper batch protocol with an explicit RNG.

    For ``batch_size=-1``, use the entire test split without sampling.
    """
    classes, by_class = _label_index(labels)
    if batch_size == -1:
        all_indices = np.arange(labels.numel(), dtype=np.int64)
        return TaskPlan(
            protocol="batch",
            scenario=scenario,
            tasks=[[all_indices]],
            metadata={
                "sampling": "none",
                "n_tasks": 1,
                "batch_size": -1,
            },
        )

    seed = derive_seed(master_seed, "batch_plan", dataset, scenario)
    rng = numpy_generator(seed)
    tasks: list[list[np.ndarray]] = []
    effective_counts: list[int] = []
    for _ in range(n_tasks):
        if class_min is None or class_max is None:
            requested = len(classes)
        else:
            requested = int(rng.integers(class_min, class_max + 1))
        if 0 < requested < len(classes):
            selected = [int(value) for value in rng.choice(classes, requested, replace=False).tolist()]
        else:
            selected = list(classes)
        pool = np.concatenate([by_class[class_id] for class_id in selected])
        if pool.size > batch_size:
            indices = rng.choice(pool, batch_size, replace=False).astype(np.int64)
        else:
            indices = pool.astype(np.int64, copy=True)
        rng.shuffle(indices)
        tasks.append([indices])
        effective_counts.append(len(selected))

    return TaskPlan(
        protocol="batch",
        scenario=scenario,
        tasks=tasks,
        metadata={
            "sampling": "sampled_batch",
            "seed": seed,
            "n_tasks": n_tasks,
            "batch_size": batch_size,
            "class_min": class_min,
            "class_max": class_max,
            "effective_class_counts": effective_counts,
        },
    )


def _one_online_task(
    labels: torch.Tensor,
    *,
    batch_size: int,
    gamma: float,
    seed: int,
    drop_last: bool,
) -> list[np.ndarray]:
    """Construct one deterministic label-correlated stream as fixed batches."""
    classes, by_class = _label_index(labels)
    rng = numpy_generator(seed)
    num_batches = max(labels.numel() // batch_size, 1)
    if not drop_last and labels.numel() % batch_size:
        num_batches += 1
    slots = min(num_batches, len(classes))

    if gamma == -1:
        flat: list[int] = []
        for class_id in rng.permutation(classes).tolist():
            values = by_class[int(class_id)].copy()
            rng.shuffle(values)
            flat.extend(int(value) for value in values.tolist())
    else:
        proportions = rng.dirichlet([gamma] * slots, len(classes))
        slot_indices: list[list[int]] = [[] for _ in range(slots)]
        for row, class_id in enumerate(classes):
            values = by_class[class_id]
            split_at = (np.cumsum(proportions[row])[:-1] * values.size).astype(np.int64)
            for slot_id, subset in enumerate(np.split(values, split_at)):
                slot_indices[slot_id].extend(int(value) for value in subset.tolist())
        flat = []
        for values in slot_indices:
            if values:
                order = rng.permutation(len(values))
                flat.extend(values[int(position)] for position in order.tolist())

    batches: list[np.ndarray] = []
    for start in range(0, len(flat), batch_size):
        values = flat[start : start + batch_size]
        if len(values) < batch_size and drop_last:
            break
        batches.append(np.asarray(values, dtype=np.int64))
    return batches


def build_online_plan(
    labels: torch.Tensor,
    *,
    scenario: str,
    batch_size: int,
    n_tasks: int,
    gamma: float,
    drop_last: bool,
    master_seed: int,
    dataset: str,
) -> TaskPlan:
    """Build all deterministic online streams once for cross-method reuse."""
    tasks: list[list[np.ndarray]] = []
    task_seeds: list[int] = []
    for task_id in range(n_tasks):
        seed = derive_seed(master_seed, "online_stream", dataset, scenario, task_id)
        task_seeds.append(seed)
        tasks.append(
            _one_online_task(
                labels,
                batch_size=batch_size,
                gamma=gamma,
                seed=seed,
                drop_last=drop_last,
            )
        )
    return TaskPlan(
        protocol="online",
        scenario=scenario,
        tasks=tasks,
        metadata={
            "sampling": "online_stream",
            "task_seeds": task_seeds,
            "n_tasks": n_tasks,
            "batch_size": batch_size,
            "gamma": gamma,
            "drop_last": drop_last,
        },
    )

