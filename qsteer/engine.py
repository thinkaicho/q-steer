"""Run Q-Steer on shared evidence and average batches, then tasks."""

from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
from tqdm import tqdm

from .algorithm import QSteerAdapter, QSteerConfig
from .protocols import BATCH, ONLINE, make_plan
from .randomness import seed_everything


def main_settings():
    return {
        "zero_shot": QSteerConfig(variant="zero_shot"),
        "full_tangent": QSteerConfig(geometry="tangent"),
        "full_euclidean": QSteerConfig(geometry="euclidean"),
    }


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing-", text=True)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_evidence(cache, dataset, family, encoder="base"):
    features_path = Path(cache) / "features" / f"{dataset}.pt"
    tag = f"{dataset}__{family}" if encoder == "base" else f"{dataset}__orion__{family}"
    anchors_path = Path(cache) / "anchors" / f"{tag}.pt"
    if not features_path.is_file() or not anchors_path.is_file():
        raise FileNotFoundError(f"Missing cache for {dataset}/{family}. Run prepare first.")
    features = torch.load(features_path, map_location="cpu", weights_only=True)
    anchors = torch.load(anchors_path, map_location="cpu", weights_only=True)
    if features["backbone"] != "ViT-B/16" or anchors["backbone"] != "ViT-B/16":
        raise ValueError("Paper evaluation requires ViT-B/16 caches")
    if features["encoding_device"] != anchors["encoding_device"]:
        raise ValueError("Image and text caches were encoded with different CPU/CUDA precision")
    if anchors.get("encoder", "base") != encoder:
        raise ValueError("Text anchor encoder branch mismatch")
    if encoder == "orion":
        checkpoint = Path(cache) / "checkpoints" / f"{dataset}__orion_generic3.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_mtime_ns != anchors["checkpoint_mtime_ns"]:
            raise ValueError("ORION checkpoint changed; rerun prepare --encoder orion --overwrite")
    if features["classnames"] != anchors["classnames"]:
        raise ValueError(f"{dataset}/{family}: cached class orders disagree; re-run prepare --overwrite")
    z, y = features["features"], features["labels"]
    a, bank = anchors["anchors"], anchors["template_bank"]
    if z.ndim != 2 or y.shape != (z.shape[0],) or a.shape != (len(features["classnames"]), z.shape[1]):
        raise ValueError("Inconsistent feature/label/anchor shapes")
    if bank.ndim != 3 or bank.shape[1:] != a.shape:
        raise ValueError("Inconsistent template-bank shape")
    if not all(torch.isfinite(tensor).all() for tensor in (z, a, bank)):
        raise ValueError("Cache contains NaN or Infinity")
    source = {
        "features_mtime_ns": features_path.stat().st_mtime_ns,
        "anchors_mtime_ns": anchors_path.stat().st_mtime_ns,
        "image_count": len(y), "class_count": len(a),
        "encoding_device": features["encoding_device"],
    }
    return z, y, a, bank, source


@torch.no_grad()
def evaluate(features, labels, anchors, bank, plan, settings, device, progress=True):
    anchors, bank = anchors.to(device), bank.to(device)
    adapters = {
        key: QSteerAdapter(num_classes=len(anchors), feature_dim=anchors.shape[1], config=config)
        for key, config in settings.items()
    }
    tasks = {key: [] for key in settings}
    processed_samples = processed_batches = 0
    for batches in tqdm(plan.tasks, desc=f"{plan.protocol}/{plan.scenario}",
                        disable=not progress or not sys.stderr.isatty()):
        for adapter in adapters.values():
            adapter.reset()
        batch_scores = {key: [] for key in settings}
        for indices in batches:
            ix = torch.from_numpy(indices).long()
            if not len(ix):
                raise ValueError("Cannot evaluate an empty batch")
            images = features[ix].to(device)
            target = labels[ix]
            for key, adapter in adapters.items():
                logits = adapter.adapt_batch(images, anchors, bank).adapted_logits
                score = float((logits.argmax(dim=1) == target).float().mean() * 100.0)
                batch_scores[key].append(score)
            processed_samples += len(ix)
            processed_batches += 1
        if not batches:
            raise ValueError("Stream has no batches; the test split is smaller than the batch size")
        for key, scores in batch_scores.items():
            tasks[key].append(float(np.mean(scores)))
    return {
        "metrics": {
            key: {"accuracy": float(np.mean(values)), "task_std": float(np.std(values))}
            for key, values in tasks.items()
        },
        "task_accuracies": tasks, "processed_tasks": len(plan.tasks),
        "processed_batches": processed_batches, "processed_samples": processed_samples,
    }


def run(args, datasets, families):
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a smoke test, or fix the GPU environment.")
    torch.set_num_threads(args.threads)
    encoder = getattr(args, "encoder", "base")
    settings = main_settings()
    kind = "main"
    protocols = ("batch", "online") if args.protocol == "both" else (args.protocol,)
    output = Path(args.output) / ("smoke" if args.task_limit else "") / kind
    for dataset in datasets:
        plans = {}
        for family in families[dataset]:
            features, labels, anchors, bank, source = load_evidence(args.cache_dir, dataset, family, encoder)
            for protocol in protocols:
                available = dict(BATCH if protocol == "batch" else ONLINE)
                scenarios = list(available) if args.scenarios == ["all"] else args.scenarios
                # 'all' is a batch scenario as well: request it with --scenarios all-class.
                if scenarios == ["all-class"]:
                    scenarios = ["all"]
                for scenario in scenarios:
                    if scenario not in available:
                        raise ValueError(f"Unknown {protocol} scenario {scenario}; choices: {list(available)}")
                    tasks = available[scenario]["n_tasks"]
                    if args.task_limit:
                        tasks = min(tasks, args.task_limit)
                    signature = {
                        "dataset": dataset, "family": family, "protocol": protocol, "scenario": scenario,
                        "kind": kind, "seed": args.seed, "task_count": tasks,
                        "encoder": encoder,
                        "smoke": args.task_limit is not None,
                        "evaluation_device": str(device), "torch_version": str(torch.__version__),
                        "settings": {key: asdict(value) for key, value in settings.items()},
                        "source": source,
                    }
                    name = f"{dataset}__{family}" if encoder == "base" else f"{dataset}__orion__{family}"
                    path = output / f"{name}__{protocol}__{scenario}.json"
                    if path.exists() and not args.overwrite:
                        previous = json.loads(path.read_text())
                        if args.resume and previous["signature"] == signature and previous["status"] == "success":
                            print(f"Reusing {path}")
                            continue
                        raise FileExistsError(f"{path}: use --resume for matching results, --overwrite, or a new --output")
                    key = (protocol, scenario, tasks)
                    if key not in plans:
                        plans[key] = make_plan(labels, dataset, protocol, scenario, args.seed, tasks)
                    print(f"{dataset}/{family}/{protocol}/{scenario}: {tasks} tasks or streams", flush=True)
                    start = time.monotonic()
                    result = evaluate(features, labels, anchors, bank, plans[key], settings, device)
                    result.update({
                        "status": "success", "signature": signature,
                        "runtime_seconds": time.monotonic() - start,
                        "environment": {"torch": str(torch.__version__), "numpy": np.__version__,
                                        "device": str(device), "cuda_runtime": torch.version.cuda},
                    })
                    write_json(path, result)
                    print("  " + ", ".join(f"{key}: {value['accuracy']:.4f}" for key, value in result["metrics"].items()), flush=True)

