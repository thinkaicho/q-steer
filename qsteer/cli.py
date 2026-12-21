"""Public command-line entry point. Run python -m qsteer --help."""

import argparse
from pathlib import Path

import torch

from .data import DATASETS, HINTED_DATASETS, download_splits, read_split


def selected_datasets(names):
    if names == ["all"]:
        return list(DATASETS)
    if "all" in names or len(names) != len(set(names)) or any(name not in DATASETS for name in names):
        raise ValueError(f"Use 'all' alone or unique dataset IDs: {', '.join(DATASETS)}")
    return names


def selected_families(datasets, names):
    if names == ["all"]:
        names = ["G1", "G16", "H1", "H16"]
    if len(names) != len(set(names)) or any(name not in ("G1", "G16", "H1", "H16") for name in names):
        raise ValueError("Families must be G1, G16, H1, H16, or 'all' alone")
    return {
        dataset: [family for family in names if not family.startswith("H") or dataset in HINTED_DATASETS]
        for dataset in datasets
    }


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parser():
    root = argparse.ArgumentParser(description="Evaluate Q-Steer with CLIP or fixed ORION text encoders.")
    sub = root.add_subparsers(dest="command", required=True)
    for command in ("check-data", "download-splits", "prepare", "evaluate", "train-orion"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--datasets", nargs="+", default=["all"])
        if command in ("check-data", "download-splits", "prepare", "train-orion"):
            cmd.add_argument("--data-root", type=Path, required=True)
        if command in ("prepare", "evaluate"):
            cmd.add_argument("--families", nargs="+", default=["G16"])
            cmd.add_argument("--encoder", choices=["base", "orion"], default="base")
        if command in ("prepare", "evaluate", "train-orion"):
            cmd.add_argument("--cache-dir", type=Path, default=Path("cache"))
            cmd.add_argument("--device", default="cuda:0")
            cmd.add_argument("--overwrite", action="store_true")
        if command in ("prepare", "train-orion"):
            cmd.add_argument("--model-cache", type=Path, default=Path.home() / ".cache/clip")
        if command == "prepare":
            cmd.add_argument("--workers", type=int, default=8)
            cmd.add_argument("--text-only", action="store_true", help="Build text anchors without image encoding")
        if command == "train-orion":
            cmd.add_argument("--resume", action="store_true")
        if command == "evaluate":
            cmd.add_argument("--output", type=Path, default=Path("results"))
            cmd.add_argument("--protocol", choices=["batch", "online", "both"], default="both")
            cmd.add_argument("--scenarios", nargs="+", default=["all"],
                             help="'all' runs every scenario; 'all-class' selects only the whole-dataset batch")
            cmd.add_argument("--seed", type=int, default=1)
            cmd.add_argument("--task-limit", type=positive, help="Smoke test; outputs go into results/smoke/")
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--threads", type=positive, default=1)
    cmd = sub.add_parser("summarize")
    cmd.add_argument("--output", type=Path, default=Path("results"))
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "summarize":
        from .report import summarize
        summarize(args.output)
        return
    datasets = selected_datasets(args.datasets)
    if args.command == "download-splits":
        download_splits(args.data_root, datasets)
    elif args.command == "check-data":
        for dataset in datasets:
            split = read_split(args.data_root, dataset)
            print(f"{dataset}: {len(split.classnames)} classes, {len(split.paths)} test images; OK")
    elif args.command == "train-orion":
        from .orion import train
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for ORION training")
        torch.set_num_threads(1)
        train(args.data_root, datasets, args.cache_dir, device, args.model_cache, args.overwrite, args.resume)
    elif args.command == "prepare":
        from .prepare import prepare
        if args.workers < 0:
            raise ValueError("--workers must be nonnegative")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu only for a smoke test")
        prepare(args.data_root, datasets, selected_families(datasets, args.families),
                args.cache_dir, device, args.workers, args.model_cache, args.overwrite, args.encoder, args.text_only)
    else:
        from .engine import run
        families = selected_families(datasets, args.families)
        if not any(families.values()):
            raise ValueError("No requested dataset has a hinted prompt bank; use G1/G16")
        run(args, datasets, families)

