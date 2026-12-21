"""Summarize evaluation scores by dataset, scenario, and protocol."""

import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics

from .data import DATASETS, HINTED_DATASETS
from .protocols import BATCH, ONLINE


def result_rows(root):
    rows = []
    for path in sorted(Path(root).glob("*/*.json")):
        result = json.loads(path.read_text())
        if result.get("status") != "success":
            continue
        sig = result["signature"]
        if sig["kind"] != "main" or sig["smoke"]:
            continue
        for method, metric in result["metrics"].items():
            rows.append({
                "kind": sig["kind"], "dataset": sig["dataset"], "family": sig["family"],
                "encoder": sig.get("encoder", "base"),
                "protocol": sig["protocol"], "scenario": sig["scenario"], "method": method,
                "accuracy": metric["accuracy"], "tasks": result["processed_tasks"],
                "seed": sig["seed"], "encoding_device": sig["source"]["encoding_device"],
            })
    return rows


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    rows = result_rows(root)
    if not rows:
        raise ValueError("No complete evaluation results found. Smoke-test outputs are excluded.")
    if len({row["seed"] for row in rows}) != 1:
        raise ValueError("Mixed random seeds; keep each independent run in a different --output directory")
    if len({row["encoding_device"] for row in rows}) != 1:
        raise ValueError("Mixed CPU/CUDA encoding precision; summarize these runs separately")
    save_csv(Path(root) / "per_dataset.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["kind"], row["encoder"], row["family"], row["protocol"], row["scenario"], row["method"])].append(row)
    scenario_rows = []
    for (kind, encoder, family, protocol, scenario, method), values in sorted(groups.items()):
        expected = HINTED_DATASETS if family.startswith("H") else set(DATASETS)
        actual = {value["dataset"] for value in values}
        scenario_rows.append({
            "kind": kind, "encoder": encoder, "family": family, "protocol": protocol, "scenario": scenario,
            "method": method, "accuracy": statistics.mean(value["accuracy"] for value in values),
            "datasets": len(actual), "expected_datasets": len(expected),
            "complete": actual == expected,
        })
    save_csv(Path(root) / "scenario_means.csv", scenario_rows)
    protocol_groups = defaultdict(list)
    for row in scenario_rows:
        protocol_groups[(row["kind"], row["encoder"], row["family"], row["protocol"], row["method"])].append(row)
    protocol_rows = []
    for (kind, encoder, family, protocol, method), values in sorted(protocol_groups.items()):
        expected = set(BATCH if protocol == "batch" else ONLINE)
        complete = all(row["complete"] for row in values) and {row["scenario"] for row in values} == expected
        protocol_rows.append({
            "kind": kind, "encoder": encoder, "family": family, "protocol": protocol, "method": method,
            "accuracy": statistics.mean(row["accuracy"] for row in values),
            "scenarios": len(values), "expected_scenarios": len(expected), "complete": complete,
        })
    save_csv(Path(root) / "protocol_means.csv", protocol_rows)
    print(f"Saved per_dataset.csv, scenario_means.csv, protocol_means.csv under {root}")
    print("Only rows with complete=True represent the full paper evaluation surface.")
