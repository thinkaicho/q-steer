"""Encode images and prompt banks once, then reuse plain tensor caches."""

from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import yaml
from tqdm import tqdm

from .algorithm import unit
from .data import Images, read_split, class_names
from .randomness import derive_seed, seed_everything


def templates(family, dataset):
    payload = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text())
    if family in ("G1", "G16"):
        return payload[family]["default"]
    if family == "H16" and dataset in payload["H16"]["inherit_G16"]:
        return payload["G16"]["default"]
    return payload[family][dataset]


def save_tensors(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    os.close(fd)
    try:
        with open(temporary, "wb") as handle:
            torch.save(payload, handle)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@torch.no_grad()
def encode_anchors(model, tokenize, classnames, prompt_templates, device):
    per_class = []
    for classname in classnames:
        prompts = [template.format(classname.replace("_", " ")) for template in prompt_templates]
        encoded = model.encode_text(tokenize(prompts).to(device)).float()
        per_class.append(unit(encoded).cpu())
    class_major = torch.stack(per_class, dim=0).float()
    return unit(class_major.mean(dim=1)).contiguous(), class_major.permute(1, 0, 2).contiguous()


def check_identity(payload, split):
    if payload["classnames"] != split.classnames or payload["sample_ids"] != split.sample_ids:
        raise ValueError(f"{split.name}: cached class/sample order differs; use --overwrite to re-encode")
    if not torch.equal(payload["labels"], split.labels):
        raise ValueError(f"{split.name}: cached labels differ; use --overwrite to re-encode")


@torch.no_grad()
def prepare(data_root, datasets, families, cache_dir, device, workers, model_cache,
            overwrite=False, encoder="base", text_only=False):
    import clip

    seed_everything(derive_seed(1, "features", datasets[0]))
    # CLIP runs in FP16 on CUDA. Normalize its outputs in FP32.
    # CPU inference uses FP32 for smoke tests.
    model, preprocess = clip.load("ViT-B/16", device=str(device), jit=False, download_root=str(model_cache))
    model.eval()
    cache_dir = Path(cache_dir)
    for name in datasets:
        seed_everything(derive_seed(1, "features", name))
        split = (SimpleNamespace(name=name, classnames=class_names(data_root, name))
                 if text_only else read_split(data_root, name))
        feature_file = cache_dir / "features" / f"{name}.pt"
        if text_only:
            pass
        elif feature_file.exists() and not overwrite:
            cached = torch.load(feature_file, map_location="cpu", weights_only=True)
            check_identity(cached, split)
            if cached["encoding_device"] != device.type:
                raise ValueError("CPU/GPU encoding cache mismatch; choose a new cache directory or --overwrite")
            print(f"Reusing {feature_file}")
            del cached
        else:
            loader = torch.utils.data.DataLoader(
                Images(split, preprocess), batch_size=64, shuffle=False,
                num_workers=workers, pin_memory=device.type == "cuda",
            )
            features, labels = [], []
            for images, target in tqdm(loader, desc=f"Encode {name}", disable=not sys.stderr.isatty()):
                features.append(unit(model.encode_image(images.to(device)).float()).cpu())
                labels.append(target.long())
            payload = {
                "dataset": name, "backbone": "ViT-B/16", "encoding_device": device.type,
                "torch_version": str(torch.__version__), "feature_batch_size": 64,
                "features": torch.cat(features).contiguous(), "labels": torch.cat(labels).contiguous(),
                "classnames": split.classnames, "sample_ids": split.sample_ids,
            }
            if not torch.equal(payload["labels"], split.labels):
                raise RuntimeError("Encoding changed the test-image order")
            save_tensors(feature_file, payload)
            del features, labels, payload
        checkpoint_mtime = None
        if encoder == "orion":
            from .orion import load_text_encoder
            checkpoint = cache_dir / "checkpoints" / f"{name}__orion_generic3.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing {checkpoint}; run train-orion first")
            # Reload CLIP for each dataset so no preceding dataset's adapters survive.
            del model
            model, _ = clip.load("ViT-B/16", device=str(device), jit=False, download_root=str(model_cache))
            load_text_encoder(model, checkpoint, name, split.classnames)
            checkpoint_mtime = checkpoint.stat().st_mtime_ns
        for family in families[name]:
            tag = f"{name}__{family}" if encoder == "base" else f"{name}__orion__{family}"
            anchor_file = cache_dir / "anchors" / f"{tag}.pt"
            prompt_templates = templates(family, name)
            if anchor_file.exists() and not overwrite:
                cached = torch.load(anchor_file, map_location="cpu", weights_only=True)
                if (cached["classnames"] != split.classnames or cached["templates"] != prompt_templates
                        or cached["encoding_device"] != device.type
                        or cached.get("checkpoint_mtime_ns") != checkpoint_mtime):
                    raise ValueError(f"{anchor_file}: stale anchors; use --overwrite")
                print(f"Reusing {anchor_file}")
                continue
            anchors, bank = encode_anchors(model, clip.tokenize, split.classnames, prompt_templates, device)
            save_tensors(anchor_file, {
                "dataset": name, "family": family, "backbone": "ViT-B/16",
                "encoding_device": device.type, "classnames": split.classnames,
                "encoder": encoder, "checkpoint_mtime_ns": checkpoint_mtime,
                "templates": prompt_templates, "anchors": anchors, "template_bank": bank,
            })
            print(f"Saved {anchor_file}")

