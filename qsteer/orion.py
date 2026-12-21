"""Train and load an ORION text encoder using the Generic-3 prompts."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .algorithm import unit
from .prepare import save_tensors
from .randomness import seed_everything

GENERIC3 = ("a photo of a {}.", "a picture of a {}.", "an image of a {}.")

class LoRALinear(nn.Module):
    """ORION frozen linear map plus trainable low-rank residual."""

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float, dropout: float):
        """Clone and freeze a base projection, then add trainable low-rank maps."""
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frozen base and scaled LoRA residual."""
        base = F.linear(x, self.weight, self.bias)
        residual = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base + residual


def add_lora_to_text_encoder(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
) -> list[str]:
    """Wrap the linear layers of the text transformer with LoRA."""
    if not hasattr(model, "transformer"):
        raise AttributeError("CLIP model has no text transformer")
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []

    def visit(parent: nn.Module) -> None:
        """Collect eligible text-transformer linear children before mutation."""
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                replacements.append((parent, name, child))
            else:
                visit(child)

    visit(model.transformer)
    names: list[str] = []
    for parent, name, child in replacements:
        wrapped = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
        wrapped.to(device=child.weight.device, dtype=child.weight.dtype)
        setattr(parent, name, wrapped)
        names.append(name)
    if not replacements:
        raise RuntimeError("No text-transformer linear layers were wrapped")
    return names


class TextPromptDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Fixed text-only training examples from class names and generic-3."""

    def __init__(
        self,
        *,
        classnames: list[str],
        templates: list[str],
        tokenize: Any,
        repeats_per_class: int,
    ):
        """Tokenize the full ordered class-by-generic3 training corpus."""
        texts: list[str] = []
        labels: list[int] = []
        for class_id, classname in enumerate(classnames):
            clean = classname.replace("_", " ")
            prompts = [template.format(clean) for template in templates]
            prompts *= max(1, repeats_per_class)
            texts.extend(prompts)
            labels.extend([class_id] * len(prompts))
        self.tokens = tokenize(texts, truncate=True).cpu()
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of repeated text-only prompt examples."""
        return self.labels.numel()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one token row and its class ID."""
        return self.tokens[index], self.labels[index]


class CosineClassifier(nn.Module):
    """ORION cosine head used only during text-side training."""

    def __init__(self, initial_weight: torch.Tensor, scale: float = 10.0):
        """Initialize the trainable head from normalized generic-3 prototypes."""
        super().__init__()
        self.weight = nn.Parameter(initial_weight.detach().clone())
        self.logit_scale = nn.Parameter(torch.tensor(math.log(scale), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute scaled cosine logits against normalized head rows."""
        return self.logit_scale.exp() * unit(x) @ unit(self.weight).T


@dataclass(frozen=True)
class OrionTrainingConfig:
    """Generic-3 training settings shared across datasets."""

    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 5.0e-6
    weight_decay: float = 0.01
    repeats_per_class: int = 8
    lambda_orth: float = 2.0
    beta_proto: float = 1.0
    alpha_align: float = 1.0
    grow_lambda: float = 1.15
    lora_rank: int = 8
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    seed: int = 1


@torch.no_grad()
def build_text_prototypes(
    model: Any,
    tokenize: Any,
    classnames: list[str],
    templates: list[str],
    device: torch.device,
) -> torch.Tensor:
    """Build mean generic-3 prototypes ``V[K,d]`` in FP32."""
    prototypes: list[torch.Tensor] = []
    for classname in classnames:
        clean = classname.replace("_", " ")
        tokens = tokenize([template.format(clean) for template in templates], truncate=True).to(device)
        embeddings = unit(model.encode_text(tokens).float())
        prototypes.append(unit(embeddings.mean(dim=0, keepdim=True))[0])
    return torch.stack(prototypes)


def train_text_encoder(model, tokenize, dataset, classnames, device, output_path,
                       config=OrionTrainingConfig()):
    """Train a fresh text encoder; images and target-instance labels are not used."""
    seed_everything(config.seed)
    for parameter in model.parameters():
        parameter.requires_grad = False
    add_lora_to_text_encoder(model, rank=config.lora_rank, alpha=config.lora_alpha,
                             dropout=config.lora_dropout)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("visual" in name for name in trainable):
        raise RuntimeError("Only text-side LoRA parameters may be trainable")
    model.float()
    initial = build_text_prototypes(model, tokenize, classnames, list(GENERIC3), device)
    targets = initial.detach().clone()
    classifier = CosineClassifier(initial).to(device)
    corpus = TextPromptDataset(classnames=classnames, templates=list(GENERIC3), tokenize=tokenize,
                               repeats_per_class=config.repeats_per_class)
    loader = DataLoader(corpus, batch_size=config.batch_size, shuffle=True, num_workers=0,
                        drop_last=False, generator=torch.Generator().manual_seed(config.seed))
    parameters = [parameter for parameter in list(model.parameters()) + list(classifier.parameters())
                  if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    coefficient = config.lambda_orth
    losses = []
    for epoch in range(config.epochs):
        model.train()
        classifier.train()
        total, steps = 0.0, 0
        for tokens, labels in loader:
            tokens, labels = tokens.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
                features = unit(model.encode_text(tokens))
                weights = unit(classifier.weight)
                gram = weights @ weights.T
                identity = torch.eye(len(gram), device=device, dtype=gram.dtype)
                loss_orthogonal = (gram - identity).pow(2).sum()
                loss_prototype = F.mse_loss(weights, targets)
                loss_alignment = F.mse_loss(features, weights[labels])
                loss = (config.beta_proto * loss_prototype + coefficient * loss_orthogonal
                        + config.alpha_align * loss_alignment)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            steps += 1
        losses.append(total / max(steps, 1))
        print(f"ORION {dataset}: epoch {epoch + 1}/{config.epochs}, loss={losses[-1]:.6f}", flush=True)
        coefficient *= config.grow_lambda
    checkpoint = {
        "dataset": dataset, "backbone": "ViT-B/16", "classnames": classnames,
        "templates": list(GENERIC3), "training_recipe": asdict(config), "epoch_losses": losses,
        "trainable_parameter_names": trainable,
        "text_encoder": {key: value.detach().cpu() for key, value in model.state_dict().items()
                         if not key.startswith("visual.")},
        "head": {key: value.detach().cpu() for key, value in classifier.state_dict().items()},
    }
    save_tensors(output_path, checkpoint)
    return checkpoint


def load_text_encoder(model, path, dataset, classnames):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["dataset"] != dataset or checkpoint["classnames"] != classnames:
        raise ValueError("ORION checkpoint dataset/class order mismatch")
    if checkpoint["templates"] != list(GENERIC3):
        raise ValueError("ORION checkpoints must use the ordered Generic-3 bank")
    if checkpoint["training_recipe"] != asdict(OrionTrainingConfig()):
        raise ValueError("Checkpoint does not use the paper's complete 20-epoch training recipe")
    if any(key.startswith("visual.") for key in checkpoint["text_encoder"]):
        raise ValueError("A text-only checkpoint must not contain visual weights")
    config = OrionTrainingConfig(**checkpoint["training_recipe"])
    add_lora_to_text_encoder(model, rank=config.lora_rank, alpha=config.lora_alpha,
                             dropout=config.lora_dropout)
    missing, unexpected = model.load_state_dict(checkpoint["text_encoder"], strict=False)
    if any(not key.startswith("visual.") for key in missing) or unexpected:
        raise ValueError(f"Incomplete ORION text checkpoint: {missing}, {unexpected}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.eval()


def train(data_root, datasets, cache_dir, device, model_cache, overwrite=False, resume=False):
    import clip
    from .data import class_names

    for dataset in datasets:
        classnames = class_names(data_root, dataset)
        path = Path(cache_dir) / "checkpoints" / f"{dataset}__orion_generic3.pt"
        if path.exists() and not overwrite:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (resume and saved["classnames"] == classnames and saved["templates"] == list(GENERIC3)
                    and saved["training_recipe"] == asdict(OrionTrainingConfig())):
                print(f"Reusing {path}")
                continue
            raise FileExistsError(f"{path}: use --resume, --overwrite, or a new --cache-dir")
        model, _ = clip.load("ViT-B/16", device=str(device), jit=False,
                             download_root=str(model_cache))
        train_text_encoder(model, clip.tokenize, dataset, classnames, device, path)
        del model

