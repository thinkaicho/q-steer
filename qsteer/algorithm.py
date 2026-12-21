"""Q-Steer with tangent and Euclidean steering and a zero-shot baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


EPS = 1.0e-6


def unit(x: torch.Tensor) -> torch.Tensor:
    """Paper ``unit(x)``: row-wise L2 normalization in the input dtype."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def probability_margin(probabilities: torch.Tensor) -> torch.Tensor:
    """Paper template separation: top-1 minus top-2 probability."""
    if probabilities.shape[-1] < 2:
        return torch.ones(probabilities.shape[:-1], device=probabilities.device, dtype=probabilities.dtype)
    top2 = probabilities.topk(k=2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]).clamp_min(0.0)


@dataclass(frozen=True)
class QSteerConfig:
    """Q-Steer operating point.

    Paper symbols:
        ``k_n`` -> :math:`K_n`, neighborhood size.
        ``k_p`` -> :math:`K_p`, posterior sparsity.
        ``delta_conf`` -> :math:`\\delta_{conf}`, memory-write threshold.
        ``lambda_s`` -> :math:`\\lambda_s`, neighbor smoothing weight.
        ``mu`` -> :math:`\\mu`, visual-memory EMA retention.
        ``logit_scale`` -> :math:`\\tau`, fixed CLIP score scale.
    """

    variant: str = "full"
    geometry: str = "tangent"
    k_n: int = 9
    k_p: int = 5
    delta_conf: float = 0.25
    lambda_s: float = 0.85
    mu: float = 0.9
    logit_scale: float = 100.0

    def validate(self) -> None:
        """Validate all paper-controlled hyperparameters."""
        if self.variant not in {"full", "zero_shot"}:
            raise ValueError(f"Unknown Q-Steer variant: {self.variant}")
        if self.geometry not in {"tangent", "euclidean"}:
            raise ValueError(f"Unknown geometry: {self.geometry}")
        if self.k_n < 0 or self.k_p < 0:
            raise ValueError("K_n and K_p must be non-negative")
        if not 0.0 <= self.delta_conf <= 1.0:
            raise ValueError("delta_conf must be in [0, 1]")
        if not 0.0 <= self.lambda_s <= 1.0:
            raise ValueError("lambda_s must be in [0, 1]")
        if not 0.0 <= self.mu <= 1.0:
            raise ValueError("mu must be in [0, 1]")


@dataclass
class QSteerOutput:
    """Zero-shot logits, adapted logits, and adapted features on CPU."""

    zero_shot_logits: torch.Tensor
    adapted_logits: torch.Tensor
    adapted_features: torch.Tensor


class QSteerAdapter:
    """Stateful Q-Steer operator for one batch task or one online stream.

    Args:
        num_classes: :math:`K`.
        feature_dim: :math:`d`.
        config: Paper operating point.

    State:
        ``memory[c]`` is :math:`m_c`; ``seen[c]`` says whether it exists.
    """

    def __init__(self, *, num_classes: int, feature_dim: int, config: QSteerConfig):
        """Validate the paper operating point and initialize empty task state."""
        config.validate()
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Reset task-local memory at an explicit task/stream boundary."""
        self.memory = torch.zeros(self.num_classes, self.feature_dim, dtype=torch.float32)
        self.seen = torch.zeros(self.num_classes, dtype=torch.bool)

    def _move_state(self, device: torch.device) -> None:
        """Move persistent task-local memory to the active feature device."""
        self.memory = self.memory.to(device)
        self.seen = self.seen.to(device)

    def _prompt_bank_posterior(self, z: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """Compute :math:`p_i^{pb}` from ``bank[M,K,d]``.

        The template score is confidence plus margin. The softmax temperature is 1.
        """
        if bank.ndim != 3 or bank.shape[1:] != (self.num_classes, self.feature_dim):
            raise ValueError(f"Expected template bank [M,K,d], got {tuple(bank.shape)}")
        logits = self.config.logit_scale * torch.einsum("bd,mcd->bmc", z, bank)
        per_template = F.softmax(logits, dim=2)
        score = per_template.max(dim=2).values + probability_margin(per_template)
        template_weight = F.softmax(score, dim=1)
        posterior = torch.einsum("bm,bmc->bc", template_weight, per_template)
        return posterior / posterior.sum(dim=1, keepdim=True).clamp_min(EPS)

    def _update_memory(
        self,
        z: torch.Tensor,
        base_probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Update visual prototypes using confident base pseudo-labels."""
        write_mask = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
        if self.config.variant == "zero_shot":
            return write_mask, 0
        confidence, pseudo_label = base_probabilities.max(dim=1)
        write_mask = confidence >= self.config.delta_conf
        updated = 0
        for class_id_value in pseudo_label[write_mask].unique().tolist():
            class_id = int(class_id_value)
            selected = write_mask & (pseudo_label == class_id)
            weights = confidence[selected]
            if not selected.any() or float(weights.sum()) <= 0.0:
                continue
            current = unit((weights[:, None] * z[selected]).sum(dim=0, keepdim=True))[0]
            if bool(self.seen[class_id]):
                current = unit(
                    self.config.mu * self.memory[class_id : class_id + 1]
                    + (1.0 - self.config.mu) * current[None, :]
                )[0]
            self.memory[class_id] = current
            self.seen[class_id] = True
            updated += 1

        return write_mask, updated

    def _smooth(self, z: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Apply :math:`K_n` within-batch smoothing with weight ``lambda_s``."""
        if self.config.variant == "zero_shot" or self.config.k_n == 0 or z.shape[0] <= 1:
            return probabilities
        count = min(self.config.k_n, z.shape[0] - 1)
        affinity = z @ z.T
        affinity.fill_diagonal_(-torch.inf)
        neighbors = affinity.topk(k=count, dim=1).indices
        neighbor_probability = probabilities[neighbors].mean(dim=1)
        value = (1.0 - self.config.lambda_s) * probabilities
        value = value + self.config.lambda_s * neighbor_probability
        return value / value.sum(dim=1, keepdim=True).clamp_min(EPS)

    def _sparsify(self, probabilities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct :math:`p_i^{sp}` and record selected class counts."""
        if self.config.variant == "zero_shot" or self.config.k_p == 0 or self.config.k_p >= self.num_classes:
            count = (probabilities > 0).sum(dim=1)
            return probabilities, count
        values, indices = probabilities.topk(k=self.config.k_p, dim=1)
        sparse = torch.zeros_like(probabilities)
        sparse.scatter_(1, indices, values)
        sparse = sparse / sparse.sum(dim=1, keepdim=True).clamp_min(EPS)
        return sparse, torch.full(
            (probabilities.shape[0],), self.config.k_p, dtype=torch.long, device=probabilities.device
        )

    @torch.no_grad()
    def adapt_batch(
        self,
        image_features: torch.Tensor,
        anchors: torch.Tensor,
        template_bank: torch.Tensor | None,
    ) -> QSteerOutput:
        """Adapt one batch.

        Shapes:
            ``image_features``: ``[B,d]``.
            ``anchors``: ``[K,d]`` serialized FP32 anchor matrix :math:`A`.
            ``template_bank``: ``[M,K,d]`` or ``None``.
            return logits: ``[B,K]``.
        """
        self._move_state(image_features.device)
        z = unit(image_features.float())
        anchors = unit(anchors.to(device=z.device, dtype=torch.float32))
        if anchors.shape != (self.num_classes, self.feature_dim):
            raise ValueError(f"Expected anchors {(self.num_classes, self.feature_dim)}, got {tuple(anchors.shape)}")
        bank = None
        if template_bank is not None:
            bank = template_bank.to(device=z.device, dtype=torch.float32)
            bank = unit(bank.reshape(-1, self.feature_dim)).reshape_as(bank)

        zero_logits = self.config.logit_scale * z @ anchors.T
        base_probability = F.softmax(zero_logits, dim=1)
        if self.config.variant == "full":
            if bank is None:
                raise ValueError("Q-Steer requires a serialized template bank")
            steering_source = self._prompt_bank_posterior(z, bank)
        else:
            steering_source = base_probability

        write_mask, updated_classes = self._update_memory(z, base_probability)
        smoothed = self._smooth(z, steering_source)
        sparse, selected_count = self._sparsify(smoothed)

        raw_direction = torch.zeros_like(z)
        tangent_direction = torch.zeros_like(z)
        applied_direction = torch.zeros_like(z)
        adapted = z
        if self.config.variant == "full":
            if bool(self.seen.any()):
                displacement = torch.zeros_like(anchors)
                displacement[self.seen] = anchors[self.seen] - unit(self.memory[self.seen])
                raw_direction = sparse @ displacement
            else:
                raw_direction = sparse @ anchors
            radial_beta = (z * raw_direction).sum(dim=1)
            tangent_direction = raw_direction - radial_beta[:, None] * z
            applied_direction = tangent_direction if self.config.geometry == "tangent" else raw_direction
            adapted = unit(z + applied_direction)
        else:
            radial_beta = torch.zeros(z.shape[0], device=z.device)

        if self.config.variant == "full":
            adapted_logits = self.config.logit_scale * adapted @ anchors.T
        else:
            adapted_logits = zero_logits

        return QSteerOutput(
            zero_shot_logits=zero_logits.detach().cpu(),
            adapted_logits=adapted_logits.detach().cpu(),
            adapted_features=adapted.detach().cpu(),
        )
