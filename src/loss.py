"""PGE-ProtoNet 损失函数。

``L_total = L_evid + λ_KL * anneal * L_KL + λ_sep * L_sep + λ_comp * L_comp``

本文件中的 Dirichlet KL 使用 lgamma/digamma 的闭式表达，不使用采样近似。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import finite_tensors


def _as_float32(tensor: torch.Tensor) -> torch.Tensor:
    """敏感的概率/对数 Gamma 运算统一转为 float32（兼容 AMP）。"""

    return tensor.float()


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """计算 KL(Dir(alpha) || Dir(1,...,1)) 的闭式解。

    KL = log Γ(S) - Σ log Γ(α_i) - log Γ(K)
         + Σ (α_i - 1) (ψ(α_i) - ψ(S))
    """

    if alpha.ndim != 2:
        raise ValueError(f"alpha 必须是 [B,K] 二维张量，收到 {tuple(alpha.shape)}。")
    if alpha.shape[1] < 1:
        raise ValueError("alpha 的类别维度不能为空。")
    alpha = _as_float32(alpha)
    if not torch.isfinite(alpha).all():
        raise FloatingPointError("Dirichlet alpha 含 NaN/Inf，无法计算 KL。")
    if bool((alpha <= 0).any()):
        raise ValueError("Dirichlet alpha 必须严格为正。")

    num_classes = alpha.shape[-1]
    alpha_sum = alpha.sum(dim=-1)
    log_normalizer = (
        torch.lgamma(alpha_sum)
        - torch.lgamma(alpha).sum(dim=-1)
        - torch.lgamma(torch.tensor(float(num_classes), device=alpha.device, dtype=alpha.dtype))
    )
    expected_log = torch.digamma(alpha) - torch.digamma(alpha_sum).unsqueeze(-1)
    kl = log_normalizer + ((alpha - 1.0) * expected_log).sum(dim=-1)
    # 理论上 KL>=0；仅消除浮点误差导致的极小负值，不做行为性截断。
    return kl.clamp_min(0.0)


class EvidentialLoss(nn.Module):
    """证据 MSE + KL 正则 + 原型分离 + 类内聚集。"""

    def __init__(
        self,
        num_classes: int,
        lambda_kl: float = 0.01,
        lambda_sep: float = 0.05,
        lambda_comp: float = 0.1,
        kl_anneal_epochs: int = 10,
        separation_margin: float = 1.0,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes 必须至少为 1。")
        if lambda_kl < 0 or lambda_sep < 0 or lambda_comp < 0:
            raise ValueError("损失权重不得为负。")
        if kl_anneal_epochs <= 0:
            raise ValueError("kl_anneal_epochs 必须为正。")
        if separation_margin < 0:
            raise ValueError("原型分离 margin 不得为负。")
        self.num_classes = int(num_classes)
        self.lambda_kl = float(lambda_kl)
        self.lambda_sep = float(lambda_sep)
        self.lambda_comp = float(lambda_comp)
        self.kl_anneal_epochs = int(kl_anneal_epochs)
        self.separation_margin = float(separation_margin)

    def kl_annealing_factor(self, epoch: int) -> float:
        """使用 0-based epoch：anneal = min(1, epoch / kl_anneal_epochs)。"""

        if epoch < 0:
            raise ValueError("epoch 不得为负。")
        return float(min(1.0, float(epoch) / float(self.kl_anneal_epochs)))

    def evidential_mse(
        self,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """证据 MSE：按类别求和后对 batch（可加权）平均。"""

        alpha = _as_float32(alpha)
        if alpha.ndim != 2 or alpha.shape[1] != self.num_classes:
            raise ValueError(
                f"alpha 必须为 [B,{self.num_classes}]，收到 {tuple(alpha.shape)}。"
            )
        targets = targets.long()
        if targets.ndim != 1 or targets.shape[0] != alpha.shape[0]:
            raise ValueError("targets 必须是长度等于 batch 的一维张量。")
        if bool((targets < 0).any()) or bool((targets >= self.num_classes).any()):
            raise ValueError("targets 含越界类别索引。")
        one_hot = F.one_hot(targets, num_classes=self.num_classes).to(alpha.dtype)
        strength = alpha.sum(dim=-1, keepdim=True)
        if bool((strength <= 0).any()):
            raise FloatingPointError("Dirichlet strength S 非正。")
        probabilities = alpha / strength
        # 原始证据 MSE 的方差项。该式等于 p(1-p)/(S+1)，但此处保留题设形式。
        variance = alpha * (strength - alpha) / (strength.square() * (strength + 1.0))
        per_sample = ((one_hot - probabilities).square() + variance).sum(dim=-1)
        if sample_weights is not None:
            weights = _as_float32(sample_weights).reshape(-1)
            if weights.shape[0] != alpha.shape[0]:
                raise ValueError("sample_weights 长度与 batch 不一致。")
            per_sample = per_sample * weights
            return per_sample.sum() / weights.sum().clamp_min(1e-12)
        return per_sample.mean()

    def prototype_separation(self, prototypes: torch.Tensor) -> torch.Tensor:
        """L_sep = mean_{i≠j} ReLU(margin - ||mu_i - mu_j||_2)^2。"""

        if prototypes.ndim != 2:
            raise ValueError("prototypes 必须为二维张量。")
        normalized = F.normalize(prototypes.float(), dim=-1, eps=1e-8)
        num_classes = normalized.shape[0]
        if num_classes < 2:
            # 返回与参数相连的零，保持梯度图和设备一致。
            return normalized.sum() * 0.0
        distances = torch.cdist(normalized, normalized, p=2)
        off_diagonal = ~torch.eye(num_classes, dtype=torch.bool, device=normalized.device)
        penalties = F.relu(self.separation_margin - distances[off_diagonal]).square()
        return penalties.mean()

    def prototype_compactness(
        self,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """L_comp = mean ||z_i - mu_{y_i}||_2^2，仅使用已知训练样本。"""

        embeddings = _as_float32(embeddings)
        targets = targets.long()
        if embeddings.ndim != 2 or prototypes.ndim != 2:
            raise ValueError("embeddings/prototypes 必须为二维张量。")
        if embeddings.shape[1] != prototypes.shape[1]:
            raise ValueError("embeddings 与 prototypes 的维度不一致。")
        if targets.ndim != 1 or targets.shape[0] != embeddings.shape[0]:
            raise ValueError("targets 长度与 embeddings 不一致。")
        if bool((targets < 0).any()) or bool((targets >= prototypes.shape[0]).any()):
            raise ValueError("compactness 的 targets 越界。")
        z = F.normalize(embeddings, dim=-1, eps=1e-8)
        mu = F.normalize(prototypes, dim=-1, eps=1e-8)
        per_sample = (z - mu[targets]).square().sum(dim=-1)
        if sample_weights is not None:
            weights = _as_float32(sample_weights).reshape(-1)
            if weights.shape[0] != z.shape[0]:
                raise ValueError("sample_weights 长度与 batch 不一致。")
            per_sample = per_sample * weights
            return per_sample.sum() / weights.sum().clamp_min(1e-12)
        return per_sample.mean()

    def forward(
        self,
        alpha: torch.Tensor,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        epoch: int,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # 敏感损失（尤其 cdist / KL）在 autocast 之外以 FP32 计算。
        with torch.autocast(device_type=alpha.device.type, enabled=False):
            return self._forward_impl(
                alpha, embeddings, targets, prototypes, epoch, sample_weights
            )

    def _forward_impl(
        self,
        alpha: torch.Tensor,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        epoch: int,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        alpha = _as_float32(alpha)
        embeddings = _as_float32(embeddings)
        prototypes = _as_float32(prototypes)
        if alpha.shape[0] != embeddings.shape[0]:
            raise ValueError("alpha 与 embeddings 的 batch 大小不一致。")

        loss_evid = self.evidential_mse(alpha, targets, sample_weights)
        # 只惩罚错误类别的证据；真实类别的正确证据不应被 KL 推向 1。
        # 与 README 及标准 EDL 目标一致：alpha_tilde = y + (1-y)*alpha。
        one_hot = F.one_hot(targets.long(), num_classes=self.num_classes).to(alpha.dtype)
        alpha_tilde = one_hot + (1.0 - one_hot) * alpha
        kl = dirichlet_kl_to_uniform(alpha_tilde)
        if sample_weights is None:
            loss_kl = kl.mean()
        else:
            weights = _as_float32(sample_weights).reshape(-1)
            loss_kl = (kl * weights).sum() / weights.sum().clamp_min(1e-12)
        anneal = self.kl_annealing_factor(epoch)
        effective_kl = anneal * self.lambda_kl * loss_kl
        loss_sep = self.prototype_separation(prototypes)
        loss_comp = self.prototype_compactness(
            embeddings, targets, prototypes, sample_weights
        )
        total = (
            loss_evid
            + effective_kl
            + self.lambda_sep * loss_sep
            + self.lambda_comp * loss_comp
        )
        components = {
            "loss_total": total,
            "loss_evid": loss_evid,
            "loss_kl": loss_kl,
            "loss_kl_effective": effective_kl,
            "loss_sep": loss_sep,
            "loss_comp": loss_comp,
            "kl_anneal": torch.tensor(anneal, device=alpha.device, dtype=torch.float32),
        }
        for name, value in components.items():
            if value.ndim != 0:
                raise RuntimeError(f"损失分量 {name} 必须为标量。")
        finite_tensors(components)
        return components


class MixtureEvidentialLoss(EvidentialLoss):
    """混合原型版损失：证据 MSE + KL + 跨类分离 + 最近子原型聚集 + 负载均衡。

    与单原型版的差异：
      * 分离项只在**不同类**的子原型之间施加（同类子原型应当彼此靠近）；
      * 聚集项使用样本到本类最近子原型的距离；
      * 负载均衡项防止所有样本塌缩到同一个子原型。
    """

    def __init__(
        self,
        num_classes: int,
        num_subprototypes: int,
        lambda_balance: float = 0.01,
        **kwargs: float | int,
    ) -> None:
        super().__init__(num_classes=num_classes, **kwargs)  # type: ignore[arg-type]
        if num_subprototypes < 2:
            raise ValueError("num_subprototypes 至少为 2。")
        if lambda_balance < 0:
            raise ValueError("lambda_balance 不得为负。")
        self.num_subprototypes = int(num_subprototypes)
        self.lambda_balance = float(lambda_balance)

    def mixture_separation(self, prototypes: torch.Tensor) -> torch.Tensor:
        if prototypes.ndim != 3:
            raise ValueError("混合原型分离项需要 [C,M,D] 张量。")
        normalized = F.normalize(prototypes.float(), dim=-1, eps=1e-8)
        flat = normalized.reshape(-1, normalized.shape[-1])
        class_ids = torch.arange(self.num_classes, device=flat.device).repeat_interleave(
            self.num_subprototypes
        )
        distances = torch.cdist(flat, flat, p=2)
        different_class = class_ids[:, None] != class_ids[None, :]
        penalties = F.relu(self.separation_margin - distances[different_class]).square()
        return penalties.mean()

    def mixture_compactness(
        self,
        sub_distances: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets = targets.long()
        if sub_distances.ndim != 3:
            raise ValueError("sub_distances 必须为 [B,C,M]。")
        if sub_distances.shape[1] != self.num_classes:
            raise ValueError("sub_distances 的类别维度与 num_classes 不一致。")
        per_sample = sub_distances.gather(
            1, targets.view(-1, 1, 1).expand(-1, 1, sub_distances.shape[2])
        ).squeeze(1).min(dim=1).values
        if sample_weights is not None:
            weights = _as_float32(sample_weights).reshape(-1)
            return (per_sample * weights).sum() / weights.sum().clamp_min(1e-12)
        return per_sample.mean()

    def balance_penalty(
        self, sub_distances: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """按类统计样本落在本类哪个子原型上，惩罚塌缩到单一子原型。"""

        targets = targets.long()
        if sub_distances.ndim != 3:
            raise ValueError("sub_distances 必须为 [B,C,M]。")
        if sub_distances.shape[0] != targets.shape[0]:
            raise ValueError("sub_distances 与 targets 的 batch 大小不一致。")
        own = sub_distances.gather(
            1, targets.view(-1, 1, 1).expand(-1, 1, sub_distances.shape[2])
        ).squeeze(1)
        local_assignments = own.argmin(dim=1)
        penalties: list[torch.Tensor] = []
        for class_index in torch.unique(targets):
            mask = targets == class_index
            counts = torch.bincount(
                local_assignments[mask], minlength=self.num_subprototypes
            ).float()
            probabilities = counts / counts.sum().clamp_min(1.0)
            probabilities = probabilities.clamp_min(1e-8)
            penalties.append(
                (probabilities * (probabilities.log() + math.log(self.num_subprototypes))).sum()
            )
        if not penalties:
            return sub_distances.float().sum() * 0.0
        return torch.stack(penalties).mean()

    def forward(  # type: ignore[override]
        self,
        alpha: torch.Tensor,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        epoch: int,
        sample_weights: torch.Tensor | None = None,
        sub_distances: torch.Tensor | None = None,
        sub_assignments: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=alpha.device.type, enabled=False):
            return self._forward_impl(
                alpha,
                embeddings,
                targets,
                prototypes,
                epoch,
                sample_weights,
                sub_distances=sub_distances,
                sub_assignments=sub_assignments,
            )

    def _forward_impl(  # type: ignore[override]
        self,
        alpha: torch.Tensor,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        epoch: int,
        sample_weights: torch.Tensor | None = None,
        *,
        sub_distances: torch.Tensor | None = None,
        sub_assignments: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if sub_distances is None or sub_assignments is None:
            raise ValueError("混合原型损失需要 sub_distances 与 sub_assignments。")
        alpha = _as_float32(alpha)
        embeddings = _as_float32(embeddings)
        prototypes = _as_float32(prototypes)
        if alpha.shape[0] != embeddings.shape[0]:
            raise ValueError("alpha 与 embeddings 的 batch 大小不一致。")

        loss_evid = self.evidential_mse(alpha, targets, sample_weights)
        one_hot = F.one_hot(targets.long(), num_classes=self.num_classes).to(alpha.dtype)
        alpha_tilde = one_hot + (1.0 - one_hot) * alpha
        kl = dirichlet_kl_to_uniform(alpha_tilde)
        if sample_weights is None:
            loss_kl = kl.mean()
        else:
            weights = _as_float32(sample_weights).reshape(-1)
            loss_kl = (kl * weights).sum() / weights.sum().clamp_min(1e-12)
        anneal = self.kl_annealing_factor(epoch)
        effective_kl = anneal * self.lambda_kl * loss_kl
        loss_sep = self.mixture_separation(prototypes)
        loss_comp = self.mixture_compactness(sub_distances, targets, sample_weights)
        loss_bal = self.balance_penalty(sub_distances, targets)
        total = (
            loss_evid
            + effective_kl
            + self.lambda_sep * loss_sep
            + self.lambda_comp * loss_comp
            + self.lambda_balance * loss_bal
        )
        components = {
            "loss_total": total,
            "loss_evid": loss_evid,
            "loss_kl": loss_kl,
            "loss_kl_effective": effective_kl,
            "loss_sep": loss_sep,
            "loss_comp": loss_comp,
            "loss_balance": loss_bal,
            "kl_anneal": torch.tensor(anneal, device=alpha.device, dtype=torch.float32),
        }
        for name, value in components.items():
            if value.ndim != 0:
                raise RuntimeError(f"损失分量 {name} 必须为标量。")
        finite_tensors(components)
        return components


__all__ = ["EvidentialLoss", "MixtureEvidentialLoss", "dirichlet_kl_to_uniform"]
