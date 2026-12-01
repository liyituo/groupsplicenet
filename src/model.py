"""PGE_MiTA_ProtoNet：协议语义分组 + MiTA 注意力 + 门控融合 + 证据原型。

结构：
    x (71 维，顺序由 feature_schema 决定)
      -> 六个语义组 Sub-MLP -> [B,6,64] token（含组身份 embedding）
      -> MiTA（共享压缩 KV + 路由 Top-k 专家，统一 softmax）
      -> Sigmoid 门控 + 残差 + LayerNorm
      -> 掩码注意力池化 -> Linear(64,128) -> L2 归一化 z
      -> 证据原型：d_c²、e_c=A·exp(-d_c²/τ)、Dirichlet(Vacuity)

本文件只保留唯一主模型，不再包含 Flat-MLP、无注意力或 Softmax 对照分支。
所有距离均为平方欧氏距离，不估计协方差，也不做矩阵求逆。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import MiTAAttention
from config import GROUP_ORDER, ExperimentConfig

MODEL_ARCHITECTURE = "PGEMiTAProtoNet"
MODEL_NAME = "PGE_MiTA_ProtoNet"


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """对 mask=True 的有效位置做 softmax；全无效时报错而不是产生 NaN。"""

    if logits.shape != mask.shape:
        raise ValueError(f"mask 形状 {tuple(mask.shape)} 与 logits {tuple(logits.shape)} 不一致。")
    if not bool(mask.any()):
        raise ValueError("masked_softmax 至少需要一个有效位置。")
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    return torch.softmax(masked, dim=dim)


class GroupSubMLP(nn.Module):
    """单个协议语义组的编码器。"""

    def __init__(self, input_dim: int, embed_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("GroupSubMLP 的 input_dim 必须为正。")
        self.net = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class SemanticMiTAEncoder(nn.Module):
    """六组语义 token + MiTA + 门控融合 + 掩码池化。"""

    def __init__(
        self,
        group_dims: Sequence[int],
        embed_dim: int = 64,
        latent_dim: int = 128,
        num_heads: int = 4,
        num_landmarks: int = 2,
        topk: int = 2,
        dropout: float = 0.1,
        allow_missing_groups: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim 必须能被 num_heads 整除。")
        dims = tuple(int(v) for v in group_dims)
        if len(dims) != len(GROUP_ORDER):
            raise ValueError(
                f"必须提供恰好 {len(GROUP_ORDER)} 个语义组维度，收到 {len(dims)}。"
            )
        if any(v < 0 for v in dims):
            raise ValueError("语义组维度不得为负数。")
        present = torch.tensor([v > 0 for v in dims], dtype=torch.bool)
        if not bool(present.any()):
            raise ValueError("至少需要一个非空语义组。")
        if bool((~present).any()) and not allow_missing_groups:
            missing = [GROUP_ORDER[i] for i, ok in enumerate(present.tolist()) if not ok]
            raise ValueError(
                f"严格模式禁止完全缺失语义组 {missing}；如确需运行，请显式启用 "
                "allow_missing_groups=True 以使用可学习缺失 Token。"
            )

        self.group_dims = dims
        self.allow_missing_groups = bool(allow_missing_groups)
        self.has_missing_groups = any(dim == 0 for dim in dims)
        self.embed_dim = int(embed_dim)
        self.latent_dim = int(latent_dim)
        self.register_buffer("present_group_mask", present, persistent=True)

        self.sub_mlps = nn.ModuleList(
            [GroupSubMLP(dim, embed_dim, dropout) if dim > 0 else nn.Identity() for dim in dims]
        )
        self.group_embeddings = nn.Parameter(torch.zeros(len(dims), embed_dim))
        nn.init.normal_(self.group_embeddings, mean=0.0, std=0.02)
        # 仅完全缺失的组会读取该 Token；有效组不会使用它。
        self.missing_tokens = nn.Parameter(torch.zeros(len(dims), embed_dim))
        nn.init.normal_(self.missing_tokens, mean=0.0, std=0.02)

        self.attention = MiTAAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_landmarks=num_landmarks,
            topk=topk,
            dropout=dropout,
        )
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.pool_score = nn.Linear(embed_dim, 1)
        self.projection = nn.Linear(embed_dim, latent_dim)

    def _build_group_tokens(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f"语义编码器期望二维输入，收到 {tuple(features.shape)}。")
        expected = int(sum(self.group_dims))
        if features.shape[1] != expected:
            raise ValueError(f"语义输入维度应为 {expected}，收到 {features.shape[1]}。")

        batch = features.shape[0]
        tokens = features.new_empty((batch, len(self.group_dims), self.embed_dim))
        offset = 0
        for index, (dim, mlp) in enumerate(zip(self.group_dims, self.sub_mlps)):
            if dim > 0:
                group_input = features[:, offset : offset + dim]
                offset += dim
                tokens[:, index] = mlp(group_input) + self.group_embeddings[index]
            else:
                tokens[:, index] = (
                    self.missing_tokens[index].unsqueeze(0)
                    + self.group_embeddings[index].unsqueeze(0)
                )
        if offset != expected:
            raise RuntimeError("语义组维度切片与输入维度不一致。")
        return tokens

    def forward(
        self, features: torch.Tensor, return_attention: bool = False
    ) -> dict[str, torch.Tensor]:
        tokens = self._build_group_tokens(features)
        batch = tokens.shape[0]
        valid = self.present_group_mask.unsqueeze(0).expand(batch, -1)
        key_padding_mask = (~valid) if self.has_missing_groups else None

        attn_context, attn_weights = self.attention(
            tokens,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
        )
        gate = torch.sigmoid(self.gate(torch.cat([tokens, attn_context], dim=-1)))
        fused = self.attention_norm(tokens + gate * attn_context)

        pool_logits = self.pool_score(fused).squeeze(-1)
        pool_weights = _masked_softmax(pool_logits, valid, dim=-1)
        pooled = torch.sum(pool_weights.unsqueeze(-1) * fused, dim=1)
        embedding = F.normalize(self.projection(pooled), dim=-1, eps=1e-8)

        if return_attention and attn_weights is not None:
            attention_mean = attn_weights.mean(dim=1)
        else:
            attention_mean = torch.empty(0, device=features.device)

        return {
            "embedding": embedding,
            "attention_weights_mean": attention_mean,
            "gate_weights": gate.mean(dim=-1),
            "pool_weights": pool_weights,
            "present_group_mask": self.present_group_mask.detach().clone(),
        }


class EvidentialPrototypeLayer(nn.Module):
    """Dirichlet 证据原型层（固定 A=64、τ=0.5 的正则化证据函数）。

    e_c = A * exp(-d_c² / τ)，在 log 空间计算并做有限范围截断；
    alpha = e + 1，p = alpha / S，u = K / S。
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 128,
        evidence_scale: float = 64.0,
        temperature: float = 0.5,
        log_evidence_min: float = -60.0,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes 必须至少为 1。")
        if embedding_dim < 1:
            raise ValueError("embedding_dim 必须至少为 1。")
        if not math.isfinite(evidence_scale) or evidence_scale <= 0:
            raise ValueError("evidence_scale A 必须为有限正数。")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature τ 必须为有限正数。")
        if log_evidence_min >= 0:
            raise ValueError("log_evidence_min 必须为负。")

        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.evidence_scale = float(evidence_scale)
        self.log_evidence_min = float(log_evidence_min)
        self.register_buffer(
            "fixed_temperature", torch.tensor(float(temperature), dtype=torch.float32)
        )
        prototypes = torch.empty(self.num_classes, self.embedding_dim)
        nn.init.normal_(prototypes, mean=0.0, std=0.02)
        self.prototypes = nn.Parameter(prototypes)

    @property
    def A(self) -> float:
        return self.evidence_scale

    def current_temperature(self) -> torch.Tensor:
        return self.fixed_temperature

    def normalized_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes, p=2, dim=-1, eps=1e-8)

    def squared_distances(self, embeddings: torch.Tensor) -> torch.Tensor:
        # 仅在 autocast 之外计算：.float() 不能阻止外层 autocast 把 matmul 降精度。
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-8)
            mu = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-8)
            # 直接计算平方欧氏距离，避免展开式在 d²≈0 附近的相消误差。
            distances = (z.unsqueeze(1) - mu.unsqueeze(0)).square().sum(dim=-1)
        return distances

    def forward(self, embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"EvidentialPrototypeLayer 期望 [B,{self.embedding_dim}]，"
                f"收到 {tuple(embeddings.shape)}。"
            )
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-8)
            distance = self.squared_distances(z)
            temperature = (
                self.current_temperature()
                .to(device=z.device, dtype=torch.float32)
                .clamp_min(1e-6)
            )
            log_evidence = math.log(self.A) - distance / temperature
            log_evidence = torch.clamp(
                log_evidence, min=self.log_evidence_min, max=math.log(self.A)
            )
            evidence = torch.exp(log_evidence)
            alpha = evidence + 1.0
            dirichlet_strength = alpha.sum(dim=-1, keepdim=True)
            probabilities = alpha / dirichlet_strength
            uncertainty = self.num_classes / dirichlet_strength
            predictions = torch.argmax(probabilities, dim=-1)
        return {
            "embedding": z,
            "distances": distance,
            "evidence": evidence,
            "alpha": alpha,
            "probabilities": probabilities,
            "uncertainty": uncertainty.squeeze(-1),
            "predictions": predictions,
            "normalized_prototypes": F.normalize(self.prototypes.float(), dim=-1, eps=1e-8),
        }

    @torch.no_grad()
    def set_prototypes(self, prototypes: torch.Tensor) -> None:
        if tuple(prototypes.shape) != (self.num_classes, self.embedding_dim):
            raise ValueError(
                f"原型形状必须为 {(self.num_classes, self.embedding_dim)}，"
                f"收到 {tuple(prototypes.shape)}。"
            )
        if not torch.isfinite(prototypes).all():
            raise FloatingPointError("初始化原型包含 NaN/Inf。")
        self.prototypes.copy_(prototypes.to(self.prototypes.device, self.prototypes.dtype))

    @torch.no_grad()
    def initialize_from_class_means(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """用给定嵌入的类均值初始化原型（仅用于测试与工具函数）。"""

        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError("embeddings 形状与证据原型层不兼容。")
        if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("labels 形状与 embeddings 不兼容。")
        normalized = F.normalize(embeddings.float(), dim=-1, eps=1e-8)
        means = []
        for class_index in range(self.num_classes):
            mask = labels == class_index
            if int(mask.sum().item()) == 0:
                raise ValueError(
                    f"已知类别索引 {class_index} 在训练集中没有样本，无法初始化原型。"
                )
            means.append(F.normalize(normalized[mask].mean(dim=0), dim=-1, eps=1e-8))
        self.set_prototypes(torch.stack(means, dim=0).to(self.prototypes.device))

    def reject(
        self,
        predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        threshold: float,
    ) -> torch.Tensor:
        """Vacuity 超过阈值时判为 Unknown(-1)；等号视为接受。"""

        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold 必须位于 [0,1]。")
        rejected = predictions.clone()
        rejected[uncertainty > threshold] = -1
        return rejected


class MixtureEvidentialPrototypeLayer(nn.Module):
    """每类 M 个子原型的证据层（混合密度）。

    与单原型层的区别只在原型形状与距离聚合方式：每个类维护 M 个子原型，
    样本到类 c 的距离取 ``min_j ||z - mu_{c,j}||``，其余证据/Dirichlet 计算
    与单原型完全一致。这样可以在不改变证据语义的前提下表达多峰分布
    （例如 Benign 的多样子行为）。
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 128,
        num_subprototypes: int = 8,
        evidence_scale: float = 64.0,
        temperature: float = 0.5,
        log_evidence_min: float = -10.0,
    ) -> None:
        super().__init__()
        if num_classes < 1 or embedding_dim < 1:
            raise ValueError("num_classes / embedding_dim 必须为正。")
        if num_subprototypes < 1:
            raise ValueError("num_subprototypes 必须为正。")
        if evidence_scale <= 0 or temperature <= 0:
            raise ValueError("evidence_scale / temperature 必须为正。")
        if log_evidence_min >= 0:
            raise ValueError("log_evidence_min 必须为负。")
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.num_subprototypes = int(num_subprototypes)
        self.log_evidence_min = float(log_evidence_min)
        self.prototypes = nn.Parameter(
            torch.empty(self.num_classes, self.num_subprototypes, self.embedding_dim)
        )
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)
        self.register_buffer("A", torch.tensor(float(evidence_scale)))
        self.register_buffer("tau", torch.tensor(float(temperature)))

    def current_temperature(self) -> torch.Tensor:
        return self.tau

    def normalized_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-8)

    def class_means(self) -> torch.Tensor:
        means = self.normalized_prototypes().mean(dim=1)
        return F.normalize(means, p=2, dim=-1, eps=1e-8)

    def squared_distances(self, embeddings: torch.Tensor) -> torch.Tensor:
        """返回 [B, C, M]，逐元素相减避免 cdist 的相消误差。"""

        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-8)
            mu = self.normalized_prototypes()
            chunks = [
                (z.unsqueeze(1) - mu[:, index, :].unsqueeze(0)).square().sum(dim=-1)
                for index in range(self.num_subprototypes)
            ]
            return torch.stack(chunks, dim=2)

    def forward(self, embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"MixtureEvidentialPrototypeLayer 期望 [B,{self.embedding_dim}]，"
                f"收到 {tuple(embeddings.shape)}。"
            )
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-8)
            sub_distances = self.squared_distances(z)
            distance = sub_distances.min(dim=2).values
            temperature = self.current_temperature().to(device=z.device, dtype=torch.float32).clamp_min(1e-6)
            log_evidence = math.log(float(self.A)) - distance / temperature
            log_evidence = torch.clamp(
                log_evidence, min=self.log_evidence_min, max=math.log(float(self.A))
            )
            evidence = torch.exp(log_evidence)
            alpha = evidence + 1.0
            strength = alpha.sum(dim=-1, keepdim=True)
            probabilities = alpha / strength
            uncertainty = self.num_classes / strength
            predictions = torch.argmax(probabilities, dim=-1)
            assignments = sub_distances.reshape(z.shape[0], -1).argmin(dim=1)
        return {
            "embedding": z,
            "distances": distance,
            "sub_distances": sub_distances,
            "sub_assignments": assignments,
            "evidence": evidence,
            "alpha": alpha,
            "probabilities": probabilities,
            "uncertainty": uncertainty.squeeze(-1),
            "predictions": predictions,
            "normalized_prototypes": self.prototypes.detach(),
        }

    @torch.no_grad()
    def set_prototypes(self, prototypes: torch.Tensor) -> None:
        value = prototypes.to(self.prototypes.device, dtype=self.prototypes.dtype)
        if value.ndim == 2:
            if tuple(value.shape) != (self.num_classes, self.embedding_dim):
                raise ValueError("二维原型形状必须为 [C,D]。")
            value = value.unsqueeze(1).repeat(1, self.num_subprototypes, 1)
        if tuple(value.shape) != (
            self.num_classes,
            self.num_subprototypes,
            self.embedding_dim,
        ):
            raise ValueError(
                f"原型形状必须为 [C,M,D] 或 [C,D]，收到 {tuple(value.shape)}。"
            )
        if not torch.isfinite(value).all():
            raise FloatingPointError("原型包含 NaN/Inf。")
        self.prototypes.copy_(value)

    @torch.no_grad()
    def initialize_from_class_means(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """用类均值初始化；子原型加极小噪声以打破对称。"""

        normalized = F.normalize(embeddings.float(), dim=-1, eps=1e-8)
        labels = labels.long()
        means = []
        for class_index in range(self.num_classes):
            mask = labels == class_index
            if not bool(mask.any()):
                raise ValueError(f"类别 {class_index} 没有样本，无法初始化原型。")
            means.append(F.normalize(normalized[mask].mean(dim=0), dim=-1, eps=1e-8))
        base = torch.stack(means).unsqueeze(1).repeat(1, self.num_subprototypes, 1)
        noise = torch.randn_like(base) * 1e-3
        self.set_prototypes((base + noise).to(self.prototypes.device))


class PGEMiTAProtoNet(nn.Module):
    """唯一主模型：语义分组 + MiTA + 门控融合 + 证据原型。"""

    architecture = MODEL_ARCHITECTURE
    model_name = MODEL_NAME

    def __init__(
        self,
        group_dims: Sequence[int],
        num_classes: int,
        config: ExperimentConfig,
    ) -> None:
        super().__init__()
        self.encoder = SemanticMiTAEncoder(
            group_dims=group_dims,
            embed_dim=config.group_embed_dim,
            latent_dim=config.latent_dim,
            num_heads=config.attention_heads,
            num_landmarks=config.mita_landmarks,
            topk=config.mita_topk,
            dropout=config.dropout,
            allow_missing_groups=config.allow_missing_groups,
        )
        self.prototype_layer = (
            MixtureEvidentialPrototypeLayer(
                num_classes=num_classes,
                embedding_dim=config.latent_dim,
                num_subprototypes=config.num_subprototypes,
                evidence_scale=config.evidence_scale,
                temperature=config.temperature,
                log_evidence_min=config.log_evidence_min,
            )
            if config.prototype_mode == "mixture"
            else EvidentialPrototypeLayer(
                num_classes=num_classes,
                embedding_dim=config.latent_dim,
                evidence_scale=config.evidence_scale,
                temperature=config.temperature,
                log_evidence_min=config.log_evidence_min,
            )
        )

    def forward(
        self, features: torch.Tensor, return_attention: bool = False
    ) -> dict[str, torch.Tensor]:
        encoded = self.encoder(features, return_attention=return_attention)
        evidential = self.prototype_layer(encoded["embedding"])
        result = dict(encoded)
        result.update(evidential)
        result["embedding"] = evidential["embedding"]
        return result

    def unknown_scores(self, outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """唯一未知分数：Vacuity u = K / S。"""

        return outputs["uncertainty"]


def build_model(
    group_dims: Sequence[int], num_classes: int, config: ExperimentConfig
) -> PGEMiTAProtoNet:
    return PGEMiTAProtoNet(group_dims=group_dims, num_classes=num_classes, config=config)


__all__ = [
    "EvidentialPrototypeLayer",
    "GroupSubMLP",
    "MODEL_ARCHITECTURE",
    "MODEL_NAME",
    "PGEMiTAProtoNet",
    "SemanticMiTAEncoder",
    "build_model",
]
