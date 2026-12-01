"""GroupSpliceNet：协议组拼接开集模型。

六组协议特征各自编码，组与组之间没有注意力，换进来的那一组不会被其余组改写。
交叉组的唯一计算是条件预测：用其余组的均值和类别嵌入预测当前组，且不写回 token。

分类使用各组到类原型的距离之和。未知分数也用这个距离：已知验证集为每个类、每个组记录距离的中位数和四分位距，测试时把最近已知类下高于中位数的标准化距离加起来。最大组残差只留作对照。训练时大约四分之一的已知流会换入一个异类语义组，并要求这一组远离宿主类的组原型；这项损失是分类损失的十分之一。
``mixup`` 没有“哪一组被换掉”的监督，``none`` 不加开集损失。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = "GroupSpliceNet"
SPLICE_MODES = ("swap", "mixup", "none")


def group_slices(group_dims: Sequence[int]) -> tuple[slice, ...]:
    slices: list[slice] = []
    start = 0
    for width in group_dims:
        width = int(width)
        if width < 0:
            raise ValueError("语义组宽度不能为负。")
        slices.append(slice(start, start + width))
        start += width
    return tuple(slices)


def present_groups(group_dims: Sequence[int]) -> tuple[int, ...]:
    return tuple(index for index, width in enumerate(group_dims) if int(width) > 0)


def group_context(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """每个组的上下文 = 其余有效组 token 的均值，形状 [B,G,D]。"""

    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须是 [B,G,D]，收到 {tuple(tokens.shape)}。")
    valid = valid_mask.to(device=tokens.device, dtype=tokens.dtype).reshape(-1)
    if valid.numel() != tokens.shape[1]:
        raise ValueError("valid_mask 长度必须等于语义组数。")
    filled = tokens * valid.view(1, -1, 1)
    total = filled.sum(dim=1, keepdim=True)
    others = (valid.sum() - valid).clamp_min(1.0).view(1, -1, 1)
    return (total - filled) / others


def column_group_ids(group_dims: Sequence[int], device: torch.device) -> torch.Tensor:
    """每个特征列所属的语义组编号。空组不占列。"""

    parts = []
    for index, width in enumerate(group_dims):
        width = int(width)
        if width > 0:
            parts.append(torch.full((width,), index, dtype=torch.long, device=device))
    if not parts:
        raise ValueError("没有可用的特征列。")
    return torch.cat(parts)


def different_class_partners(
    labels: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """为每个样本抽一个不同类的伙伴。batch 里只有一个类时返回自身下标。"""

    if labels.ndim != 1:
        raise ValueError("labels 必须是一维。")
    if labels.device.type != "cpu":
        if generator is not None:
            raise ValueError("CUDA 上的伙伴抽样使用当前设备的随机流，不接受 CPU generator。")
        return _partners_from_labels(labels.detach().long(), generator=None)
    if generator is not None and generator.device.type != "cpu":
        raise ValueError("伙伴抽样的 generator 必须在 CPU 上。")
    y = labels.detach().to(dtype=torch.long)
    n = int(y.numel())
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=labels.device)
    if bool((y < 0).any()):
        raise ValueError("labels 不能为负。")
    classes, counts = torch.unique(y, return_counts=True)
    if int(classes.numel()) < 2:
        return torch.arange(n, device=labels.device)
    class_count = int(y.max().item()) + 1
    count_full = torch.zeros(class_count, dtype=torch.long)
    count_full[classes] = counts
    order = torch.argsort(y, stable=True)
    start = torch.zeros(class_count, dtype=torch.long)
    start[classes] = torch.cumsum(counts, dim=0) - counts
    probabilities = count_full.to(dtype=torch.float32).unsqueeze(0).repeat(n, 1)
    probabilities[torch.arange(n), y] = 0.0
    partner_class = torch.multinomial(
        probabilities, num_samples=1, replacement=True, generator=generator
    ).squeeze(1)
    rank = torch.randint(0, 2**31 - 1, (n,), generator=generator)
    rank = rank % count_full[partner_class].clamp_min(1)
    partners = order[start[partner_class] + rank]
    return partners.to(device=labels.device)


def _partners_from_labels(
    y: torch.Tensor, generator: torch.Generator | None
) -> torch.Tensor:
    """y 已在目标设备上。只对最多几十个类的计数做一次同步。"""

    n = int(y.numel())
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=y.device)
    classes, counts = torch.unique(y, return_counts=True)
    if int(classes.numel()) < 2:
        return torch.arange(n, device=y.device)
    class_count = int(classes[-1].item()) + 1
    count_full = torch.zeros(class_count, dtype=torch.long, device=y.device)
    count_full[classes] = counts
    order = torch.argsort(y, stable=True)
    start = torch.zeros(class_count, dtype=torch.long, device=y.device)
    start[classes] = torch.cumsum(counts, dim=0) - counts
    probabilities = count_full.to(dtype=torch.float32).unsqueeze(0).expand(n, -1).clone()
    probabilities[torch.arange(n, device=y.device), y] = 0.0
    partner_class = torch.multinomial(
        probabilities, num_samples=1, replacement=True, generator=generator
    ).squeeze(1)
    rank = torch.randint(0, 2**31 - 1, (n,), device=y.device, generator=generator)
    rank = rank % count_full[partner_class].clamp_min(1)
    return order[start[partner_class] + rank]


def splice_batch(
    features: torch.Tensor,
    labels: torch.Tensor,
    group_dims: Sequence[int],
    mode: str = "swap",
    generator: torch.Generator | None = None,
    mixup_lambda: float = 0.5,
    splice_rate: float = 1.0,
) -> dict[str, torch.Tensor]:
    """构造开集训练样本。伙伴一律来自不同类。"""

    if mode not in SPLICE_MODES:
        raise ValueError(f"splice mode 必须是 {SPLICE_MODES} 之一，收到 {mode}。")
    if features.ndim != 2:
        raise ValueError(f"features 必须是 [B,D]，收到 {tuple(features.shape)}。")
    if labels.shape != (features.shape[0],):
        raise ValueError("labels 必须与 features 的 batch 对齐。")
    width = sum(int(v) for v in group_dims)
    if features.shape[1] != width:
        raise ValueError(f"特征宽度应为 {width}，收到 {features.shape[1]}。")
    if not math.isfinite(mixup_lambda) or not 0.0 < mixup_lambda < 1.0:
        raise ValueError("mixup_lambda 必须位于 (0,1)。")

    present = present_groups(group_dims)
    if len(present) < 2:
        raise ValueError("组拼接至少需要两个非空语义组。")
    if not 0.0 < splice_rate <= 1.0:
        raise ValueError("splice_rate 必须位于 (0,1]。")
    partners = different_class_partners(labels, generator)
    partner_labels = labels[partners]
    open_mask = partner_labels != labels
    if splice_rate < 1.0:
        if generator is not None and features.device.type == "cpu":
            draw = torch.rand(open_mask.shape[0], generator=generator)
        else:
            draw = torch.rand(open_mask.shape[0], device=features.device)
        open_mask = open_mask & (draw < splice_rate)
    swapped = torch.full((features.shape[0],), -1, dtype=torch.long, device=features.device)
    if mode == "none":
        open_mask = torch.zeros_like(open_mask)
        spliced = features
    elif mode == "swap":
        rand_kwargs = {"device": features.device}
        if generator is not None and features.device.type == "cpu":
            rand_kwargs = {"generator": generator}
        slices = group_slices(group_dims)
        present_index = torch.tensor(present, dtype=torch.long, device=features.device)
        for index in range(int(features.shape[0])):
            if not bool(open_mask[index].item()):
                continue
            partner = int(partners[index].item())
            order = torch.randperm(len(present), **rand_kwargs)
            chosen = -1
            for pick in order:
                group = int(present[int(pick)])
                if not torch.equal(features[index, slices[group]], features[partner, slices[group]]):
                    chosen = group
                    break
            if chosen < 0:
                open_mask[index] = False
            else:
                swapped[index] = chosen
        columns = column_group_ids(group_dims, features.device)
        replace = open_mask.unsqueeze(1) & (columns.unsqueeze(0) == swapped.unsqueeze(1))
        spliced = torch.where(replace, features[partners], features)
    else:
        mixed = (1.0 - mixup_lambda) * features + mixup_lambda * features[partners]
        spliced = torch.where(open_mask.unsqueeze(1), mixed, features)
    return {
        "features": spliced,
        "open_mask": open_mask,
        "swapped_group": swapped,
        "partner_index": partners,
        "partner_label": partner_labels,
    }


def class_assignment(
    tokens: torch.Tensor,
    prototypes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """用有效组的平方距离之和指定最近已知类。无效组不参与。"""

    if tokens.ndim != 3 or prototypes.ndim != 3:
        raise ValueError("tokens 与 prototypes 必须分别是 [B,G,D] 和 [C,G,D]。")
    if tokens.shape[1:] != prototypes.shape[1:]:
        raise ValueError("tokens 与 prototypes 的组数或维度不一致。")
    valid = valid_mask.to(device=tokens.device).bool().reshape(-1)
    if int(valid.sum().item()) < 1:
        raise ValueError("至少需要一个有效语义组才能分类。")
    z = F.normalize(tokens.float(), dim=-1, eps=1e-8)
    mu = F.normalize(prototypes.float(), dim=-1, eps=1e-8)
    distances = (z.unsqueeze(1) - mu.unsqueeze(0)).square().sum(dim=-1)
    distances = distances.masked_fill(~valid.view(1, 1, -1), 0.0)
    logits = -distances.sum(dim=-1)
    predictions = torch.argmax(logits, dim=-1)
    index = torch.arange(z.shape[0], device=z.device)
    assigned = distances[index, predictions]
    return {
        "tokens": z,
        "logits": logits,
        "predictions": predictions,
        "prototype_distances": distances,
        "max_prototype_distance": assigned.max(dim=-1).values,
        "sum_prototype_distance": assigned.sum(dim=-1),
    }


def residual_from_prediction(
    tokens: torch.Tensor,
    group_prediction: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """未知分数 = 有效组里最大的条件残差。"""

    if tokens.shape != group_prediction.shape:
        raise ValueError("组预测与 tokens 的形状必须相同。")
    valid = valid_mask.to(device=tokens.device).bool().reshape(-1)
    if int(valid.sum().item()) < 1:
        raise ValueError("残差至少需要一个有效语义组。")
    z = F.normalize(tokens.float(), dim=-1, eps=1e-8)
    pred = F.normalize(group_prediction.float(), dim=-1, eps=1e-8)
    residual = (z - pred).square().sum(dim=-1)
    masked = residual.masked_fill(~valid.view(1, -1), float("-inf"))
    score, surprising = masked.max(dim=-1)
    if not torch.isfinite(score).all():
        raise FloatingPointError("组残差分数出现非有限值。")
    return {
        "group_residual": residual.masked_fill(~valid.view(1, -1), 0.0),
        "unknown_score": score,
        "surprising_group": surprising,
    }


def squared_distance_to_class(
    tokens: torch.Tensor,
    prototypes: torch.Tensor,
    class_index: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """每个组到指定类原型的平方距离，形状 [B,G]。无效组为 0。"""

    if tokens.ndim != 3 or prototypes.ndim != 3:
        raise ValueError("tokens 与 prototypes 必须分别是 [B,G,D] 和 [C,G,D]。")
    if class_index.shape != (tokens.shape[0],):
        raise ValueError("class_index 必须与 batch 对齐。")
    valid = valid_mask.to(device=tokens.device).bool().view(1, -1)
    z = F.normalize(tokens.float(), dim=-1, eps=1e-8)
    mu = F.normalize(prototypes.float(), dim=-1, eps=1e-8)
    chosen = mu[class_index.long()]
    distances = (z - chosen).square().sum(dim=-1)
    return distances.masked_fill(~valid, 0.0)


def standardized_residual_sum(
    residuals: torch.Tensor,
    class_index: torch.Tensor,
    median: torch.Tensor,
    scale: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """按指定类的组内中位数和四分位距标准化，只累加高于中位数的部分。"""

    if residuals.ndim != 2:
        raise ValueError("residuals 必须是 [B,G]。")
    if class_index.shape != (residuals.shape[0],):
        raise ValueError("class_index 必须与 batch 对齐。")
    center = median.to(device=residuals.device, dtype=torch.float32)[class_index.long()]
    width = scale.to(device=residuals.device, dtype=torch.float32)[class_index.long()].clamp_min(1e-3)
    standardized = (residuals.float() - center) / width
    valid = valid_mask.to(device=residuals.device).bool().view(1, -1)
    standardized = standardized.masked_fill(~valid, 0.0)
    return standardized.clamp_min(0.0).sum(dim=-1)


def assign_and_score(
    tokens: torch.Tensor,
    prototypes: torch.Tensor,
    group_prediction: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    assigned = class_assignment(tokens, prototypes, valid_mask)
    assigned.update(residual_from_prediction(assigned["tokens"], group_prediction, valid_mask))
    return assigned


class GroupTower(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class IndependentGroupEncoder(nn.Module):
    """改变某一组的输入不会影响其他组的 token。"""

    def __init__(
        self, group_dims: Sequence[int], embed_dim: int = 64, dropout: float = 0.1
    ) -> None:
        super().__init__()
        dims = tuple(int(v) for v in group_dims)
        if len(present_groups(dims)) < 2:
            raise ValueError("至少需要两个非空语义组。")
        if embed_dim < 1:
            raise ValueError("embed_dim 必须为正。")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout 必须位于 [0,1)。")
        self.group_dims = dims
        self.embed_dim = int(embed_dim)
        self.towers = nn.ModuleList(
            [GroupTower(dim, embed_dim, dropout) if dim > 0 else nn.Identity() for dim in dims]
        )
        self.register_buffer(
            "valid_mask", torch.tensor([dim > 0 for dim in dims], dtype=torch.bool), persistent=True
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f"编码器期望 [B,D]，收到 {tuple(features.shape)}。")
        expected = sum(self.group_dims)
        if features.shape[1] != expected:
            raise ValueError(f"特征宽度应为 {expected}，收到 {features.shape[1]}。")
        tokens = features.new_zeros((features.shape[0], len(self.group_dims), self.embed_dim))
        offset = 0
        for index, (dim, tower) in enumerate(zip(self.group_dims, self.towers)):
            if dim <= 0:
                continue
            tokens[:, index] = tower(features[:, offset : offset + dim])
            offset += dim
        if offset != expected:
            raise RuntimeError("语义组切片与特征宽度不一致。")
        return F.normalize(tokens, dim=-1, eps=1e-8)


class GroupConditionalPredictor(nn.Module):
    """上下文权重初始化为 0，类别通路初始化为单位阵。预测不改写 token。"""

    def __init__(self, num_groups: int, num_classes: int, embed_dim: int) -> None:
        super().__init__()
        if num_groups < 2 or num_classes < 1 or embed_dim < 1:
            raise ValueError("预测器至少需要两组、一个类和正的嵌入维度。")
        self.num_groups = int(num_groups)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.class_embed = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.normal_(self.class_embed, mean=0.0, std=0.2)
        self.context_map = nn.Parameter(torch.zeros(num_groups, embed_dim, embed_dim))
        self.class_map = nn.Parameter(torch.zeros(num_groups, embed_dim, embed_dim))
        self.bias = nn.Parameter(torch.zeros(num_groups, embed_dim))
        with torch.no_grad():
            for group in range(num_groups):
                self.class_map[group].copy_(torch.eye(embed_dim))

    def forward(
        self, tokens: torch.Tensor, class_index: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[1] != self.num_groups:
            raise ValueError(f"预测器期望 [B,{self.num_groups},D] 的 tokens。")
        if class_index.shape != (tokens.shape[0],):
            raise ValueError("class_index 必须与 batch 对齐。")
        context = group_context(tokens, valid_mask)
        embed = self.class_embed[class_index.long()]
        from_context = torch.einsum("bgd,gde->bge", context, self.context_map)
        from_class = torch.einsum("bd,gde->bge", embed, self.class_map)
        return F.normalize(from_context + from_class + self.bias.unsqueeze(0), dim=-1, eps=1e-8)

    def context_weight_rms(self) -> torch.Tensor:
        return self.context_map.detach().float().square().mean().sqrt()


class GroupSpliceNet(nn.Module):
    model_name = MODEL_NAME

    def __init__(
        self,
        group_dims: Sequence[int],
        num_classes: int,
        embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("开集模型至少需要两个已知类。")
        self.group_dims = tuple(int(v) for v in group_dims)
        self.num_classes = int(num_classes)
        self.encoder = IndependentGroupEncoder(self.group_dims, embed_dim, dropout)
        self.predictor = GroupConditionalPredictor(
            num_groups=len(self.group_dims), num_classes=num_classes, embed_dim=embed_dim
        )
        prototypes = torch.empty(num_classes, len(self.group_dims), embed_dim)
        nn.init.normal_(prototypes, mean=0.0, std=0.02)
        self.prototypes = nn.Parameter(prototypes)
        groups = len(self.group_dims)
        self.register_buffer("unknown_threshold", torch.tensor(float("inf")))
        self.register_buffer("threshold_sum_raw", torch.tensor(float("inf")))
        self.register_buffer("threshold_max_proto", torch.tensor(float("inf")))
        self.register_buffer("threshold_max_residual", torch.tensor(float("inf")))
        self.register_buffer("residual_median", torch.zeros(num_classes, groups))
        self.register_buffer("residual_scale", torch.ones(num_classes, groups))
        self.register_buffer("scales_fitted", torch.tensor(False))
        self.calibration_counts: dict[int, int] = {}

    @property
    def valid_mask(self) -> torch.Tensor:
        return self.encoder.valid_mask

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        return self.encoder(features)

    def score_tokens(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            assigned = class_assignment(tokens, self.prototypes, self.valid_mask)
            index = torch.arange(assigned["predictions"].shape[0], device=assigned["predictions"].device)
            group_distance = assigned["prototype_distances"][index, assigned["predictions"]]
            assigned["assigned_group_distance"] = group_distance
            assigned["sum_prototype_distance"] = group_distance.sum(dim=-1)
            assigned["max_prototype_distance"] = group_distance.max(dim=-1).values
            if bool(self.scales_fitted.item()):
                assigned["standardized_prototype_distance"] = standardized_residual_sum(
                    group_distance,
                    assigned["predictions"],
                    self.residual_median,
                    self.residual_scale,
                    self.valid_mask,
                )
            else:
                assigned["standardized_prototype_distance"] = assigned["sum_prototype_distance"]
            assigned["unknown_score"] = assigned["standardized_prototype_distance"]
            prediction = self.predictor(
                assigned["tokens"], assigned["predictions"], self.valid_mask
            )
            residual = residual_from_prediction(assigned["tokens"], prediction, self.valid_mask)
            assigned["group_residual"] = residual["group_residual"]
            assigned["max_group_residual"] = residual["unknown_score"]
            assigned["surprising_group"] = residual["surprising_group"]
            return assigned

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.score_tokens(self.encode(features))

    def unknown_scores(self, outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return outputs["unknown_score"]

    def reject(
        self,
        predictions: torch.Tensor,
        scores: torch.Tensor,
        threshold: float | None = None,
    ) -> torch.Tensor:
        """分数严格大于阈值时判为 Unknown(-1)。"""

        device = self.unknown_threshold.device
        predictions = predictions.to(device)
        scores = scores.to(device=device, dtype=torch.float32)
        if threshold is None:
            limit = self.unknown_threshold
        else:
            if not math.isfinite(float(threshold)):
                raise ValueError("threshold 必须是有限数。")
            limit = torch.tensor(float(threshold), device=device, dtype=scores.dtype)
        rejected = predictions.clone()
        rejected[scores > limit] = -1
        return rejected

    def context_weight_rms(self) -> torch.Tensor:
        return self.predictor.context_weight_rms()

    @torch.no_grad()
    def set_threshold(self, scores: torch.Tensor, quantile: float, buffer_name: str = "unknown_threshold") -> float:
        if scores.ndim != 1 or scores.numel() < 1:
            raise ValueError("校准分数必须是非空一维张量。")
        if not 0.0 <= quantile < 1.0:
            raise ValueError("quantile 必须位于 [0,1)。")
        if not torch.isfinite(scores).all():
            raise FloatingPointError("校准分数含 NaN/Inf。")
        ordered = scores.detach().float().cpu().sort().values
        count = int(ordered.numel())
        index = int(math.ceil(quantile * count)) - 1
        index = max(0, min(index, count - 1))
        value = float(ordered[index].item())
        buffer = getattr(self, buffer_name, None)
        if buffer is None:
            raise ValueError(f"未知阈值 buffer：{buffer_name}")
        buffer.fill_(value)
        return value

    @torch.no_grad()
    def fit_residual_scale(
        self,
        residuals: torch.Tensor,
        labels: torch.Tensor,
        min_scale: float = 1e-3,
    ) -> None:
        """用已知验证集的真实类别拟合每组原型距离的中位数和四分位距。"""

        residuals = residuals.detach().float().cpu()
        labels = labels.detach().long().cpu()
        if residuals.ndim != 2 or residuals.shape[1] != self.residual_median.shape[1]:
            raise ValueError("残差形状必须是 [N,G]，且 G 与模型组数一致。")
        if labels.shape != (residuals.shape[0],):
            raise ValueError("拟合尺度时 labels 必须与残差对齐。")
        if min_scale <= 0:
            raise ValueError("min_scale 必须为正。")
        min_support = 8
        median = torch.zeros_like(self.residual_median.cpu())
        scale = torch.ones_like(self.residual_scale.cpu())
        iqr = torch.zeros_like(median)
        counts: dict[int, int] = {}
        quantiles = torch.tensor([0.25, 0.50, 0.75])
        valid = self.valid_mask.detach().cpu().bool()
        for class_index in range(self.num_classes):
            selected = residuals[labels == class_index]
            counts[class_index] = int(selected.shape[0])
            if selected.shape[0] < min_support:
                raise ValueError(
                    f"校准类 {class_index} 样本不足：{selected.shape[0]} < {min_support}"
                )
            summary = torch.quantile(selected, quantiles, dim=0)
            median[class_index] = summary[1]
            iqr[class_index] = summary[2] - summary[0]
        for group in range(int(valid.numel())):
            if not bool(valid[group]):
                continue
            cross = iqr[:, group].median()
            floor = torch.maximum(iqr[:, group], torch.tensor(min_scale))
            scale[:, group] = torch.maximum(floor, 0.1 * cross)
        if not torch.isfinite(median).all() or not torch.isfinite(scale).all():
            raise FloatingPointError("校准中位数或尺度出现非有限值。")
        self.calibration_counts = counts
        self.residual_median.copy_(median.to(self.residual_median.device))
        self.residual_scale.copy_(scale.to(self.residual_scale.device))
        self.scales_fitted.fill_(True)

    @torch.no_grad()
    def initialize_prototypes(self, tokens: torch.Tensor, labels: torch.Tensor) -> None:
        if tokens.ndim != 3 or tokens.shape[1:] != self.prototypes.shape[1:]:
            raise ValueError("初始化 tokens 与原型形状不兼容。")
        labels = labels.long()
        if labels.shape != (tokens.shape[0],):
            raise ValueError("初始化 labels 与 tokens 不对齐。")
        normalized = F.normalize(tokens.float(), dim=-1, eps=1e-8)
        means = []
        for class_index in range(self.num_classes):
            selected = normalized[labels == class_index]
            if selected.numel() == 0:
                raise ValueError(f"类别 {class_index} 没有样本，无法初始化组原型。")
            means.append(F.normalize(selected.mean(dim=0), dim=-1, eps=1e-8))
        stacked = torch.stack(means, dim=0).to(device=self.prototypes.device, dtype=self.prototypes.dtype)
        self.prototypes.copy_(stacked)


def separation_loss(
    prototypes: torch.Tensor, valid_mask: torch.Tensor, margin: float
) -> torch.Tensor:
    if margin < 0:
        raise ValueError("原型间隔不能为负。")
    mu = F.normalize(prototypes.float(), dim=-1, eps=1e-8)
    dist2 = (mu[:, None, :, :] - mu[None, :, :, :]).square().sum(dim=-1)
    valid = valid_mask.to(device=mu.device).bool()
    dist2 = dist2.masked_fill(~valid.view(1, 1, -1), 0.0)
    mean_dist2 = dist2.sum(dim=-1) / valid.sum().clamp_min(1)
    dist = mean_dist2.clamp_min(1e-12).sqrt()
    eye = torch.eye(mu.shape[0], dtype=torch.bool, device=mu.device)
    if not bool((~eye).any()):
        return mu.sum() * 0.0
    return F.relu(margin - dist[~eye]).square().mean()


class GroupSpliceLoss(nn.Module):
    """已知类分类、组紧致、原型间隔、条件拟合，以及拼接样本的残差间隔。"""

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_compact: float = 0.1,
        lambda_sep: float = 0.05,
        lambda_fit: float = 0.0,
        lambda_surprise: float = 0.1,
        residual_margin: float = 0.5,
        separation_margin: float = 1.0,
        mixup_lambda: float = 0.5,
        splice_rate: float = 0.25,
    ) -> None:
        super().__init__()
        weights = {
            "lambda_cls": lambda_cls,
            "lambda_compact": lambda_compact,
            "lambda_sep": lambda_sep,
            "lambda_fit": lambda_fit,
            "lambda_surprise": lambda_surprise,
        }
        for name, value in weights.items():
            if value < 0:
                raise ValueError(f"{name} 不能为负。")
            setattr(self, name, float(value))
        if residual_margin < 0 or separation_margin < 0:
            raise ValueError("margin 不能为负。")
        if not 0.0 < splice_rate <= 1.0:
            raise ValueError("splice_rate 必须位于 (0,1]。")
        self.residual_margin = float(residual_margin)
        self.separation_margin = float(separation_margin)
        self.mixup_lambda = float(mixup_lambda)
        self.splice_rate = float(splice_rate)

    def forward(
        self,
        model: GroupSpliceNet,
        features: torch.Tensor,
        labels: torch.Tensor,
        mode: str = "swap",
        class_weight: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if mode not in SPLICE_MODES:
            raise ValueError(f"mode 必须是 {SPLICE_MODES} 之一。")
        labels = labels.long()
        if labels.shape != (features.shape[0],):
            raise ValueError("labels 必须与 features 对齐。")
        if bool((labels < 0).any()) or bool((labels >= model.num_classes).any()):
            raise ValueError("labels 超出已知类范围。拼接损失不能使用未知类标签。")
        weight = None
        if class_weight is not None:
            weight = class_weight.detach().to(device=features.device, dtype=torch.float32)
            if weight.shape != (model.num_classes,):
                raise ValueError("class_weight 长度必须等于已知类数。")
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self._forward_impl(model, features.float(), labels, mode, weight, generator)

    def _forward_impl(
        self,
        model: GroupSpliceNet,
        features: torch.Tensor,
        labels: torch.Tensor,
        mode: str,
        class_weight: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        tokens = model.encode(features)
        assigned = class_assignment(tokens, model.prototypes, model.valid_mask)
        valid = model.valid_mask.to(device=features.device)
        true_distance = assigned["prototype_distances"][torch.arange(labels.shape[0], device=features.device), labels]
        per_compact = true_distance.sum(dim=-1) / valid.sum().clamp_min(1).to(true_distance.dtype)
        loss_cls = F.cross_entropy(assigned["logits"], labels, weight=class_weight)
        if class_weight is None:
            loss_compact = per_compact.mean()
        else:
            sample_weight = class_weight[labels]
            loss_compact = (per_compact * sample_weight).sum() / sample_weight.sum().clamp_min(1e-12)
        loss_sep = separation_loss(model.prototypes, valid, self.separation_margin)
        loss_fit = features.sum() * 0.0
        if self.lambda_fit > 0:
            loss_fit = self._fit_loss(model, tokens, labels, class_weight)
        if self.lambda_surprise > 0 and mode == "swap":
            loss_surprise, open_fraction = self._surprise_loss(
                model, features, labels, tokens, mode, generator
            )
        else:
            loss_surprise = tokens.sum() * 0.0
            open_fraction = features.new_zeros(())
        terms = []
        if self.lambda_cls > 0:
            terms.append(self.lambda_cls * loss_cls)
        if self.lambda_compact > 0:
            terms.append(self.lambda_compact * loss_compact)
        if self.lambda_sep > 0:
            terms.append(self.lambda_sep * loss_sep)
        if self.lambda_fit > 0:
            terms.append(self.lambda_fit * loss_fit)
        if self.lambda_surprise > 0 and mode != "none":
            terms.append(self.lambda_surprise * loss_surprise)
        if not terms:
            raise ValueError("至少需要一项非零损失。")
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return {
            "loss": total,
            "loss_cls": loss_cls.detach(),
            "loss_compact": loss_compact.detach(),
            "loss_sep": loss_sep.detach(),
            "loss_fit": loss_fit.detach(),
            "loss_surprise": loss_surprise.detach(),
            "open_fraction": open_fraction.detach(),
            "context_weight_rms": model.context_weight_rms(),
        }

    def _fit_loss(
        self,
        model: GroupSpliceNet,
        tokens: torch.Tensor,
        labels: torch.Tensor,
        class_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """只更新预测器。token 从计算图断开，避免编码器被拉向预测。"""

        prediction = model.predictor(tokens.detach(), labels, model.valid_mask)
        per_group = (prediction - tokens.detach()).square().sum(dim=-1)
        per_sample = per_group[:, model.valid_mask].mean(dim=-1)
        if class_weight is None:
            return per_sample.mean()
        sample_weight = class_weight[labels]
        return (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(1e-12)

    def _surprise_loss(
        self,
        model: GroupSpliceNet,
        features: torch.Tensor,
        labels: torch.Tensor,
        tokens: torch.Tensor,
        mode: str,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """被换掉的那一组应比原流离宿主类组原型更远。原型断开，只推动编码器。"""

        info = splice_batch(
            features,
            labels,
            model.group_dims,
            mode=mode,
            generator=generator,
            mixup_lambda=self.mixup_lambda,
            splice_rate=self.splice_rate,
        )
        open_mask = info["open_mask"]
        fraction = open_mask.float().mean()
        # Preserve a valid autograd graph for a single-class batch, where no
        # different-class partner is available.
        zero = tokens.sum() * 0.0
        if mode == "none":
            return zero, fraction
        if mode != "swap" or not bool(open_mask.any()):
            return zero, fraction
        swapped = info["swapped_group"]
        partners = info["partner_index"]
        batch = torch.arange(labels.shape[0], device=features.device)
        group = swapped.clamp_min(0)
        # Classification and scoring use normalized prototypes.  Use the same
        # geometry here while keeping prototypes outside this loss's graph.
        mu = F.normalize(model.prototypes.detach().float(), dim=-1, eps=1e-8)
        mu_yg = mu[labels, group, :]
        z_partner = tokens[partners]
        z_jg = z_partner[batch, group, :]
        z_host_g = tokens[batch, group, :]
        d_swap = (z_jg - mu_yg).square().sum(dim=-1)
        d_host = (z_host_g - mu_yg).square().sum(dim=-1)
        with torch.no_grad():
            target = torch.minimum(
                torch.tensor(4.0, device=features.device, dtype=d_host.dtype),
                d_host + self.residual_margin,
            )
        return F.softplus(target - d_swap)[open_mask].mean(), fraction


__all__ = [
    "MODEL_NAME",
    "SPLICE_MODES",
    "GroupConditionalPredictor",
    "GroupSpliceLoss",
    "GroupSpliceNet",
    "IndependentGroupEncoder",
    "assign_and_score",
    "class_assignment",
    "different_class_partners",
    "group_context",
    "group_slices",
    "residual_from_prediction",
    "splice_batch",
]
