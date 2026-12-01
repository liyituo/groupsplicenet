"""MiTA 注意力的一维、纯 PyTorch 实现。

MiTA = Mixture-of-Top-k Attention：用少量 landmark 压缩全局 KV，同时为每个
landmark 选取可复用的 Top-k 原始 KV 作为专家，每个 query 路由到一个专家，
最后对「共享压缩 KV logits + 路由专家原始 KV logits」做**一次**统一 softmax。

本实现面向表格语义 token（长度等于语义组数，通常为 6），使用掩码感知的一维
pooling 构造 landmark，不引入图像网格、CLS token 或 flash-attn 依赖。

论文：Mixture-of-Top-k Attention: Efficient Attention via Scalable Fast
Weights (arXiv:2602.01219)。此处为独立的一维适配实现，不是官方融合内核。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MiTAAttention(nn.Module):
    """共享压缩 KV + 每个 query 路由到一个可复用 Top-k 专家。

    参数
    ----
    embed_dim / num_heads : 与标准多头注意力一致的维度设置。
    num_landmarks : landmark 数（全局压缩 KV 的条数）。
    topk : 每个 landmark 选择的原始 KV 数。
    dropout : 注意力权重 dropout。

    说明
    ----
    - 缺失组（key_padding_mask=True）不参与 landmark 汇聚、KV 检索与最终池化。
    - Top-k 超过实际有效 token 数时，多余槽位被屏蔽（权重为 0），不报错。
    - 全部 token 缺失时抛错，避免全 -inf softmax 产生 NaN。
    - landmark 汇聚与安全除法在 FP32 下完成，避免 FP16 空 bin 下溢。
    - 默认不返回完整注意力矩阵；need_weights=True 时才计算，供诊断/绘图。
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_landmarks: int = 2,
        topk: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim < 1 or num_heads < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim 必须为正且能被正整数 num_heads 整除。")
        if num_landmarks < 1:
            raise ValueError("num_landmarks 必须为正。")
        if topk < 1:
            raise ValueError("topk 必须为正；MiTA 不支持关闭专家分支。")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout 必须位于 [0,1)。")

        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.num_landmarks = int(num_landmarks)
        self.topk = int(topk)
        self.dropout = float(dropout)

        # 与多头注意力相同数量的 QKV / 输出投影参数。
        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError(f"MiTAAttention 期望 [B,N,{self.embed_dim}]，收到 {tuple(x.shape)}。")
        batch, length, _ = x.shape
        if length < 1:
            raise ValueError("MiTAAttention 至少需要一个 token。")
        if self.num_landmarks > length:
            raise ValueError(
                f"num_landmarks={self.num_landmarks} 超过 token 数 {length}。"
            )

        if key_padding_mask is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=x.device)
        else:
            if key_padding_mask.shape != (batch, length) or key_padding_mask.dtype != torch.bool:
                raise ValueError("key_padding_mask 必须是 [B,N] 布尔张量。")
            valid = ~key_padding_mask
        if not bool(valid.any(dim=-1).all()):
            raise ValueError("MiTAAttention 检测到存在全部 token 缺失的样本。")

        q, k, v = (
            self.qkv(x)
            .reshape(batch, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scale = self.head_dim ** -0.5

        # ---- landmark：掩码感知的一维 pooling（FP32） ----
        # 对 (值 * 掩码) 与掩码分别做自适应均值池化，再相除得到每个 bin 的
        # 掩码均值；这等价于 sum(x)/count(x)，空 bin 由 clamp 保护。
        mask_f = valid[:, None, :, None].to(torch.float32)  # [B,1,N,1]
        value_f = q.float() * mask_f  # [B,H,N,D]
        value_f = value_f.permute(0, 1, 3, 2).reshape(batch * self.num_heads, self.head_dim, length)
        mask_expand = (
            valid[:, None, :]
            .to(torch.float32)
            .expand(batch, self.num_heads, length)
            .reshape(batch * self.num_heads, 1, length)
        )
        pooled_value = F.adaptive_avg_pool1d(value_f, self.num_landmarks)
        pooled_mask = F.adaptive_avg_pool1d(mask_expand, self.num_landmarks)
        landmarks = (pooled_value / pooled_mask.clamp_min(1e-8)).reshape(
            batch, self.num_heads, self.head_dim, self.num_landmarks
        ).transpose(-1, -2).to(q.dtype)
        landmark_valid = (pooled_mask > 0).reshape(
            batch, self.num_heads, self.num_landmarks
        )

        # ---- 共享压缩 KV：每个 landmark 查询全部有效 KV ----
        probe_logits = (landmarks @ k.transpose(-1, -2)) * scale
        probe_logits = probe_logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        compression = torch.softmax(probe_logits.float(), dim=-1).to(v.dtype)
        compressed_values = compression @ v

        shared_logits = (q @ landmarks.transpose(-1, -2)) * scale
        shared_logits = shared_logits.masked_fill(
            ~landmark_valid[:, :, None, :], -torch.inf
        )

        # ---- 可复用 Top-k 专家 ----
        k_eff = min(self.topk, length)
        expert_indices = probe_logits.topk(k_eff, dim=-1, sorted=False).indices
        assignments = shared_logits.argmax(dim=-1)  # [B,H,N] 每个 query 路由一个 landmark
        selected_indices = expert_indices.gather(
            2, assignments.unsqueeze(-1).expand(-1, -1, -1, k_eff)
        )
        batch_idx = torch.arange(batch, device=x.device)[:, None, None, None]
        head_idx = torch.arange(self.num_heads, device=x.device)[None, :, None, None]
        local_keys = k[batch_idx, head_idx, selected_indices]
        local_values = v[batch_idx, head_idx, selected_indices]
        valid_expanded = valid[:, None, :].expand(batch, self.num_heads, length)
        selected_valid = torch.gather(
            valid_expanded.reshape(batch * self.num_heads, length),
            1,
            selected_indices.reshape(batch * self.num_heads, length * k_eff),
        ).reshape(batch, self.num_heads, length, k_eff)
        local_logits = (q.unsqueeze(-2) * local_keys).sum(dim=-1) * scale
        local_logits = local_logits.masked_fill(~selected_valid, -torch.inf)

        # ---- 两个分支拼接后统一 softmax（不分别归一化再相加） ----
        logits = torch.cat((shared_logits, local_logits), dim=-1)
        if not bool(torch.isfinite(logits).any(dim=-1).all()):
            raise FloatingPointError("MiTA 注意力出现全 -inf 行，softmax 将产生 NaN。")
        weights = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        weights = F.dropout(weights, p=self.dropout, training=self.training)

        shared_weights = weights[..., : self.num_landmarks]
        context = shared_weights @ compressed_values
        context = context + (
            weights[..., self.num_landmarks :].unsqueeze(-1) * local_values
        ).sum(dim=-2)
        output = self.out_proj(
            context.transpose(1, 2).reshape(batch, length, self.embed_dim)
        )

        effective = None
        if need_weights:
            # 把相对 landmark 的共享权重展开回原始 token，并叠加路由专家的
            # 原始 KV 权重，得到可解释的描述性混合矩阵（[B,H,N,N]）。
            effective = shared_weights @ compression
            effective = effective.scatter_add(-1, selected_indices, weights[..., self.num_landmarks :])
        return output, effective


__all__ = ["MiTAAttention"]
