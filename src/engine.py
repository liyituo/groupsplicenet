"""训练、阈值校准、开集评测与 checkpoint 管理（唯一主模型）。

流程固定为：
    Stage 1  CE 预训练编码器（临时线性头）
    Stage 2  已知训练集类均值流式初始化原型
    Stage 3  联合训练编码器与证据原型（已知验证 Macro-F1 早停）
    阈值     仅用已知验证集 Vacuity 分位数校准，读取测试集前冻结
    评测     已知分类 / 未知检测 / OSCR / 逐类指标 / 开集混淆矩阵

不包含基线、消融、分数对照或多模型调度。未知类别只进入最终测试。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from config import GROUP_ORDER, ExperimentConfig
from dataset import DatasetError, FeaturePreprocessor, PreparedData, save_json
from eval_metrics import (
    binary_unknown_detection_metrics,
    calibrate_threshold,
    compute_oscr,
    known_classification_metrics,
    openset_confusion_matrix,
    per_class_rejection_report,
    per_unknown_class_metrics,
)
from loss import EvidentialLoss, MixtureEvidentialLoss
from model import MODEL_ARCHITECTURE, MODEL_NAME, PGEMiTAProtoNet
from utils import count_parameters, finite_tensors, seed_everything

CHECKPOINT_VERSION = "pge-mita-checkpoint-v1"


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _amp_dtype(config: ExperimentConfig, device: torch.device) -> torch.dtype | None:
    if not config.amp or device.type != "cuda":
        return None
    if config.amp_dtype == "fp16":
        return torch.float16
    if config.amp_dtype == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _autocast(device: torch.device, dtype: torch.dtype | None):
    return torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=dtype is not None
    )


def _check_outputs(outputs: Mapping[str, torch.Tensor], context: str) -> None:
    required = ("embedding", "probabilities", "predictions")
    checked: dict[str, torch.Tensor] = {}
    for name in required:
        if name not in outputs:
            raise KeyError(f"{context} 输出缺少 {name!r}。")
        checked[f"{context}.{name}"] = outputs[name]
    for name in ("uncertainty", "alpha", "distances"):
        if name in outputs:
            checked[f"{context}.{name}"] = outputs[name]
    finite_tensors(checked)
    if "uncertainty" in outputs:
        if bool(((outputs["uncertainty"] < -1e-7) | (outputs["uncertainty"] > 1 + 1e-7)).any()):
            raise FloatingPointError(f"{context} Vacuity 超出 [0,1]。")
    if "alpha" in outputs and bool((outputs["alpha"] <= 0).any()):
        raise FloatingPointError(f"{context} Dirichlet alpha 非正。")


class _ScalarAverages:
    """在设备上累计标量，每个 epoch 只批量传回 CPU 一次。"""

    def __init__(self) -> None:
        self.totals: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, value: torch.Tensor, weight: int = 1) -> None:
        detached = value.detach().to(dtype=torch.float64)
        if name not in self.totals:
            self.totals[name] = torch.zeros_like(detached)
            self.counts[name] = 0
        self.totals[name].add_(detached * weight)
        self.counts[name] += weight

    def means(self) -> dict[str, float]:
        if not self.totals:
            return {}
        values = torch.stack(list(self.totals.values())).cpu().tolist()
        return {
            name: total / self.counts[name]
            for name, total in zip(self.totals, values)
        }


# ---------------------------------------------------------------------------
# 数据/运行产物
# ---------------------------------------------------------------------------


def save_data_artifacts(prepared: PreparedData, artifact_dir: Path) -> dict[str, str]:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    save_json(prepared.audit, artifact_dir / "data_audit.json")
    save_json(prepared.schema.to_dict(), artifact_dir / "feature_schema.json")
    save_json(prepared.preprocessor.to_dict(), artifact_dir / "preprocessor.json")
    save_json(
        {
            "seed": prepared.config.seed,
            "split_strategy": prepared.config.split_strategy,
            "known_classes": list(prepared.known_classes),
            "unknown_classes": list(prepared.unknown_classes),
            "feature_hash": prepared.schema.feature_hash,
            "unknown_label_id": -1,
            "random_reference": prepared.config.split_strategy == "random",
        },
        artifact_dir / "split_summary.json",
    )
    paths["data_audit"] = str(artifact_dir / "data_audit.json")
    paths["feature_schema"] = str(artifact_dir / "feature_schema.json")
    paths["preprocessor"] = str(artifact_dir / "preprocessor.json")
    paths["split_summary"] = str(artifact_dir / "split_summary.json")

    npz_path = artifact_dir / "split_indices.npz"
    tmp_npz = artifact_dir / "split_indices.tmp.npz"
    arrays: dict[str, np.ndarray] = {
        f"{name}_positions": positions.astype(np.int64)
        for name, positions in prepared.split_positions.items()
    }
    arrays["seed"] = np.asarray([prepared.config.seed], dtype=np.int64)
    np.savez_compressed(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)
    paths["split_indices"] = str(npz_path)
    return paths


def save_manifest_notice(root: Path, enabled: bool) -> None:
    if not enabled:
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / "SYNTHETIC_NOTICE.txt").write_text(
        "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS\n"
        "本目录所有指标来自合成数据，仅验证工程流程，禁止用于论文结果表。\n",
        encoding="utf-8",
    )
    save_json(
        {
            "marker": "SYNTHETIC_SMOKE_TEST",
            "claim": "NOT REAL CICIDS2017 RESULTS",
            "paper_use": "PROHIBITED",
        },
        root / "result_provenance.json",
    )


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def _checkpoint_payload(
    model: PGEMiTAProtoNet,
    data: PreparedData,
    config: ExperimentConfig,
    stage: str,
    epoch: int,
    validation_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "model_name": MODEL_NAME,
        "stage": stage,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "mita_config": {
            "embed_dim": config.group_embed_dim,
            "num_heads": config.attention_heads,
            "num_landmarks": config.mita_landmarks,
            "topk": config.mita_topk,
        },
        "evidence_config": {
            "A": config.evidence_scale,
            "tau": config.temperature,
        },
        "prototype_mode": config.prototype_mode,
        "num_subprototypes": int(config.num_subprototypes),
        "config": config.to_dict(),
        "feature_schema": data.schema.to_dict(),
        "feature_order_hash": data.schema.feature_hash,
        "known_classes": list(data.known_classes),
        "unknown_classes": list(data.unknown_classes),
        "label_mapping": {label: i for i, label in enumerate(data.known_classes)},
        "unknown_label_id": -1,
        "preprocessing": data.preprocessor.to_dict(),
        "preprocessing_feature_names": list(data.preprocessor.feature_names),
        "seed": int(config.seed),
        "data_source": config.data_source,
        "synthetic_notice": (
            "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
            if config.is_synthetic
            else None
        ),
        "validation_metrics": dict(validation_metrics or {}),
    }


def save_checkpoint(
    path: Path,
    model: PGEMiTAProtoNet,
    data: PreparedData,
    config: ExperimentConfig,
    stage: str,
    epoch: int,
    validation_metrics: Mapping[str, Any] | None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _checkpoint_payload(model, data, config, stage, epoch, validation_metrics)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


_LEGACY_KEYS = (
    "encoder.attention.in_proj_weight",
    "encoder.attention.in_proj_bias",
)


def load_checkpoint(
    path: Path,
    model: PGEMiTAProtoNet,
    data: PreparedData,
    *,
    expected_known_classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """加载 checkpoint；对旧 MHA 架构给出明确错误。"""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在：{path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"checkpoint 格式非法：{path}")

    architecture = checkpoint.get("architecture", "")
    state_dict = checkpoint["model_state_dict"]
    if architecture != MODEL_ARCHITECTURE or any(key in state_dict for key in _LEGACY_KEYS):
        raise ValueError(
            "该 checkpoint 来自旧的 MHA 架构（或缺少 architecture 标记），"
            f"与当前 {MODEL_NAME} 的 MiTA 编码器不兼容。"
            "请删除旧权重并重新训练；不支持把 MHA 权重直接载入 MiTA。"
        )

    schema_data = checkpoint.get("feature_schema")
    if not isinstance(schema_data, dict):
        raise ValueError("checkpoint 缺少 feature_schema，拒绝加载。")
    data.schema.assert_compatible(schema_data)

    preprocessing_names = tuple(checkpoint.get("preprocessing_feature_names", ()))
    if preprocessing_names != data.schema.feature_names:
        raise ValueError("checkpoint 预处理特征顺序与当前 Schema 不一致。")
    stored = checkpoint.get("preprocessing")
    if isinstance(stored, Mapping):
        stored_pre = FeaturePreprocessor.from_dict(stored)
        if stored_pre.feature_names != data.preprocessor.feature_names:
            raise ValueError("checkpoint 预处理特征名与当前数据不一致。")
        if not np.array_equal(
            np.asarray(stored_pre.log1p_mask, dtype=bool),
            np.asarray(data.preprocessor.log1p_mask, dtype=bool),
        ):
            raise ValueError("checkpoint log1p 掩码与当前预处理不一致。")
        for name, a, b in (
            ("median", stored_pre.median, data.preprocessor.median),
            ("scaler_mean", stored_pre.scaler_mean, data.preprocessor.scaler_mean),
            ("scaler_scale", stored_pre.scaler_scale, data.preprocessor.scaler_scale),
        ):
            if not np.allclose(
                np.asarray(a, dtype=np.float64),
                np.asarray(b, dtype=np.float64),
                rtol=1e-6,
                atol=1e-8,
                equal_nan=True,
            ):
                raise ValueError(
                    f"checkpoint 预处理参数 {name} 与当前数据不一致；"
                    "禁止用重新拟合的测试集预处理加载模型。"
                )

    expected_known = tuple(expected_known_classes or data.known_classes)
    if tuple(checkpoint.get("known_classes", ())) != expected_known:
        raise ValueError("checkpoint 已知类映射与当前数据不一致。")
    stored_mode = checkpoint.get("prototype_mode", "single")
    if stored_mode != getattr(data.config, "prototype_mode", "single"):
        raise ValueError(
            f"checkpoint 原型模式为 {stored_mode}，当前配置为 "
            f"{getattr(data.config, 'prototype_mode', 'single')}；请使用匹配的配置。"
        )
    if stored_mode == "mixture":
        stored_m = int(checkpoint.get("num_subprototypes", 0))
        if stored_m != int(getattr(data.config, "num_subprototypes", 0)):
            raise ValueError(
                f"checkpoint 子原型数 {stored_m} 与当前配置 "
                f"{getattr(data.config, 'num_subprototypes', 0)} 不一致。"
            )

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise ValueError(
            f"checkpoint 参数与当前模型不兼容（可能是旧架构或不同超参）：{exc}"
        ) from exc
    return checkpoint


# ---------------------------------------------------------------------------
# 输出收集
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_outputs(
    model: PGEMiTAProtoNet,
    loader: Any,
    device: torch.device,
    *,
    with_attention: bool = False,
) -> dict[str, Any]:
    model.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    attention_sum: np.ndarray | None = None
    gate_sum: np.ndarray | None = None
    pool_sum: np.ndarray | None = None
    attention_count = gate_count = pool_count = 0
    present_mask: np.ndarray | None = None
    prototypes: np.ndarray | None = None

    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        outputs = model(features, return_attention=with_attention)
        _check_outputs(outputs, "eval")
        labels.append(targets.numpy().astype(np.int64, copy=False))
        predictions.append(outputs["predictions"].detach().cpu().numpy().astype(np.int64))
        probabilities.append(outputs["probabilities"].detach().float().cpu().numpy())
        uncertainties.append(outputs["uncertainty"].detach().float().cpu().numpy())
        prototypes = outputs["normalized_prototypes"].detach().float().cpu().numpy()
        present_mask = outputs["present_group_mask"].detach().cpu().numpy().astype(bool)
        if with_attention:
            attention = outputs["attention_weights_mean"]
            if attention.numel() > 0:
                arr = attention.detach().float().cpu().numpy()
                attention_sum = arr.sum(axis=0) if attention_sum is None else attention_sum + arr.sum(axis=0)
                attention_count += arr.shape[0]
            gate = outputs["gate_weights"].detach().float().cpu().numpy()
            gate_sum = gate.sum(axis=0) if gate_sum is None else gate_sum + gate.sum(axis=0)
            gate_count += gate.shape[0]
            pool = outputs["pool_weights"].detach().float().cpu().numpy()
            pool_sum = pool.sum(axis=0) if pool_sum is None else pool_sum + pool.sum(axis=0)
            pool_count += pool.shape[0]

    if not labels:
        return {
            "n": 0,
            "labels": np.empty(0, dtype=np.int64),
            "predictions": np.empty(0, dtype=np.int64),
            "probabilities": np.empty((0, 0), dtype=np.float32),
            "uncertainty": np.empty(0, dtype=np.float32),
            "attention_mean": None,
            "gate_mean": None,
            "pool_mean": None,
            "present_group_mask": present_mask,
            "prototypes": prototypes,
        }
    result = {
        "n": int(sum(len(x) for x in labels)),
        "labels": np.concatenate(labels),
        "predictions": np.concatenate(predictions),
        "probabilities": np.concatenate(probabilities, axis=0),
        "uncertainty": np.concatenate(uncertainties),
        "attention_mean": (
            (attention_sum / max(attention_count, 1)).astype(np.float64)
            if attention_sum is not None
            else None
        ),
        "gate_mean": (
            (gate_sum / max(gate_count, 1)).astype(np.float64)
            if gate_sum is not None
            else None
        ),
        "pool_mean": (
            (pool_sum / max(pool_count, 1)).astype(np.float64)
            if pool_sum is not None
            else None
        ),
        "present_group_mask": present_mask,
        "prototypes": prototypes,
    }
    if not np.isfinite(result["uncertainty"]).all():
        raise FloatingPointError("Vacuity 含 NaN/Inf。")
    return result


# ---------------------------------------------------------------------------
# Stage 1：CE 预训练
# ---------------------------------------------------------------------------


@torch.no_grad()
def _stage1_validate(
    encoder: nn.Module, head: nn.Module, loader: Any, device: torch.device, num_classes: int
) -> dict[str, Any]:
    encoder.eval()
    head.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    loss_sum = 0.0
    n = 0
    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        encoded = encoder(features, return_attention=False)
        logits = head(encoded["embedding"])
        loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
        n += targets.numel()
        labels.append(targets.cpu().numpy().astype(np.int64))
        predictions.append(logits.argmax(dim=-1).cpu().numpy().astype(np.int64))
    if n == 0:
        raise DatasetError("Stage 1 验证集为空。")
    y = np.concatenate(labels)
    p = np.concatenate(predictions)
    return {
        "val_loss": loss_sum / n,
        "val_accuracy": float(accuracy_score(y, p)),
        "val_macro_f1": float(
            f1_score(y, p, labels=np.arange(num_classes), average="macro", zero_division=0)
        ),
    }


def _stage1_train(
    model: PGEMiTAProtoNet,
    data: PreparedData,
    loaders: Mapping[str, Any],
    config: ExperimentConfig,
    device: torch.device,
    logger: Any,
    checkpoint_dir: Path,
    class_weights: np.ndarray | None,
) -> tuple[list[dict[str, Any]], int, float]:
    head = nn.Linear(config.latent_dim, data.num_classes).to(device)
    params = list(model.encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=config.scheduler_min_lr,
    )
    amp_dtype = _amp_dtype(config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    weights = (
        torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_f1, best_epoch, bad = -math.inf, 0, 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.stage1_epochs + 1):
        model.encoder.train()
        head.train()
        averages = _ScalarAverages()
        seen = 0
        start = time.perf_counter()
        for features, targets in loaders["train"]:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_dtype):
                encoded = model.encoder(features, return_attention=False)
                loss = criterion(head(encoded["embedding"]), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Stage1 epoch={epoch} 损失非有限。")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            finite_tensors({"stage1_grad_norm": grad_norm})
            averages.add("mean_grad_norm", grad_norm)
            scaler.step(optimizer)
            scaler.update()
            averages.add("train_loss", loss, targets.numel())
            seen += targets.numel()
        if seen == 0:
            raise DatasetError("Stage1 训练集为空。")
        val = _stage1_validate(model.encoder, head, loaders["val"], device, data.num_classes)
        scheduler.step(val["val_macro_f1"])
        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "stage": "stage1",
            "epoch": epoch,
            **averages.means(),
            **val,
            "learning_rate": lr_now,
            "duration_seconds": time.perf_counter() - start,
        }
        history.append(row)
        logger.info(
            "Stage1 %d/%d | loss=%.6f | val_loss=%.6f | acc=%.4f | macroF1=%.4f | grad=%.4f | lr=%.2e",
            epoch,
            config.stage1_epochs,
            row["train_loss"],
            val["val_loss"],
            val["val_accuracy"],
            val["val_macro_f1"],
            row["mean_grad_norm"],
            lr_now,
        )
        save_checkpoint(checkpoint_dir / "stage1_last.pt", model, data, config, "stage1_last", epoch, val)
        if val["val_macro_f1"] > best_f1 + 1e-12:
            best_f1, best_epoch, bad = float(val["val_macro_f1"]), epoch, 0
            save_checkpoint(checkpoint_dir / "stage1_best.pt", model, data, config, "stage1_best", epoch, val)
        else:
            bad += 1
            if bad >= config.stage1_patience:
                logger.info("Stage1 early stopping at epoch %d", epoch)
                break
    logger.info("Stage1 完成：best_epoch=%d, best_macro_f1=%.6f", best_epoch, best_f1)
    return history, best_epoch, best_f1


# ---------------------------------------------------------------------------
# Stage 2：流式类均值原型
# ---------------------------------------------------------------------------


@torch.no_grad()
def initialize_prototypes(
    model: PGEMiTAProtoNet,
    data: PreparedData,
    device: torch.device,
    logger: Any,
) -> dict[str, Any]:
    """分批累计每类嵌入和，避免存储 N×D 完整嵌入。"""

    counts = np.bincount(data.y_train, minlength=data.num_classes)
    if len(counts) != data.num_classes or np.any(counts == 0):
        raise DatasetError("Stage2 已知训练集存在缺失类别。")
    model.encoder.eval()
    sums = torch.zeros(
        data.num_classes,
        model.prototype_layer.embedding_dim,
        dtype=torch.float64,
        device=device,
    )
    for start in range(0, len(data.X_train), data.config.batch_size):
        stop = start + data.config.batch_size
        features = torch.from_numpy(data.X_train[start:stop]).to(device)
        labels = torch.from_numpy(data.y_train[start:stop].astype(np.int64)).to(device)
        encoded = model.encoder(features, return_attention=False)
        embeddings = F.normalize(encoded["embedding"].float(), dim=-1, eps=1e-8)
        finite_tensors({"stage2_embedding": embeddings})
        sums.index_add_(0, labels, embeddings.double())
    mean = sums / torch.as_tensor(counts, dtype=torch.float64, device=device).unsqueeze(-1)
    matrix = F.normalize(mean.float(), dim=-1, eps=1e-8)
    model.prototype_layer.set_prototypes(matrix)
    if getattr(data.config, "prototype_mode", "single") == "mixture":
        # 子原型若完全一致，梯度也完全一致，永远无法分化；初始化时加入极小噪声。
        with torch.no_grad():
            model.prototype_layer.prototypes.add_(
                torch.randn_like(model.prototype_layer.prototypes) * 1e-3
            )
    prototypes = _prototype_class_means(model).float().cpu().numpy()
    pairwise = np.linalg.norm(prototypes[:, None, :] - prototypes[None, :, :], axis=-1)
    np.fill_diagonal(pairwise, np.inf)
    metadata = {
        "fit_source": "known_train_only",
        "num_classes": int(data.num_classes),
        "train_embeddings": int(len(data.X_train)),
        "accumulation": "streaming_float64_class_sums",
        "class_counts": counts.tolist(),
        "min_inter_prototype_distance": float(pairwise.min()),
        "unknown_samples_used": 0,
        "validation_samples_used": 0,
        "test_samples_used": 0,
    }
    logger.info(
        "Stage2 原型初始化完成：embeddings=%d, min_inter_distance=%.6f",
        metadata["train_embeddings"],
        metadata["min_inter_prototype_distance"],
    )
    return metadata


# ---------------------------------------------------------------------------
# Stage 3：联合训练
# ---------------------------------------------------------------------------


@torch.no_grad()
def _build_criterion(config: ExperimentConfig, num_classes: int) -> EvidentialLoss:
    if config.prototype_mode == "mixture":
        return MixtureEvidentialLoss(
            num_classes=num_classes,
            num_subprototypes=config.num_subprototypes,
            lambda_balance=config.lambda_balance,
            lambda_kl=config.lambda_kl,
            lambda_sep=config.lambda_sep,
            lambda_comp=config.lambda_comp,
            kl_anneal_epochs=config.kl_anneal_epochs,
            separation_margin=config.separation_margin,
        )
    return EvidentialLoss(
        num_classes=num_classes,
        lambda_kl=config.lambda_kl,
        lambda_sep=config.lambda_sep,
        lambda_comp=config.lambda_comp,
        kl_anneal_epochs=config.kl_anneal_epochs,
        separation_margin=config.separation_margin,
    )


def _prototype_class_means(model: PGEMiTAProtoNet) -> torch.Tensor:
    with torch.no_grad():
        prototypes = model.prototype_layer.normalized_prototypes().detach()
        if prototypes.ndim == 3:
            prototypes = F.normalize(prototypes.mean(dim=1), p=2, dim=-1, eps=1e-8)
    return prototypes


def _stage3_validate(
    model: PGEMiTAProtoNet,
    loader: Any,
    device: torch.device,
    criterion: EvidentialLoss,
    data: PreparedData,
    epoch_zero_based: int,
    class_weights: np.ndarray | None,
) -> dict[str, Any]:
    model.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    averages = _ScalarAverages()
    weights = (
        torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        targets_device = targets.to(device, non_blocking=True)
        outputs = model(features, return_attention=False)
        _check_outputs(outputs, "stage3_val")
        sample_weights = weights[targets_device] if weights is not None else None
        if isinstance(criterion, MixtureEvidentialLoss):
            components = criterion(
                outputs["alpha"],
                outputs["embedding"],
                targets_device,
                model.prototype_layer.normalized_prototypes(),
                epoch_zero_based,
                sample_weights,
                sub_distances=outputs["sub_distances"],
                sub_assignments=outputs["sub_assignments"],
            )
        else:
            components = criterion(
                outputs["alpha"],
                outputs["embedding"],
                targets_device,
                model.prototype_layer.normalized_prototypes(),
                epoch_zero_based,
                sample_weights,
            )
        for name, value in components.items():
            averages.add(f"val_{name}", value, targets_device.numel())
        averages.add("val_loss", components["loss_total"], targets_device.numel())
        labels.append(targets.numpy().astype(np.int64))
        predictions.append(outputs["predictions"].detach().cpu().numpy().astype(np.int64))
        uncertainties.append(outputs["uncertainty"].detach().float().cpu().numpy())
    if not labels:
        raise DatasetError("Stage3 验证集为空。")
    y = np.concatenate(labels)
    p = np.concatenate(predictions)
    prototypes = _prototype_class_means(model).float().cpu().numpy()
    pairwise = np.linalg.norm(prototypes[:, None, :] - prototypes[None, :, :], axis=-1)
    np.fill_diagonal(pairwise, np.inf)
    return {
        **averages.means(),
        "val_accuracy": float(accuracy_score(y, p)),
        "val_macro_f1": float(
            f1_score(y, p, labels=np.arange(data.num_classes), average="macro", zero_division=0)
        ),
        "val_mean_vacuity": float(np.concatenate(uncertainties).mean()),
        "prototype_min_inter_distance": float(pairwise.min()),
    }


def _stage3_train(
    model: PGEMiTAProtoNet,
    data: PreparedData,
    loaders: Mapping[str, Any],
    config: ExperimentConfig,
    device: torch.device,
    logger: Any,
    checkpoint_dir: Path,
    class_weights: np.ndarray | None,
) -> tuple[list[dict[str, Any]], int, float]:
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=config.scheduler_min_lr,
    )
    amp_dtype = _amp_dtype(config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    criterion = _build_criterion(config, data.num_classes)
    weights = (
        torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    best_f1, best_epoch, bad = -math.inf, 0, 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        averages = _ScalarAverages()
        seen = 0
        start = time.perf_counter()
        for features, targets in loaders["train"]:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_dtype):
                outputs = model(features, return_attention=False)
                _check_outputs(outputs, f"stage3_train_epoch{epoch}")
                sample_weights = weights[targets] if weights is not None else None
                if isinstance(criterion, MixtureEvidentialLoss):
                    components = criterion(
                        outputs["alpha"],
                        outputs["embedding"],
                        targets,
                        model.prototype_layer.normalized_prototypes(),
                        epoch - 1,
                        sample_weights,
                        sub_distances=outputs["sub_distances"],
                        sub_assignments=outputs["sub_assignments"],
                    )
                else:
                    components = criterion(
                        outputs["alpha"],
                        outputs["embedding"],
                        targets,
                        model.prototype_layer.normalized_prototypes(),
                        epoch - 1,
                        sample_weights,
                    )
                loss = components["loss_total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Stage3 epoch={epoch} 损失非有限。")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            finite_tensors({"stage3_grad_norm": grad_norm})
            averages.add("mean_grad_norm", grad_norm)
            scaler.step(optimizer)
            scaler.update()
            for name, value in components.items():
                averages.add(f"train_{name}", value, targets.numel())
            averages.add("train_loss", loss, targets.numel())
            seen += targets.numel()
        if seen == 0:
            raise DatasetError("Stage3 训练集为空。")
        val = _stage3_validate(
            model, loaders["val"], device, criterion, data, epoch - 1, class_weights
        )
        scheduler.step(val["val_macro_f1"])
        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "stage": "stage3",
            "epoch": epoch,
            **averages.means(),
            **val,
            "learning_rate": lr_now,
            "duration_seconds": time.perf_counter() - start,
            "seed": config.seed,
        }
        history.append(row)
        logger.info(
            "Stage3 %d/%d | loss=%.6f | val_loss=%.6f | acc=%.4f | macroF1=%.4f | vacuity=%.5f | grad=%.4f | lr=%.2e",
            epoch,
            config.max_epochs,
            row["train_loss"],
            val["val_loss"],
            val["val_accuracy"],
            val["val_macro_f1"],
            val["val_mean_vacuity"],
            row["mean_grad_norm"],
            lr_now,
        )
        nonfinite = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
        if nonfinite:
            raise FloatingPointError(f"Stage3 epoch={epoch} 参数非有限：{nonfinite[:5]}")
        save_checkpoint(checkpoint_dir / "model_last.pt", model, data, config, "stage3_last", epoch, val)
        min_delta = max(1e-12, float(config.early_stop_min_delta))
        if val["val_macro_f1"] > best_f1 + min_delta:
            best_f1, best_epoch, bad = float(val["val_macro_f1"]), epoch, 0
            save_checkpoint(checkpoint_dir / "model_best.pt", model, data, config, "stage3_best", epoch, val)
        else:
            bad += 1
            if bad >= config.patience:
                logger.info("Stage3 early stopping at epoch %d", epoch)
                break
    logger.info("Stage3 完成：best_epoch=%d, best_macro_f1=%.6f", best_epoch, best_f1)
    return history, best_epoch, best_f1


# ---------------------------------------------------------------------------
# 阈值与评测
# ---------------------------------------------------------------------------


def calibrate_vacuity_threshold(
    val_uncertainty: np.ndarray, config: ExperimentConfig
) -> dict[str, Any]:
    """仅用已知验证集 Vacuity 分位数校准；签名不含任何测试数据。"""

    scores = np.asarray(val_uncertainty, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("阈值校准需要非空已知验证 Vacuity。")
    by_target = {
        str(float(t)): calibrate_threshold(scores, t) for t in config.threshold_targets
    }
    primary = by_target[str(float(config.threshold_target))]
    return {
        "primary_threshold": float(primary["threshold"]),
        "primary_target": float(config.threshold_target),
        "primary_calibration": primary,
        "by_target": by_target,
        "calibration_split": "known_validation_only",
        "unknown_data_used": False,
        "known_test_data_used": False,
        "frozen_before_test": True,
    }


def evaluate_model(
    data: PreparedData,
    config: ExperimentConfig,
    known_out: Mapping[str, Any],
    unknown_out: Mapping[str, Any],
    threshold: float,
) -> dict[str, Any]:
    known_scores = np.asarray(known_out["uncertainty"], dtype=np.float64)
    unknown_scores = np.asarray(unknown_out["uncertainty"], dtype=np.float64)
    known_pred = np.asarray(known_out["predictions"], dtype=np.int64)
    unknown_pred = np.asarray(unknown_out["predictions"], dtype=np.int64)
    known_correct = known_pred == data.y_known_test

    known_metrics = known_classification_metrics(
        data.y_known_test, known_pred, known_scores, threshold, data.num_classes
    )
    detection = binary_unknown_detection_metrics(known_scores, unknown_scores, threshold)
    oscr = compute_oscr(known_scores, known_correct, unknown_scores)
    open_cm = openset_confusion_matrix(
        data.y_known_test, known_pred, known_scores,
        unknown_pred, unknown_scores, threshold, data.num_classes,
    )
    per_known = per_class_rejection_report(
        data.y_known_test, known_correct, known_scores, threshold, data.known_classes
    )
    per_class = known_metrics.get("per_class", {}) if known_metrics.get("available") else {}
    for row in per_known:
        d = per_class.get(row["class_index"], {})
        row.update(
            {
                "precision": d.get("precision"),
                "recall": d.get("recall"),
                "f1": d.get("f1"),
                "evaluable": bool(row["n_samples"] > 0),
            }
        )
    per_unknown = per_unknown_class_metrics(
        data.y_unknown_names.tolist(), unknown_scores, known_scores, threshold
    )
    ordered = []
    by_name = {r["unknown_class"]: r for r in per_unknown}
    for name in data.unknown_classes:
        ordered.append(
            by_name.get(
                name,
                {
                    "unknown_class": name,
                    "n_samples": 0,
                    "unknown_detection_rate": None,
                    "vacuity_mean": None,
                    "vacuity_median": None,
                    "vacuity_q05": None,
                    "vacuity_q25": None,
                    "vacuity_q75": None,
                    "vacuity_q95": None,
                    "available": False,
                    "reason": "unknown_class_has_no_test_samples",
                    "auroc_vs_known": None,
                    "aupr_vs_known": None,
                },
            )
        )
    return {
        "known_metrics": known_metrics,
        "detection": detection,
        "oscr": oscr,
        "openset_confusion": open_cm,
        "per_known_class": per_known,
        "per_unknown_class": ordered,
        "threshold": threshold,
        "known_y": np.asarray(data.y_known_test),
        "known_predictions": known_pred,
        "known_probabilities": np.asarray(known_out["probabilities"]),
        "known_scores": known_scores,
        "unknown_predictions": unknown_pred,
        "unknown_scores": unknown_scores,
        "unknown_names": np.asarray(data.y_unknown_names, dtype=object),
        "prototype_matrix": known_out.get("prototypes"),
        "attention_matrix": known_out.get("attention_mean"),
        "gate_weights": known_out.get("gate_mean"),
        "pool_weights": known_out.get("pool_mean"),
        "present_group_mask": known_out.get("present_group_mask"),
        "group_names": list(GROUP_ORDER),
    }


def metrics_row(
    evaluation: Mapping[str, Any],
    config: ExperimentConfig,
    params: int,
    training_seconds: float,
    latency: Mapping[str, Any],
    stage1_epoch: int,
    stage3_epoch: int,
    feature_hash: str,
    synthetic: bool,
) -> dict[str, Any]:
    known = evaluation["known_metrics"]
    det = evaluation["detection"]
    oscr = evaluation["oscr"]
    return {
        "seed": int(config.seed),
        "data_source": config.data_source,
        "synthetic_smoke_test": bool(synthetic),
        "protocol": config.protocol,
        "split_strategy": config.split_strategy,
        "feature_hash": feature_hash,
        "known_accuracy": known.get("accuracy"),
        "known_macro_precision": known.get("macro_precision"),
        "known_macro_recall": known.get("macro_recall"),
        "known_macro_f1": known.get("macro_f1"),
        "known_weighted_f1": known.get("weighted_f1"),
        "known_correct_acceptance_rate": known.get("known_correct_acceptance_rate"),
        "known_rejection_rate": det.get("known_rejection_rate"),
        "unknown_detection_rate": det.get("unknown_detection_rate"),
        "unknown_auroc": det.get("auroc"),
        "unknown_aupr": det.get("aupr_unknown"),
        "tpr_at_5fpr": det.get("tpr_at_5fpr"),
        "fpr_at_95tpr": det.get("fpr_at_95tpr"),
        "oscr_auc": oscr.get("oscr_auc"),
        "threshold": float(evaluation["threshold"]),
        "parameter_count": int(params),
        "training_seconds": float(training_seconds),
        **dict(latency),
        "stage1_best_epoch": int(stage1_epoch),
        "stage3_best_epoch": int(stage3_epoch),
        "n_known_test": int(evaluation["known_y"].size),
        "n_unknown_test": int(evaluation["unknown_scores"].size),
    }


@torch.no_grad()
def measure_latency(
    model: nn.Module, features: np.ndarray, device: torch.device, batch_size: int
) -> dict[str, Any]:
    if len(features) == 0:
        return {"latency_ms_per_batch": None, "latency_batch_size": 0}
    model.eval()
    actual = min(batch_size, len(features))
    batch = torch.from_numpy(features[:actual]).to(device)
    for _ in range(3):
        model(batch, return_attention=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timings = []
    for _ in range(20):
        start = time.perf_counter()
        model(batch, return_attention=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    return {
        "latency_ms_per_batch": float(np.median(timings)),
        "latency_batch_size": int(actual),
    }


def save_group_attention_analysis(
    evaluation: Mapping[str, Any], path: Path, seed: int
) -> str | None:
    attention = evaluation.get("attention_matrix")
    gate = evaluation.get("gate_weights")
    pool = evaluation.get("pool_weights")
    present = evaluation.get("present_group_mask")
    if attention is None and gate is None and pool is None:
        return None
    arr = np.asarray(attention) if attention is not None else None
    rows = []
    for i, group in enumerate(GROUP_ORDER):
        row = {
            "seed": int(seed),
            "group": group,
            "present_in_schema": bool(present[i]) if present is not None else None,
            "gate_mean": float(gate[i]) if gate is not None else None,
            "pool_weight_mean": float(pool[i]) if pool is not None else None,
            "attention_received_mean": float(arr[:, i].mean()) if arr is not None else None,
            "attention_emitted_mean": float(arr[i, :].mean()) if arr is not None else None,
            "self_attention_mean": float(arr[i, i]) if arr is not None else None,
        }
        if arr is not None:
            row["cross_attention_mean"] = float(np.delete(arr[i, :], i).mean())
        rows.append(row)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


# ---------------------------------------------------------------------------
# 单次运行
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    seed: int
    metrics: dict[str, Any]
    history: pd.DataFrame
    evaluation: dict[str, Any]
    threshold_report: list[dict[str, Any]]
    per_known: list[dict[str, Any]]
    per_unknown: list[dict[str, Any]]
    checkpoint_dir: Path
    figure_dir: Path
    log_file: Path
    predictions_path: Path
    evaluation_path: Path
    figure_paths: dict[str, str] = field(default_factory=dict)


def train_and_evaluate(
    prepared: PreparedData,
    config: ExperimentConfig,
    run_root: Path,
    device: torch.device,
    logger: Any,
    *,
    make_figures: bool = True,
) -> RunResult:
    checkpoint_dir = Path(run_root) / "checkpoints" / f"seed_{config.seed}"
    figure_dir = Path(run_root) / "figures" / f"seed_{config.seed}"
    seed_everything(config.seed, config.deterministic)
    logger.info(
        "模型=%s | seed=%d | data=%s | protocol=%s | split=%s | device=%s | amp=%s",
        MODEL_NAME, config.seed, config.data_source, config.protocol,
        config.split_strategy, device, _amp_dtype(config, device),
    )
    if config.is_synthetic:
        logger.warning("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS")

    model = PGEMiTAProtoNet(
        group_dims=prepared.schema.group_dims, num_classes=prepared.num_classes, config=config
    ).to(device)
    loaders, class_weights = prepared.build_dataloaders(device)
    total_start = time.perf_counter()

    stage1_hist, stage1_epoch, stage1_f1 = _stage1_train(
        model, prepared, loaders, config, device, logger, checkpoint_dir, class_weights
    )
    load_checkpoint(
        checkpoint_dir / "stage1_best.pt", model, prepared,
        expected_known_classes=prepared.known_classes,
    )
    logger.info("已加载 Stage1 最优编码器（epoch=%d, macroF1=%.6f）", stage1_epoch, stage1_f1)

    prototype_meta = initialize_prototypes(model, prepared, device, logger)
    save_checkpoint(checkpoint_dir / "stage2_initialized.pt", model, prepared, config, "stage2_initialized", 0, prototype_meta)
    save_json(prototype_meta, checkpoint_dir / "stage2_prototype_init.json")

    stage3_hist, stage3_epoch, stage3_f1 = _stage3_train(
        model, prepared, loaders, config, device, logger, checkpoint_dir, class_weights
    )
    load_checkpoint(
        checkpoint_dir / "model_best.pt", model, prepared,
        expected_known_classes=prepared.known_classes,
    )
    logger.info("已加载 Stage3 最优模型（epoch=%d, macroF1=%.6f）", stage3_epoch, stage3_f1)
    training_seconds = time.perf_counter() - total_start

    return evaluate_loaded_model(
        model,
        prepared,
        loaders,
        config,
        run_root,
        device,
        logger,
        stage1_epoch=stage1_epoch,
        stage3_epoch=stage3_epoch,
        training_seconds=training_seconds,
        prototype_meta=prototype_meta,
        history_frames=(pd.DataFrame(stage1_hist), pd.DataFrame(stage3_hist)),
        make_figures=make_figures,
        checkpoint_dir=checkpoint_dir,
        figure_dir=figure_dir,
    )


def evaluate_loaded_model(
    model: PGEMiTAProtoNet,
    prepared: PreparedData,
    loaders: Mapping[str, Any],
    config: ExperimentConfig,
    run_root: Path,
    device: torch.device,
    logger: Any,
    *,
    stage1_epoch: int = 0,
    stage3_epoch: int = 0,
    training_seconds: float = 0.0,
    prototype_meta: Mapping[str, Any] | None = None,
    history_frames: Sequence[pd.DataFrame] | None = None,
    make_figures: bool = False,
    checkpoint_dir: Path | None = None,
    figure_dir: Path | None = None,
) -> RunResult:
    """在已知验证集冻结阈值，然后评测已知/未知测试集。

    训练结束后的评测与「仅评测已有 checkpoint」共用本函数，避免两条
    评测路径产生数值差异。阈值只来自已知验证集，且在任何测试集被读取
    之前计算完成。
    """

    meta = dict(prototype_meta or {})
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else (
        Path(run_root) / "checkpoints" / f"seed_{config.seed}"
    )
    figure_dir = Path(figure_dir) if figure_dir is not None else (
        Path(run_root) / "figures" / f"seed_{config.seed}"
    )

    model.eval()
    val_out = collect_outputs(model, loaders["val"], device, with_attention=False)
    calibration = calibrate_vacuity_threshold(val_out["uncertainty"], config)
    threshold = calibration["primary_threshold"]
    save_json(calibration, Path(run_root) / "metrics" / f"seed_{config.seed}_threshold.json")
    logger.info(
        "阈值冻结：target=%.3f threshold=%.8f actual_val_rejection=%.6f",
        config.threshold_target, threshold,
        calibration["primary_calibration"]["actual_known_rejection"],
    )

    known_out = collect_outputs(model, loaders["known_test"], device, with_attention=True)
    unknown_out = collect_outputs(model, loaders["unknown_test"], device, with_attention=True)
    evaluation = evaluate_model(prepared, config, known_out, unknown_out, threshold)

    latency = measure_latency(model, prepared.X_known_test, device, config.batch_size)
    row = metrics_row(
        evaluation, config, count_parameters(model), training_seconds, latency,
        stage1_epoch, stage3_epoch, prepared.schema.feature_hash, config.is_synthetic,
    )
    row["stage2_min_inter_prototype_distance"] = meta.get(
        "min_inter_prototype_distance", float("nan")
    )
    row["threshold_actual_val_rejection"] = calibration["primary_calibration"]["actual_known_rejection"]

    threshold_rows = [
        {
            "threshold_target": float(k),
            "threshold": float(v["threshold"]),
            "calibration_actual_val_rejection": float(v["actual_known_rejection"]),
            "known_test_rejection_rate": float((evaluation["known_scores"] > v["threshold"]).mean()),
            "unknown_detection_rate": float((evaluation["unknown_scores"] > v["threshold"]).mean()),
            "is_primary": abs(float(k) - config.threshold_target) < 1e-12,
            "seed": int(config.seed),
        }
        for k, v in sorted(calibration["by_target"].items(), key=lambda kv: float(kv[0]))
    ]

    history = pd.DataFrame() if history_frames is None else pd.concat(
        [frame for frame in history_frames if not frame.empty], ignore_index=True
    )
    if not history.empty:
        history_path = Path(run_root) / "logs" / f"seed_{config.seed}_history.csv"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(history_path, index=False)

    predictions_path = Path(run_root) / "predictions" / f"seed_{config.seed}.npz"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        predictions_path,
        val_uncertainty=val_out["uncertainty"],
        threshold=np.asarray([threshold]),
        known_y=evaluation["known_y"],
        known_predictions=evaluation["known_predictions"],
        known_uncertainty=evaluation["known_scores"],
        unknown_names=np.asarray(evaluation["unknown_names"], dtype=str),
        unknown_predictions=evaluation["unknown_predictions"],
        unknown_uncertainty=evaluation["unknown_scores"],
    )

    attention_path = save_group_attention_analysis(
        evaluation, Path(run_root) / "metrics" / f"seed_{config.seed}_group_attention.csv", config.seed
    )
    if attention_path:
        row["group_attention_analysis_path"] = attention_path

    evaluation_path = Path(run_root) / "metrics" / f"seed_{config.seed}_evaluation.json"
    save_json(
        {
            "model_name": MODEL_NAME,
            "architecture": MODEL_ARCHITECTURE,
            "metrics": row,
            "evaluation": _serializable(evaluation),
            "threshold_calibration": calibration,
            "prototype_initialization": meta,
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic else None
            ),
        },
        evaluation_path,
    )

    figure_paths: dict[str, str] = {}
    if make_figures and not history.empty:
        from plotting import plot_experiment_figures

        figure_paths = plot_experiment_figures(
            evaluation=evaluation,
            history=history,
            known_classes=prepared.known_classes,
            figure_dir=figure_dir,
            config=config,
            model_name=MODEL_NAME,
        )

    logger.info(
        "评测完成 | macroF1=%s | AUROC=%s | AUPR=%s | OSCR=%s | TPR@5%%FPR=%s",
        row.get("known_macro_f1"), row.get("unknown_auroc"), row.get("unknown_aupr"),
        row.get("oscr_auc"), row.get("tpr_at_5fpr"),
    )
    if config.is_synthetic:
        logger.warning("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS")
    return RunResult(
        seed=config.seed,
        metrics=row,
        history=history,
        evaluation=evaluation,
        threshold_report=threshold_rows,
        per_known=evaluation["per_known_class"],
        per_unknown=evaluation["per_unknown_class"],
        checkpoint_dir=checkpoint_dir,
        figure_dir=figure_dir,
        log_file=Path(run_root) / "logs" / f"seed_{config.seed}.log",
        predictions_path=predictions_path,
        evaluation_path=evaluation_path,
        figure_paths=figure_paths,
    )


def _serializable(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    known = dict(evaluation["known_metrics"])
    known.pop("accepted_predictions", None)
    if "confusion_matrix" in known:
        known["confusion_matrix"] = np.asarray(known["confusion_matrix"]).tolist()
    det = dict(evaluation["detection"])
    det.pop("roc_curve", None)
    oscr = dict(evaluation["oscr"])
    for key in ("fpr", "ccr", "thresholds_acceptance"):
        if key in oscr:
            oscr[key] = np.asarray(oscr[key]).tolist()
    cm = dict(evaluation["openset_confusion"])
    for key in ("matrix", "true_labels", "predicted_labels"):
        if key in cm:
            cm[key] = np.asarray(cm[key]).tolist()
    return {
        "known_metrics": known,
        "detection": det,
        "oscr": oscr,
        "openset_confusion": cm,
        "per_known_class": evaluation["per_known_class"],
        "per_unknown_class": evaluation["per_unknown_class"],
        "threshold": evaluation["threshold"],
    }
