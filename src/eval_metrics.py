"""开集入侵检测评测指标。

约定
----
- 开集二分类：known_label=0，unknown_label=1；未知分数越高越可能为未知。
- 所有 AUROC/AUPR/OSCR 使用连续分数或按并列分数整组处理，不使用标签调阈值。
- 缺失评价类别时返回 ``available=False`` 与原因，绝不填充 0 或 1 冒充结果。
- OSCR 是独立的 Open-Set Classification Rate 积分，不是对已知类 AUROC 的别名。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def _finite_scores(scores: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    if array.size == 0:
        return array
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 包含 NaN/Inf。")
    return array


def calibrate_threshold(
    known_validation_scores: Sequence[float],
    target_known_rejection: float = 0.05,
) -> dict[str, Any]:
    """仅用已知验证分数校准拒判阈值。

    未知分数越高越可能未知。取 ``quantile(1 - target)``，因此分数严格大于
    阈值时拒判。由于并列分数，实际已知拒判率可能与目标略有差异，报告实际值。
    本函数签名不接收未知标签/分数，结构上避免阈值泄漏。
    """

    scores = _finite_scores(known_validation_scores, "known_validation_scores")
    if scores.size == 0:
        raise ValueError("阈值校准需要非空的已知验证分数。")
    if not (0.0 < target_known_rejection < 1.0):
        raise ValueError("target_known_rejection 必须位于 (0,1)。")
    threshold = float(np.quantile(scores, 1.0 - target_known_rejection, method="linear"))
    rejected = scores > threshold
    equal_count = int(np.sum(np.isclose(scores, threshold, rtol=0.0, atol=0.0)))
    return {
        "threshold": threshold,
        "target_known_rejection": float(target_known_rejection),
        "actual_known_rejection": float(rejected.mean()),
        "calibration_samples": int(scores.size),
        "scores_equal_to_threshold": equal_count,
        "quantile": 1.0 - target_known_rejection,
        "calibration_split": "known_validation_only",
        "unknown_data_used": False,
    }


def known_classification_metrics(
    y_true: Sequence[int],
    predictions: Sequence[int],
    known_scores: Sequence[float],
    threshold: float,
    num_classes: int,
) -> dict[str, Any]:
    """已知测试集的闭集分类与拒判后正确接受率。"""

    y_true_array = np.asarray(list(y_true), dtype=np.int64).reshape(-1)
    pred_array = np.asarray(list(predictions), dtype=np.int64).reshape(-1)
    scores = _finite_scores(known_scores, "known_scores")
    if y_true_array.size == 0:
        return {
            "available": False,
            "reason": "known_test_is_empty",
            "num_test_samples": 0,
        }
    if not (y_true_array.shape == pred_array.shape == scores.shape):
        raise ValueError("y_true、predictions、known_scores 长度必须一致。")
    if np.any(y_true_array < 0) or np.any(y_true_array >= num_classes):
        raise ValueError("已知测试标签越界。")
    if np.any(pred_array < 0) or np.any(pred_array >= num_classes):
        raise ValueError("已知测试预测标签越界。")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold 必须位于 [0,1]。")

    labels = np.arange(num_classes, dtype=np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_array,
        pred_array,
        labels=labels,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_array,
        pred_array,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true_array,
        pred_array,
        labels=labels,
        average="weighted",
        zero_division=0,
    )[2]
    cm = confusion_matrix(y_true_array, pred_array, labels=labels)
    accepted = scores <= threshold
    correct = pred_array == y_true_array
    accepted_and_correct = accepted & correct
    accepted_count = int(accepted.sum())

    return {
        "available": True,
        "num_test_samples": int(y_true_array.size),
        "accuracy": float(accuracy_score(y_true_array, pred_array)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            int(index): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in labels
        },
        "classes_without_test_support": [
            int(index) for index in labels if int(support[index]) == 0
        ],
        "confusion_matrix": cm.astype(np.int64),
        "rejection_applied": True,
        "known_acceptance_rate": float(accepted.mean()),
        "known_rejection_rate_test": float(1.0 - accepted.mean()),
        # 题设定义：正确分类且被接受的样本 / 已知测试样本总数。
        "known_correct_acceptance_rate": float(accepted_and_correct.mean()),
        "accepted_accuracy": (
            float(correct[accepted].mean()) if accepted_count > 0 else None
        ),
        "accepted_predictions": np.where(accepted, pred_array, -1),
    }


def binary_unknown_detection_metrics(
    known_scores: Sequence[float],
    unknown_scores: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """使用连续分数评价 Known(0) vs Unknown(1) 检测。"""

    known = _finite_scores(known_scores, "known_scores")
    unknown = _finite_scores(unknown_scores, "unknown_scores")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold 必须位于 [0,1]。")
    if known.size == 0 or unknown.size == 0:
        missing = []
        if known.size == 0:
            missing.append("known_test_empty")
        if unknown.size == 0:
            missing.append("unknown_test_empty")
        return {
            "available": False,
            "reason": ";".join(missing),
            "n_known": int(known.size),
            "n_unknown": int(unknown.size),
            "known_rejection_rate": float((known > threshold).mean()) if known.size else None,
            "unknown_detection_rate": (
                float((unknown > threshold).mean()) if unknown.size else None
            ),
        }

    y_true = np.concatenate([np.zeros(known.size, dtype=np.int8), np.ones(unknown.size, dtype=np.int8)])
    scores = np.concatenate([known, unknown])
    # drop_intermediate=False 保留全部经验 ROC 工作点，保证 TPR@5%FPR 与
    # FPR@95%TPR 取到的是真实经验曲线上的极值，而不是被抽稀后的近似点。
    fpr, tpr, roc_thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    auroc = float(roc_auc_score(y_true, scores))
    aupr_unknown = float(average_precision_score(y_true, scores))

    valid_fpr = fpr <= 0.05
    if not bool(valid_fpr.any()):
        tpr_at_5fpr = None
        achieved_fpr = None
    else:
        indices = np.flatnonzero(valid_fpr)
        best_index = indices[np.argmax(tpr[indices])]
        tpr_at_5fpr = float(tpr[best_index])
        achieved_fpr = float(fpr[best_index])

    valid_tpr = tpr >= 0.95
    if not bool(valid_tpr.any()):
        fpr_at_95tpr = None
        achieved_tpr = None
    else:
        indices = np.flatnonzero(valid_tpr)
        best_index = indices[np.argmin(fpr[indices])]
        fpr_at_95tpr = float(fpr[best_index])
        achieved_tpr = float(tpr[best_index])

    return {
        "available": True,
        "n_known": int(known.size),
        "n_unknown": int(unknown.size),
        "auroc": auroc,
        "aupr_unknown": aupr_unknown,
        "tpr_at_5fpr": tpr_at_5fpr,
        "tpr_at_5fpr_achieved_fpr": achieved_fpr,
        "fpr_at_95tpr": fpr_at_95tpr,
        "fpr_at_95tpr_achieved_tpr": achieved_tpr,
        "known_rejection_rate": float((known > threshold).mean()),
        "unknown_detection_rate": float((unknown > threshold).mean()),
        "operating_threshold": float(threshold),
        "score_direction": "higher_is_more_unknown",
        "roc_curve": {"fpr": fpr, "tpr": tpr, "thresholds": roc_thresholds},
    }


def compute_oscr(
    known_scores: Sequence[float],
    known_correct: Sequence[bool],
    unknown_scores: Sequence[float],
) -> dict[str, Any]:
    """计算 Open-Set Classification Rate 曲线与梯形积分 OSCR-AUC。

    acceptance_score = 1 - unknown_score，分数越高越倾向接受为已知。
    在阈值 t 接受 acceptance_score >= t 的样本：
      CCR(t) = 正确分类且被接受的已知样本 / 已知样本总数
      FPR(t) = 被接受的未知样本 / 未知样本总数

    相同分数的样本严格整组加入/移出，避免利用同分样本的任意排序。
    曲线端点 (0,0) 与 (1, known_accuracy) 显式包含。
    """

    known = _finite_scores(known_scores, "known_scores")
    unknown = _finite_scores(unknown_scores, "unknown_scores")
    correct = np.asarray(list(known_correct), dtype=bool).reshape(-1)
    if known.size == 0 or unknown.size == 0:
        return {
            "available": False,
            "reason": "known_or_unknown_test_empty",
            "n_known": int(known.size),
            "n_unknown": int(unknown.size),
        }
    if correct.size != known.size:
        raise ValueError("known_correct 长度必须等于 known_scores。")
    if min(known.min(), unknown.min()) < -1e-12 or max(known.max(), unknown.max()) > 1.0 + 1e-12:
        # 该检查针对 Vacuity；其他分数统一通过 acceptance=1-score 定义，超出
        # [0,1] 说明调用方误用了 OSCR。
        raise ValueError("OSCR 要求未知分数位于 [0,1]（Vacuity/MSP 类分数）。")

    acceptance_known = 1.0 - known
    acceptance_unknown = 1.0 - unknown
    unique_scores = np.unique(np.concatenate([acceptance_known, acceptance_unknown]))
    # +inf：全部拒绝；-inf：全部接受。加入每个唯一 acceptance score 以覆盖所有
    # 可实现的离散工作点。同分样本借助 >= 一次性全部处理。
    thresholds = np.concatenate(
        [np.array([np.inf]), unique_scores[::-1], np.array([-np.inf])]
    )
    ccr_values: list[float] = []
    fpr_values: list[float] = []
    for threshold in thresholds:
        accepted_known = acceptance_known >= threshold
        accepted_unknown = acceptance_unknown >= threshold
        ccr = float(np.sum(accepted_known & correct) / known.size)
        fpr = float(np.mean(accepted_unknown))
        ccr_values.append(ccr)
        fpr_values.append(fpr)

    fpr_array = np.asarray(fpr_values, dtype=np.float64)
    ccr_array = np.asarray(ccr_values, dtype=np.float64)
    # 同一 FPR 的垂直段宽度为 0；保留该 FPR 下的最大 CCR，积分结果不变。
    # FPR/CCR 在阈值下降时均单调不减，因此可先排序再按分组取最大值。
    order = np.argsort(fpr_array, kind="stable")
    fpr_sorted = fpr_array[order]
    ccr_sorted = ccr_array[order]
    unique_fpr, first_indices = np.unique(fpr_sorted, return_index=True)
    ccr_envelope = np.maximum.reduceat(ccr_sorted, first_indices)
    # 曲线端点的数值保护。
    if unique_fpr[0] != 0.0 or unique_fpr[-1] != 1.0:
        raise RuntimeError("OSCR 曲线未覆盖 FPR=0 与 FPR=1 端点。")
    auc = float(
        np.sum(
            (unique_fpr[1:] - unique_fpr[:-1])
            * (ccr_envelope[1:] + ccr_envelope[:-1])
            * 0.5
        )
    )
    if not np.isfinite(auc):
        raise FloatingPointError("OSCR-AUC 非有限。")
    auc = float(min(max(auc, 0.0), 1.0))
    return {
        "available": True,
        "oscr_auc": auc,
        "fpr": unique_fpr,
        "ccr": ccr_envelope,
        "thresholds_acceptance": thresholds,
        "known_accuracy": float(correct.mean()),
        "n_known": int(known.size),
        "n_unknown": int(unknown.size),
        "integration": "trapezoidal_over_sorted_fpr",
        "tie_handling": "whole_score_groups",
    }


def per_unknown_class_metrics(
    unknown_class_names: Sequence[str],
    unknown_scores: Sequence[float],
    known_scores: Sequence[float],
    threshold: float,
) -> list[dict[str, Any]]:
    """逐未知攻击类别报告样本量、检出率、AUROC/AUPR 与 Vacuity 分布。"""

    unknowns = _finite_scores(unknown_scores, "unknown_scores")
    known = _finite_scores(known_scores, "known_scores")
    names = list(unknown_class_names)
    if len(names) != unknowns.size:
        raise ValueError("unknown_class_names 与 unknown_scores 长度不一致。")
    if not names:
        return []
    unique_names = list(dict.fromkeys(names))
    rows: list[dict[str, Any]] = []
    for class_name in unique_names:
        mask = np.asarray([name == class_name for name in names], dtype=bool)
        class_scores = unknowns[mask]
        row: dict[str, Any] = {
            "unknown_class": class_name,
            "n_samples": int(class_scores.size),
            "unknown_detection_rate": (
                float((class_scores > threshold).mean()) if class_scores.size else None
            ),
            "vacuity_mean": float(class_scores.mean()) if class_scores.size else None,
            "vacuity_median": float(np.median(class_scores)) if class_scores.size else None,
            "vacuity_q05": float(np.quantile(class_scores, 0.05)) if class_scores.size else None,
            "vacuity_q25": float(np.quantile(class_scores, 0.25)) if class_scores.size else None,
            "vacuity_q75": float(np.quantile(class_scores, 0.75)) if class_scores.size else None,
            "vacuity_q95": float(np.quantile(class_scores, 0.95)) if class_scores.size else None,
            "available": bool(class_scores.size > 0 and known.size > 0),
        }
        if class_scores.size == 0:
            row["reason"] = "unknown_class_has_no_test_samples"
            row["auroc_vs_known"] = None
            row["aupr_vs_known"] = None
        elif known.size == 0:
            row["reason"] = "known_test_empty"
            row["auroc_vs_known"] = None
            row["aupr_vs_known"] = None
        else:
            y_true = np.concatenate(
                [np.zeros(known.size, dtype=np.int8), np.ones(class_scores.size, dtype=np.int8)]
            )
            y_scores = np.concatenate([known, class_scores])
            row["auroc_vs_known"] = float(roc_auc_score(y_true, y_scores))
            row["aupr_vs_known"] = float(average_precision_score(y_true, y_scores))
        rows.append(row)
    return rows


def openset_confusion_matrix(
    known_true_labels: Sequence[int],
    known_predictions: Sequence[int],
    known_scores: Sequence[float],
    unknown_predictions: Sequence[int],
    unknown_scores: Sequence[float],
    threshold: float,
    num_classes: int,
) -> dict[str, Any]:
    """构造 K+1 类混淆矩阵；Unknown 在第 K 个索引。"""

    y_known = np.asarray(list(known_true_labels), dtype=np.int64).reshape(-1)
    pred_known = np.asarray(list(known_predictions), dtype=np.int64).reshape(-1)
    scores_known = _finite_scores(known_scores, "known_scores")
    pred_unknown = np.asarray(list(unknown_predictions), dtype=np.int64).reshape(-1)
    scores_unknown = _finite_scores(unknown_scores, "unknown_scores")
    if y_known.size != pred_known.size or y_known.size != scores_known.size:
        raise ValueError("已知测试数组长度不一致。")
    if pred_unknown.size != scores_unknown.size:
        raise ValueError("未知预测与分数长度不一致。")
    if y_known.size == 0 and pred_unknown.size == 0:
        return {
            "available": False,
            "reason": "known_and_unknown_test_empty",
        }
    if np.any(y_known < 0) or np.any(y_known >= num_classes):
        raise ValueError("已知真实标签越界。")
    if np.any(pred_known < 0) or np.any(pred_known >= num_classes):
        raise ValueError("已知预测标签越界。")
    if np.any(pred_unknown < 0) or np.any(pred_unknown >= num_classes):
        raise ValueError("未知样本的闭集预测标签越界。")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold 必须位于 [0,1]。")

    unknown_index = int(num_classes)
    known_output = np.where(scores_known > threshold, unknown_index, pred_known)
    unknown_output = np.where(scores_unknown > threshold, unknown_index, pred_unknown)
    true_labels = np.concatenate(
        [y_known, np.full(pred_unknown.size, unknown_index, dtype=np.int64)]
    )
    predicted_labels = np.concatenate([known_output, unknown_output])
    labels = np.arange(num_classes + 1, dtype=np.int64)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    return {
        "available": True,
        "matrix": matrix.astype(np.int64),
        "labels": list(labels),
        "unknown_index": unknown_index,
        "true_labels": true_labels,
        "predicted_labels": predicted_labels,
        "n_known": int(y_known.size),
        "n_unknown": int(pred_unknown.size),
    }


def per_class_rejection_report(
    known_true_labels: Sequence[int],
    known_correct: Sequence[bool],
    known_scores: Sequence[float],
    threshold: float,
    class_names: Sequence[str],
) -> list[dict[str, Any]]:
    """逐已知类报告拒判率与正确接受率，避免只给总体结果。"""

    y_true = np.asarray(list(known_true_labels), dtype=np.int64).reshape(-1)
    correct = np.asarray(list(known_correct), dtype=bool).reshape(-1)
    scores = _finite_scores(known_scores, "known_scores")
    if not (y_true.size == correct.size == scores.size):
        raise ValueError("逐类拒判报告输入长度不一致。")
    names = list(class_names)
    if y_true.size and int(y_true.max()) >= len(names):
        raise ValueError("class_names 数量不足以覆盖已知类别。")
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        mask = y_true == index
        support = int(mask.sum())
        rows.append(
            {
                "known_class": name,
                "class_index": index,
                "n_samples": support,
                "known_rejection_rate": (
                    float((scores[mask] > threshold).mean()) if support else None
                ),
                "known_correct_acceptance_rate": (
                    float((correct[mask] & (scores[mask] <= threshold)).mean())
                    if support
                    else None
                ),
                "vacuity_mean": float(scores[mask].mean()) if support else None,
                "evaluable": bool(support > 0),
            }
        )
    return rows


def metric_available(value: Any) -> bool:
    """区分真正的 0 与不可计算 None。"""

    return value is not None


__all__ = [
    "binary_unknown_detection_metrics",
    "calibrate_threshold",
    "compute_oscr",
    "known_classification_metrics",
    "metric_available",
    "openset_confusion_matrix",
    "per_class_rejection_report",
    "per_unknown_class_metrics",
]
