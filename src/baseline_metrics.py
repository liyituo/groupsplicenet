"""开集基线评测：连续拒识分数与任意实数阈值。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def _finite_scores(scores: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    if array.size == 0:
        return array
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 包含 NaN/Inf。")
    return array


def apply_rejection(
    predictions: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """分数严格大于阈值时拒识；相等时保留闭集预测。"""

    pred = np.asarray(predictions, dtype=np.int64).reshape(-1)
    values = _finite_scores(scores, "scores")
    if pred.shape != values.shape:
        raise ValueError("predictions 与 scores 长度不一致。")
    if not np.isfinite(threshold):
        raise ValueError("threshold 必须为有限实数。")
    out = pred.copy()
    out[values > threshold] = -1
    return out


def binary_unknown_detection_metrics_continuous(
    known_scores: Sequence[float],
    unknown_scores: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    known = _finite_scores(known_scores, "known_scores")
    unknown = _finite_scores(unknown_scores, "unknown_scores")
    if not np.isfinite(threshold):
        raise ValueError("threshold 必须为有限实数。")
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
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)
    return {
        "available": True,
        "n_known": int(known.size),
        "n_unknown": int(unknown.size),
        "auroc": float(roc_auc_score(y_true, scores)),
        "aupr_unknown": float(average_precision_score(y_true, scores)),
        "known_rejection_rate": float((known > threshold).mean()),
        "unknown_detection_rate": float((unknown > threshold).mean()),
        "operating_threshold": float(threshold),
        "score_direction": "higher_is_more_unknown",
        "roc_curve": {"fpr": fpr, "tpr": tpr},
    }


def known_macro_f1_with_rejection(
    y_true: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    num_classes: int,
) -> dict[str, float]:
    rejected = apply_rejection(predictions, scores, threshold)
    mask = rejected != -1
    pre = float(
        f1_score(
            y_true,
            predictions,
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0,
        )
    )
    if not bool(mask.any()):
        post = 0.0
    else:
        post = float(
            f1_score(
                y_true[mask],
                rejected[mask],
                labels=np.arange(num_classes),
                average="macro",
                zero_division=0,
            )
        )
    return {
        "macro_f1_pre_rejection": pre,
        "macro_f1_post_rejection": post,
        "known_rejection_rate": float((rejected == -1).mean()),
        "accuracy_pre_rejection": float(accuracy_score(y_true, predictions)),
    }


def per_unknown_class_metrics_continuous(
    unknown_class_names: Sequence[str],
    unknown_scores: Sequence[float],
    known_scores: Sequence[float],
    threshold: float,
) -> list[dict[str, Any]]:
    unknowns = _finite_scores(unknown_scores, "unknown_scores")
    known = _finite_scores(known_scores, "known_scores")
    names = list(unknown_class_names)
    if len(names) != unknowns.size:
        raise ValueError("unknown_class_names 与 unknown_scores 长度不一致。")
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
            "score_mean": float(class_scores.mean()) if class_scores.size else None,
            "score_median": float(np.median(class_scores)) if class_scores.size else None,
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


def macro_auroc_from_per_class(rows: list[dict[str, Any]]) -> float | None:
    values = [row["auroc_vs_known"] for row in rows if row.get("auroc_vs_known") is not None]
    if not values:
        return None
    return float(np.mean(values))


__all__ = [
    "apply_rejection",
    "binary_unknown_detection_metrics_continuous",
    "known_macro_f1_with_rejection",
    "macro_auroc_from_per_class",
    "per_unknown_class_metrics_continuous",
]
