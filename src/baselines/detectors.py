"""Mahalanobis 与 Deep kNN 拒识分数。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf


def _l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return matrix / norms


def build_reference_bank(
    features: np.ndarray,
    labels: np.ndarray,
    row_ids: np.ndarray,
    *,
    max_per_class: int = 15000,
    seed: int = 42,
) -> dict[str, Any]:
    """分层抽取已知训练参考库。"""

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    row_ids = np.asarray(row_ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    per_class_counts: dict[int, int] = {}
    for class_index in sorted(int(v) for v in np.unique(labels)):
        pool = np.flatnonzero(labels == class_index)
        if pool.size <= max_per_class:
            chosen = pool
        else:
            chosen = rng.choice(pool, size=max_per_class, replace=False)
        per_class_counts[class_index] = int(chosen.size)
        indices.extend(chosen.tolist())
    order = np.asarray(indices, dtype=np.int64)
    return {
        "features": features[order],
        "labels": labels[order],
        "row_ids": row_ids[order],
        "per_class_counts": per_class_counts,
        "max_per_class": int(max_per_class),
        "seed": int(seed),
    }


@dataclass
class RawMahalanobisDetector:
    """预处理 71 维特征上的共享收缩协方差马氏距离。"""

    class_means: np.ndarray
    precision: np.ndarray
    num_classes: int

    @classmethod
    def fit(cls, features: np.ndarray, labels: np.ndarray) -> RawMahalanobisDetector:
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        num_classes = int(y.max()) + 1
        means = np.zeros((num_classes, x.shape[1]), dtype=np.float64)
        for class_index in range(num_classes):
            mask = y == class_index
            if not bool(mask.any()):
                raise ValueError(f"训练集缺少类别 {class_index}。")
            means[class_index] = x[mask].mean(axis=0)
        residuals = x - means[y]
        estimator = LedoitWolf(assume_centered=True)
        estimator.fit(residuals)
        precision = estimator.precision_
        return cls(class_means=means, precision=precision, num_classes=num_classes)

    def min_squared_mahalanobis(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(features, dtype=np.float64)
        best_dist = np.full(x.shape[0], np.inf, dtype=np.float64)
        best_class = np.zeros(x.shape[0], dtype=np.int64)
        for class_index in range(self.num_classes):
            delta = x - self.class_means[class_index]
            dist = np.einsum("ni,ij,nj->n", delta, self.precision, delta)
            closer = dist < best_dist
            best_dist = np.where(closer, dist, best_dist)
            best_class = np.where(closer, class_index, best_class)
        return best_dist.astype(np.float64), best_class.astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_means": self.class_means,
            "precision": self.precision,
            "num_classes": self.num_classes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawMahalanobisDetector:
        return cls(
            class_means=np.asarray(payload["class_means"], dtype=np.float64),
            precision=np.asarray(payload["precision"], dtype=np.float64),
            num_classes=int(payload["num_classes"]),
        )


@dataclass
class SharedMahalanobisScorer:
    """倒数第二层表示上的马氏距离。"""

    detector: RawMahalanobisDetector

    @classmethod
    def fit(cls, embeddings: np.ndarray, labels: np.ndarray) -> SharedMahalanobisScorer:
        return cls(detector=RawMahalanobisDetector.fit(embeddings, labels))

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        dist, _ = self.detector.min_squared_mahalanobis(embeddings)
        return dist


@dataclass
class DeepKNNScorer:
    reference_features: np.ndarray
    k: int

    @classmethod
    def from_bank(cls, bank: dict[str, Any], *, k: int = 20) -> DeepKNNScorer:
        normalized = _l2_normalize_rows(np.asarray(bank["features"], dtype=np.float64))
        return cls(reference_features=normalized, k=int(k))

    def score(self, embeddings: np.ndarray, *, query_chunk: int = 4096) -> np.ndarray:
        queries = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float64))
        reference = self.reference_features
        k = min(self.k, reference.shape[0])
        if k < 1:
            raise ValueError("参考库为空，无法计算 kNN。")
        out = np.empty(queries.shape[0], dtype=np.float64)
        for start in range(0, queries.shape[0], query_chunk):
            block = queries[start : start + query_chunk]
            # ||a-b||^2 = 2 - 2 a·b（均已 L2 归一化）
            dots = block @ reference.T
            dist_sq = np.clip(2.0 - 2.0 * dots, 0.0, None)
            dist = np.sqrt(dist_sq)
            partition = np.partition(dist, kth=k - 1, axis=1)
            out[start : start + block.shape[0]] = partition[:, k - 1]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"reference_features": self.reference_features, "k": self.k}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DeepKNNScorer:
        return cls(
            reference_features=np.asarray(payload["reference_features"], dtype=np.float64),
            k=int(payload["k"]),
        )


def score_msp(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    prob = exp / exp.sum(axis=1, keepdims=True)
    return 1.0 - prob.max(axis=1)


def score_maxlogit(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    return -logits.max(axis=1)


def score_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature 必须为正。")
    logits = np.asarray(logits, dtype=np.float64) / temperature
    return -np.logaddexp.reduce(logits, axis=1)


__all__ = [
    "DeepKNNScorer",
    "RawMahalanobisDetector",
    "SharedMahalanobisScorer",
    "build_reference_bank",
    "score_energy",
    "score_maxlogit",
    "score_msp",
]
