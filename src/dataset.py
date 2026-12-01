"""CIC-IDS2017 数据加载、清洗、防泄漏划分与预处理。

关键数据顺序
------------
原始 CSV 审计 → 标签/列名规范化 → 数值异常审计 → 重复与冲突检查并去重
→ 已知/未知类别隔离 → 已知数据 Group-aware Split → 仅用已知训练集拟合
缺失值、log1p 与标准化 → DataLoader。

未知攻击类别不会进入训练或验证 DataLoader、Scaler 拟合、原型初始化、
早停、阈值校准或任何模型选择流程。MachineLearningCSV 通常不含会话 ID 或
时间戳，此时使用“来源文件 + 连续记录块”作为明确的代理分组，绝不会静默
退化为普通随机分层切分。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    DATASET_LABELS,
    CANONICAL_FEATURES,
    EXCLUDED_IDENTIFIER_FIELDS,
    FEATURE_LOOKUP,
    FEATURE_TO_GROUP,
    GROUP_FEATURES,
    GROUP_ORDER,
    ExperimentConfig,
    canonicalize_label,
    normalize_feature_name,
)
from utils import save_json


class DatasetError(RuntimeError):
    """数据读入、清洗或划分失败。"""


class DataLeakageError(AssertionError):
    """防泄漏断言失败；真实实验必须终止。"""


class ProtocolUnavailableError(RuntimeError):
    """当前数据元数据无法执行指定开集/划分协议。"""


# ---------------------------------------------------------------------------
# 特征 Schema 与 checkpoint 兼容性
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSchema:
    """稳定的输入特征顺序与六组维度。"""

    feature_names: tuple[str, ...]
    group_features: dict[str, tuple[str, ...]]
    group_dims: tuple[int, ...]
    feature_hash: str
    input_dim: int
    missing_groups: tuple[str, ...]
    optional_environment_features: tuple[str, ...]
    schema_version: str = "pge-schema-v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "feature_names": list(self.feature_names),
            "group_features": {
                group: list(features) for group, features in self.group_features.items()
            },
            "group_dims": list(self.group_dims),
            "input_dim": int(self.input_dim),
            "feature_hash": self.feature_hash,
            "missing_groups": list(self.missing_groups),
            "optional_environment_features": list(self.optional_environment_features),
        }

    @staticmethod
    def compute_hash(feature_names: Sequence[str]) -> str:
        canonical_json = json.dumps(list(feature_names), ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def assert_compatible(self, other: FeatureSchema | Mapping[str, Any]) -> None:
        """加载 checkpoint 时严格检查输入字段集合与顺序。"""

        if isinstance(other, FeatureSchema):
            other_names = other.feature_names
            other_hash = other.feature_hash
        else:
            other_names = tuple(other.get("feature_names", ()))
            other_hash = str(other.get("feature_hash", ""))
        if tuple(other_names) != self.feature_names:
            raise ValueError(
                "checkpoint 特征顺序与当前数据 Schema 不一致。"
                f"\ncheckpoint={list(other_names)}\ncurrent={list(self.feature_names)}"
            )
        if other_hash and other_hash != self.feature_hash:
            raise ValueError(
                f"checkpoint 特征哈希不一致：{other_hash} vs {self.feature_hash}"
            )


def build_feature_schema(
    available_features: Mapping[str, Sequence[str]],
    include_destination_port: bool,
) -> tuple[FeatureSchema, dict[str, Any]]:
    """按注册表顺序构建 Schema，并输出缺失/可选字段审计。"""

    group_features: dict[str, tuple[str, ...]] = {}
    group_dims: dict[str, int] = {}
    all_features: list[str] = []
    missing_groups: list[str] = []
    for group in GROUP_ORDER:
        available_set = set(available_features.get(group, ()))
        ordered = tuple(feature for feature in GROUP_FEATURES[group] if feature in available_set)
        if group == "direction" and include_destination_port:
            if "Destination Port" not in available_set:
                raise DatasetError(
                    "配置要求纳入 Destination Port，但所有 CSV 表头中均未找到该字段。"
                )
            ordered = ordered + ("Destination Port",)
        group_features[group] = ordered
        group_dims[group] = len(ordered)
        all_features.extend(ordered)
        if not ordered:
            missing_groups.append(group)

    if "Protocol" not in available_features.get("tcp_flags_window", ()):
        protocol_absent = True
    else:
        protocol_absent = False
    optional = ("Destination Port",) if include_destination_port else ()
    schema = FeatureSchema(
        feature_names=tuple(all_features),
        group_features=group_features,
        group_dims=tuple(group_dims[group] for group in GROUP_ORDER),
        feature_hash=FeatureSchema.compute_hash(all_features),
        input_dim=len(all_features),
        missing_groups=tuple(missing_groups),
        optional_environment_features=optional,
    )
    if schema.input_dim == 0:
        raise DatasetError("没有任何注册的模型输入特征，拒绝继续。")
    audit = {
        "feature_names": list(schema.feature_names),
        "feature_hash": schema.feature_hash,
        "group_dims": {
            group: group_dims[group] for group in GROUP_ORDER
        },
        "group_features": {
            group: list(group_features[group]) for group in GROUP_ORDER
        },
        "missing_groups": list(missing_groups),
        "protocol_feature_absent": protocol_absent,
        "destination_port_included": include_destination_port,
        "optional_environment_features": list(optional),
        "registered_features_not_found": [
            feature for feature in CANONICAL_FEATURES if feature not in all_features
        ],
    }
    return schema, audit


# ---------------------------------------------------------------------------
# 预处理（仅在已知训练集上拟合）
# ---------------------------------------------------------------------------


@dataclass
class FeaturePreprocessor:
    """Median imputation + 可配置 log1p + StandardScaler。"""

    feature_names: tuple[str, ...]
    median: np.ndarray
    log1p_mask: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    log1p_reasons: dict[str, str]
    fit_summary: dict[str, Any]
    version: str = "pge-preprocessor-v1"

    @classmethod
    def fit(
        cls,
        train_features: np.ndarray,
        feature_names: Sequence[str],
        config: ExperimentConfig,
    ) -> tuple["FeaturePreprocessor", dict[str, Any]]:
        """仅对已知训练集拟合；调用方结构上只传入训练数组。"""

        names = tuple(feature_names)
        if train_features.ndim != 2 or train_features.shape[1] != len(names):
            raise ValueError("训练特征矩阵形状与 feature_names 不一致。")
        if train_features.shape[0] == 0:
            raise ValueError("训练集为空，无法拟合预处理。")

        x = np.asarray(train_features, dtype=np.float64).copy()
        inf_mask = ~np.isfinite(x) & ~np.isnan(x)
        inf_counts = inf_mask.sum(axis=0).astype(int)
        x[inf_mask] = np.nan
        nan_counts = np.isnan(x).sum(axis=0).astype(int)

        median_list: list[float] = []
        for index, name in enumerate(names):
            finite = x[:, index][np.isfinite(x[:, index])]
            if finite.size == 0:
                raise DatasetError(
                    f"训练特征 {name!r} 在已知训练集中没有任何有限值；"
                    "无法在不使用验证/测试/未知数据的情况下拟合。"
                )
            median_list.append(float(np.median(finite)))
        median = np.asarray(median_list, dtype=np.float64)

        missing_mask = np.isnan(x)
        if missing_mask.any():
            x[missing_mask] = np.take(median, np.where(missing_mask)[1])

        if not np.isfinite(x).all():
            raise FloatingPointError("训练特征在中位数填补后仍包含 NaN/Inf。")

        log1p_mask = np.zeros(len(names), dtype=bool)
        log1p_reasons: dict[str, str] = {}
        skew_values: dict[str, float | None] = {}
        for index, name in enumerate(names):
            column = x[:, index].astype(np.float64, copy=False)
            finite_min = float(column.min())
            unique_count = int(np.unique(column).size)
            nonzero_fraction = float(np.mean(column != 0.0))
            std = float(column.std(ddof=0))
            skew: float | None
            if std <= 0:
                skew = None
            else:
                centered = (column - float(column.mean())) / std
                skew = float(np.mean(centered**3))
            skew_values[name] = skew

            if not config.use_log1p:
                reason = "globally_disabled"
            elif config.log1p_mode == "none":
                reason = "mode_none"
            elif name == "Destination Port":
                reason = "explicit_environment_feature_never_log1p"
            elif finite_min < 0:
                reason = "negative_values_present_in_known_train"
            elif unique_count <= 2 or std <= 0:
                reason = "binary_or_constant"
            elif nonzero_fraction < 0.001:
                reason = "too_sparse"
            elif config.log1p_mode == "all_nonnegative":
                reason = "all_nonnegative_mode"
            elif config.log1p_mode == "auto" and (skew is None or skew <= config.log1p_skew_threshold):
                reason = "skew_not_above_threshold"
            else:
                reason = "selected"
                log1p_mask[index] = True
            log1p_reasons[name] = reason

        x[:, log1p_mask] = np.log1p(x[:, log1p_mask])
        scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
        scaled = scaler.fit_transform(x)
        if not np.isfinite(scaled).all():
            raise FloatingPointError("StandardScaler 后训练特征出现 NaN/Inf。")
        constant_train_features = [
            name
            for name, variance in zip(names, np.asarray(scaler.var_, dtype=np.float64))
            if float(variance) <= 1e-15
        ]
        preprocessor = cls(
            feature_names=names,
            median=median,
            log1p_mask=log1p_mask,
            scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
            scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
            log1p_reasons=log1p_reasons,
            fit_summary={
                "fit_split": "known_training_only",
                "n_train_samples": int(train_features.shape[0]),
                "n_features": len(names),
                "n_nan_before_fit": int(nan_counts.sum()),
                "n_inf_before_fit": int(inf_counts.sum()),
                "log1p_feature_count": int(log1p_mask.sum()),
                "log1p_features": [name for name, selected in zip(names, log1p_mask) if selected],
                "constant_train_features": constant_train_features,
                "log1p_skewness": skew_values,
                "log1p_min": float(x[:, log1p_mask].min()) if log1p_mask.any() else None,
                "unknown_samples_used_for_fit": 0,
                "validation_samples_used_for_fit": 0,
                "test_samples_used_for_fit": 0,
            },
        )
        return preprocessor, preprocessor.to_dict()

    def transform(
        self,
        features: np.ndarray,
        split_name: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """对 val/test/unknown 仅执行 transform；所有统计量来自训练集。"""

        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"{split_name} 特征形状 {tuple(x.shape)} 与 Schema "
                f"{len(self.feature_names)} 不一致。"
            )
        work = x.astype(np.float64, copy=True)
        inf_mask = ~np.isfinite(work) & ~np.isnan(work)
        nan_mask = np.isnan(work)
        anomaly_count = int(inf_mask.sum())
        work[inf_mask] = np.nan
        nan_mask = np.isnan(work)
        imputed_count = int(nan_mask.sum())
        if nan_mask.any():
            work[nan_mask] = np.take(self.median, np.where(nan_mask)[1])

        negative_log1p_count = 0
        negative_log1p_by_feature: dict[str, int] = {}
        if self.log1p_mask.any():
            selected_negative = (work < 0.0) & self.log1p_mask.reshape(1, -1)
            negative_log1p_count = int(selected_negative.sum())
            if negative_log1p_count:
                for index in np.flatnonzero(selected_negative.any(axis=0)):
                    count = int(selected_negative[:, index].sum())
                    negative_log1p_by_feature[self.feature_names[index]] = count
                # 不对负数直接取 log1p；以训练中位数显式填补并记录。
                work[selected_negative] = np.take(
                    self.median, np.where(selected_negative)[1]
                )
            work[:, self.log1p_mask] = np.log1p(work[:, self.log1p_mask])

        scaled = (work - self.scaler_mean.reshape(1, -1)) / self.scaler_scale.reshape(1, -1)
        if not np.isfinite(scaled).all():
            bad = [self.feature_names[i] for i in np.flatnonzero(~np.isfinite(scaled).all(axis=0))]
            raise FloatingPointError(f"{split_name} 变换后出现非有限值：{bad}")
        report = {
            "split": split_name,
            "n_samples": int(x.shape[0]),
            "inf_values": anomaly_count,
            "median_imputed_nan_values": imputed_count,
            "negative_values_imputed_before_log1p": negative_log1p_count,
            "negative_log1p_imputation_by_feature": negative_log1p_by_feature,
        }
        return scaled.astype(np.float32), report

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "feature_names": list(self.feature_names),
            "median": self.median.tolist(),
            "log1p_mask": self.log1p_mask.astype(bool).tolist(),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "log1p_reasons": dict(self.log1p_reasons),
            "fit_summary": dict(self.fit_summary),
            "fit_on": "known_training_only",
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeaturePreprocessor":
        return cls(
            feature_names=tuple(data["feature_names"]),
            median=np.asarray(data["median"], dtype=np.float64),
            log1p_mask=np.asarray(data["log1p_mask"], dtype=bool),
            scaler_mean=np.asarray(data["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(data["scaler_scale"], dtype=np.float64),
            log1p_reasons=dict(data.get("log1p_reasons", {})),
            fit_summary=dict(data.get("fit_summary", {})),
            version=str(data.get("version", "pge-preprocessor-v1")),
        )


# ---------------------------------------------------------------------------
# 准备好的数据与 DataLoader
# ---------------------------------------------------------------------------


@dataclass
class PreparedData:
    """一次数据划分/预处理后的完整内存视图。

    所有 split 位置使用去重后保留行（已知+未知）的整数位置，便于保存审计
    索引。DataLoader 中只有已知训练/验证/测试集；未知集仅在最终评测使用。
    """

    schema: FeatureSchema
    preprocessor: FeaturePreprocessor
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_known_test: np.ndarray
    y_known_test: np.ndarray
    X_unknown_test: np.ndarray
    y_unknown_names: np.ndarray
    split_positions: dict[str, np.ndarray]
    known_classes: tuple[str, ...]
    unknown_classes: tuple[str, ...]
    class_counts: dict[str, Any]
    manifest: pd.DataFrame
    audit: dict[str, Any]
    config: ExperimentConfig
    split_source_rows: dict[str, np.ndarray] = field(default_factory=dict)
    split_row_ids: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.known_classes)

    @property
    def class_weights(self) -> np.ndarray:
        counts = np.bincount(self.y_train, minlength=self.num_classes).astype(np.float64)
        if np.any(counts == 0):
            missing = [self.known_classes[i] for i, count in enumerate(counts) if count == 0]
            raise DatasetError(f"训练集缺少已知类别：{missing}")
        return counts.sum() / (self.num_classes * counts)

    @property
    def train_sample_weights(self) -> np.ndarray:
        counts = np.bincount(self.y_train, minlength=self.num_classes).astype(np.float64)
        if np.any(counts == 0):
            raise DatasetError("计算训练采样权重时存在零样本类别。")
        return (1.0 / counts)[self.y_train]

    def build_dataloaders(self, device: torch.device) -> tuple[dict[str, Any], np.ndarray | None]:
        """构建内存批量迭代器；仅训练集允许采样平衡。

        数据已经驻留内存，使用 DataLoader 会为每个 batch 逐样本调用
        ``__getitem__``（batch=4096 时每批 4096 次 Python 调用），在 GPU 上
        表现为极低利用率。这里直接按索引张量切 batch，避免该开销。
        """

        pin_memory = bool(self.config.pin_memory and device.type == "cuda")
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)

        class_weights: np.ndarray | None = None
        sample_weights: np.ndarray | None = None
        if self.config.balance_strategy == "weighted_sampler":
            sample_weights = self.train_sample_weights
        elif self.config.balance_strategy == "class_weight":
            class_weights = self.class_weights
        elif self.config.balance_strategy != "none":
            raise ValueError(f"未知 balance_strategy：{self.config.balance_strategy}")

        bs = self.config.batch_size
        loaders = {
            "train": FastBatchLoader(
                self.X_train,
                self.y_train.astype(np.int64),
                batch_size=bs,
                shuffle=sample_weights is None,
                generator=generator,
                pin_memory=pin_memory,
                sample_weights=sample_weights,
            ),
            "val": FastBatchLoader(self.X_val, self.y_val.astype(np.int64), bs, False, pin_memory=pin_memory),
            "known_test": FastBatchLoader(
                self.X_known_test, self.y_known_test.astype(np.int64), bs, False, pin_memory=pin_memory
            ),
            "unknown_test": FastBatchLoader(
                self.X_unknown_test,
                np.full(self.X_unknown_test.shape[0], -1, dtype=np.int64),
                bs,
                False,
                pin_memory=pin_memory,
            ),
        }
        return loaders, class_weights

    def artifact_manifest(self) -> pd.DataFrame:
        return self.manifest


def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class FastBatchLoader:
    """内存数据的分批迭代器。

    直接对预加载张量做索引切 batch，避免 DataLoader 的逐样本 Python 开销。
    支持随机打乱与按样本权重有放回采样（仅训练集使用）。
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool,
        generator: torch.Generator | None = None,
        pin_memory: bool = False,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size 必须为正。")
        self.features = torch.from_numpy(np.ascontiguousarray(features))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
        if len(self.features) != len(self.labels):
            raise ValueError("特征与标签数量不一致。")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.generator = generator
        self.pin_memory = bool(pin_memory)
        self.sample_weights = (
            torch.as_tensor(sample_weights, dtype=torch.double)
            if sample_weights is not None
            else None
        )

    def __len__(self) -> int:
        return (len(self.features) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.features)
        if self.sample_weights is not None:
            order = torch.multinomial(
                self.sample_weights, n, replacement=True, generator=self.generator
            )
        elif self.shuffle:
            order = torch.randperm(n, generator=self.generator)
        else:
            order = torch.arange(n)
        for start in range(0, n, self.batch_size):
            index = order[start : start + self.batch_size]
            x = self.features[index]
            y = self.labels[index]
            if self.pin_memory:
                x = x.pin_memory()
                y = y.pin_memory()
            yield x, y


# ---------------------------------------------------------------------------
# CSV 表头审计与分块读取
# ---------------------------------------------------------------------------

CSV_CHUNK_SIZE = 100_000
LABEL_HEADER_CANDIDATES: tuple[str, ...] = (
    "label",
    "class",
    "attack type",
    "attack",
    "target",
)
TIMESTAMP_HEADER_CANDIDATES: tuple[str, ...] = (
    "timestamp",
    "time stamp",
    "time",
    "datetime",
    "date time",
    "flow start time",
    "start time",
)


@dataclass
class CsvHeaderInfo:
    path: Path
    encoding: str
    delimiter: str
    raw_headers: tuple[str, ...]
    normalized_headers: tuple[str, ...]
    label_index: int
    timestamp_index: int | None
    canonical_to_indices: dict[str, tuple[int, ...]]
    duplicate_groups: tuple[tuple[int, ...], ...]
    ungrouped_headers: tuple[str, ...]
    excluded_headers: tuple[str, ...]


def discover_csv_files(data_path: Path) -> list[Path]:
    """发现待读取 CSV。支持目录（递归）或单个合并 CSV。"""

    path = Path(data_path)
    if not path.exists():
        raise DatasetError(
            f"数据路径不存在：{path}。真实实验请提供 --data-dir；"
            "没有真实 CSV 时请使用 --smoke-test。"
        )
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise DatasetError(f"--data-dir 指向的文件不是 CSV：{path}")
        files = [path]
    else:
        files = sorted(
            (
                item
                for item in path.rglob("*.csv")
                if item.is_file()
                and not item.name.startswith(".")
                and "__MACOSX" not in item.parts
            ),
            key=lambda item: str(item).lower(),
        )
    if not files:
        raise DatasetError(
            f"在 {path} 中未找到 CSV。真实实验请放置 CIC-IDS2017 "
            "MachineLearningCSV 文件；无真实数据时使用 --smoke-test。"
        )
    sizes = [file.stat().st_size for file in files]
    if any(size == 0 for size in sizes):
        empty = [str(file) for file, size in zip(files, sizes) if size == 0]
        raise DatasetError(f"发现空 CSV 文件：{empty}")
    return files


def _decode_header_line(path: Path) -> tuple[str, str, str]:
    """读取表头并返回 (编码, 分隔符, 首行文本)。

    优先 UTF-8-SIG，失败后回退 latin-1。后续数据读取会再次捕获解码错误并
    回退，所有回退都会记录在审计中。
    """

    with path.open("rb") as handle:
        raw = handle.readline()
    if not raw:
        raise DatasetError(f"CSV 表头为空：{path}")
    encoding = ""
    text = ""
    for candidate in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(candidate).rstrip("\r\n")
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if not encoding:
        raise DatasetError(f"无法解码 CSV 表头：{path}")
    delimiter = ","
    if text.count(",") == 0 and text.count(";") > 0:
        delimiter = ";"
    elif text.count(",") == 0 and text.count("\t") > 0:
        delimiter = "\t"
    if text.count(delimiter) == 0:
        raise DatasetError(
            f"CSV 表头 {text!r} 中未检测到分隔符；期望标准 CICIDS CSV。"
        )
    return encoding, delimiter, text


def inspect_csv_header(path: Path) -> CsvHeaderInfo:
    """审计单个 CSV 表头，不依赖 pandas 的重复列自动重命名。"""

    encoding, delimiter, header_line = _decode_header_line(path)
    try:
        raw_headers = next(csv.reader([header_line], delimiter=delimiter))
    except csv.Error as exc:
        raise DatasetError(f"无法解析 CSV 表头 {path}: {exc}") from exc
    parsed_headers = tuple(
        header.replace("\ufeff", "").strip() for header in raw_headers
    )
    if not parsed_headers or all(not header for header in parsed_headers):
        raise DatasetError(f"CSV 表头为空：{path}")
    normalized = tuple(normalize_feature_name(header) for header in parsed_headers)

    label_positions = [
        index
        for index, header in enumerate(normalized)
        if header in LABEL_HEADER_CANDIDATES
    ]
    if not label_positions:
        raise DatasetError(
            f"CSV {path} 中未找到 Label/Class 列。表头为：{list(parsed_headers)}"
        )
    if len(label_positions) > 1:
        raise DatasetError(
            f"CSV {path} 中发现多个标签候选列："
            f"{[parsed_headers[i] for i in label_positions]}，拒绝猜测。"
        )
    label_index = label_positions[0]

    timestamp_positions = [
        index for index, header in enumerate(normalized) if header in TIMESTAMP_HEADER_CANDIDATES
    ]
    timestamp_index = timestamp_positions[0] if timestamp_positions else None
    if len(timestamp_positions) > 1:
        # 多个时间候选不致命，但必须记录。使用第一个标准化位置，后续审计提示。
        timestamp_index = timestamp_positions[0]

    canonical_to_indices: dict[str, list[int]] = {}
    for index, header in enumerate(normalized):
        canonical = FEATURE_LOOKUP.get(header)
        if canonical is not None:
            canonical_to_indices.setdefault(canonical, []).append(index)

    # 1) 原始名称规范化后重复；2) 不同别名映射到同一规范字段。两类都需比较
    # 值一致性（若属于模型字段），不能直接静默丢弃。
    duplicate_sets: list[set[int]] = []
    by_normalized: dict[str, list[int]] = {}
    for index, header in enumerate(normalized):
        by_normalized.setdefault(header, []).append(index)
    for indices in by_normalized.values():
        if len(indices) > 1:
            duplicate_sets.append(set(indices))
    for canonical, indices in canonical_to_indices.items():
        if len(indices) > 1:
            duplicate_sets.append(set(indices))
    # 合并相交集合。
    merged: list[set[int]] = []
    for candidate in duplicate_sets:
        overlapping = [group for group in merged if group.intersection(candidate)]
        for group in overlapping:
            candidate |= group
            merged.remove(group)
        merged.append(candidate)
    duplicate_groups = tuple(tuple(sorted(group)) for group in sorted(merged, key=lambda g: min(g)))
    if any(label_index in group for group in duplicate_groups):
        raise DatasetError(f"CSV {path} 的标签列存在重复列名或别名冲突，拒绝读取。")

    excluded_set = {normalize_feature_name(name) for name in EXCLUDED_IDENTIFIER_FIELDS}
    ungrouped: list[str] = []
    excluded_found: list[str] = []
    recognized_indices: set[int] = set()
    for indices in canonical_to_indices.values():
        recognized_indices.update(indices)
    recognized_indices.add(label_index)
    if timestamp_index is not None:
        recognized_indices.update(timestamp_positions)
    for index, raw in enumerate(parsed_headers):
        norm = normalized[index]
        if index in recognized_indices:
            if norm in excluded_set:
                excluded_found.append(raw)
            continue
        if norm in excluded_set:
            excluded_found.append(raw)
        else:
            ungrouped.append(raw)

    return CsvHeaderInfo(
        path=path,
        encoding=encoding,
        delimiter=delimiter,
        raw_headers=parsed_headers,
        normalized_headers=normalized,
        label_index=label_index,
        timestamp_index=timestamp_index,
        canonical_to_indices={
            key: tuple(value) for key, value in canonical_to_indices.items()
        },
        duplicate_groups=duplicate_groups,
        ungrouped_headers=tuple(ungrouped),
        excluded_headers=tuple(excluded_found),
    )


def _duplicate_mismatch_mask(
    chunk: pd.DataFrame, duplicate_groups: Sequence[Sequence[int]]
) -> tuple[np.ndarray, dict[int, int]]:
    """比较同名/同别名重复列的值，返回逐行冲突掩码。"""

    mismatch = np.zeros(len(chunk), dtype=bool)
    group_counts: dict[int, int] = {}
    for group in duplicate_groups:
        if len(group) < 2:
            continue
        base = chunk.iloc[:, group[0]].astype("string")
        group_mask = np.zeros(len(chunk), dtype=bool)
        for other_index in group[1:]:
            other = chunk.iloc[:, other_index].astype("string")
            both_missing = base.isna() & other.isna()
            equal = base.eq(other) | both_missing
            group_mask |= ~equal.to_numpy(dtype=bool)
        count = int(group_mask.sum())
        if count:
            group_counts[int(group[0])] = count
        mismatch |= group_mask
    return mismatch, group_counts


def _map_labels_vectorized(
    raw_labels: pd.Series, dataset: str | None = None
) -> tuple[pd.Series, dict[str, int], dict[str, int], int]:
    """将一批原始标签映射为规范标签，同时统计缺失/不可识别数量。"""

    text = raw_labels.map(lambda value: str(value).strip() if pd.notna(value) else "")
    missing_count = int((text == "").sum())
    unique_values = [value for value in pd.unique(text) if value != ""]
    mapping = {value: canonicalize_label(value, dataset=dataset) for value in unique_values}
    canonical = text.map(lambda value: mapping.get(value) if value != "" else None)
    raw_counts = {
        str(key): int(value)
        for key, value in text[text != ""].value_counts().items()
    }
    unrecognized_counts: dict[str, int] = {}
    for value in unique_values:
        if mapping[value] is None:
            unrecognized_counts[str(value)] = int((text == value).sum())
    return canonical, raw_counts, unrecognized_counts, missing_count


def _iter_normalized_rows(
    path: Path,
    delimiter: str,
    encoding: str,
    expected_columns: int,
    chunk_size: int,
    stats: dict[str, Any],
) -> "Iterator[tuple[list[list[str]], list[int]]]":
    """用标准库 csv 逐行读取，修复“列数与表头不一致”的行，并按块产出。

    真实 CIC-IDS2017 副本中常见尾部多余逗号（列数比表头多 1）。pandas 在
    某些情况下会静默推断 index 并整体错位一列，导致标签被读成别的字段且
    不报错——这是不可接受的数据损坏。这里显式处理：

    - 列数 == 表头列数：原样保留；
    - 列数 > 表头列数：若多出的都是空串（典型尾部逗号）则裁剪并记录；
      否则视为该行损坏，丢弃并记录；
    - 列数 < 表头列数：用空串补齐并记录。

    统计写入传入的 ``stats``，进入数据审计，不做静默处理。函数是生成器，
    内存占用与文件大小无关。
    """

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        # 第一条记录是表头，必须跳过，否则会被当成数据行。
        try:
            header_record = next(reader)
        except StopIteration:
            return
        if len(header_record) != expected_columns:
            raise DatasetError(
                f"CSV {path} 的表头字段数为 {len(header_record)}，"
                f"与解析得到的 {expected_columns} 不一致。"
            )
        buffer: list[list[str]] = []
        buffer_rows: list[int] = []
        record_index = 0
        for record in reader:
            if not record:
                # 跳过完全空行（文件末尾换行常见）。
                continue
            stats["rows_total"] += 1
            current_index = record_index
            record_index += 1
            if len(record) == expected_columns:
                stats["rows_exact"] += 1
                buffer.append(record)
                buffer_rows.append(current_index)
            elif len(record) > expected_columns:
                extra = record[expected_columns:]
                if all(value.strip() == "" for value in extra):
                    stats["rows_trailing_empty_trimmed"] += 1
                    buffer.append(record[:expected_columns])
                    buffer_rows.append(current_index)
                else:
                    stats["rows_dropped_ragged"] += 1
                    if len(stats["ragged_examples"]) < 5:
                        stats["ragged_examples"].append(
                            {"field_count": len(record), "expected": expected_columns}
                        )
                    continue
            else:
                stats["rows_padded_missing_fields"] += 1
                buffer.append(
                    list(record) + [""] * (expected_columns - len(record))
                )
                buffer_rows.append(current_index)
                if len(stats["ragged_examples"]) < 5:
                    stats["ragged_examples"].append(
                        {"field_count": len(record), "expected": expected_columns}
                    )
            if len(buffer) >= chunk_size:
                yield buffer, buffer_rows
                buffer = []
                buffer_rows = []
        if buffer:
            yield buffer, buffer_rows


def _read_file_once(
    info: CsvHeaderInfo,
    schema: FeatureSchema,
    known_classes: set[str],
    unknown_classes: set[str],
    config: ExperimentConfig,
    encoding: str,
    row_selector: Callable[[CsvHeaderInfo, pd.DataFrame, pd.Series], np.ndarray] | None = None,
    allow_empty: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """以分块方式读取一个 CSV；所有未知标签只做审计，不进入模型数组。"""

    internal_names = [f"__col_{index:04d}" for index in range(len(info.raw_headers))]
    feature_first_index: dict[str, int] = {}
    for feature in schema.feature_names:
        indices = info.canonical_to_indices.get(feature)
        if indices:
            feature_first_index[feature] = indices[0]
    missing_in_file = [feature for feature in schema.feature_names if feature not in feature_first_index]

    feature_numeric: dict[str, list[np.ndarray]] = {
        feature: [] for feature in schema.feature_names
    }
    label_values: list[np.ndarray] = []
    source_rows: list[np.ndarray] = []
    duplicate_flags: list[np.ndarray] = []
    timestamp_values: list[np.ndarray] = []

    stats: dict[str, Any] = {
        "file": str(info.path),
        "encoding_used": encoding,
        "delimiter": info.delimiter,
        "raw_columns": list(info.raw_headers),
        "duplicate_column_groups": [
            [info.raw_headers[i] for i in group] for group in info.duplicate_groups
        ],
        "duplicate_column_conflict_rows_all": 0,
        "duplicate_column_conflict_rows_retained": 0,
        "duplicate_column_group_conflicts": {},
        "rows_read": 0,
        "rows_with_missing_label": 0,
        "rows_with_unrecognized_label": 0,
        "rows_with_configured_excluded_label": 0,
        "rows_retained": 0,
        "raw_label_counts": {},
        "unrecognized_labels": {},
        "configured_excluded_label_counts": {},
        "feature_missing_in_file": missing_in_file,
        "coercion_counts": {feature: 0 for feature in schema.feature_names},
        "inf_counts": {feature: 0 for feature in schema.feature_names},
        "nan_counts_after_inf": {feature: 0 for feature in schema.feature_names},
        "negative_counts": {feature: 0 for feature in schema.feature_names},
        "nonnumeric_examples": {feature: [] for feature in schema.feature_names},
        "timestamp_parsed": 0,
        "timestamp_missing_or_invalid": 0,
    }
    allowed_set = known_classes | unknown_classes

    try:
        ragged_stats: dict[str, Any] = {
            "rows_total": 0,
            "rows_exact": 0,
            "rows_trailing_empty_trimmed": 0,
            "rows_padded_missing_fields": 0,
            "rows_dropped_ragged": 0,
            "ragged_examples": [],
        }
        stats["ragged_rows"] = ragged_stats
        chunk_iterator = _iter_normalized_rows(
            info.path,
            delimiter=info.delimiter,
            encoding=encoding,
            expected_columns=len(info.raw_headers),
            chunk_size=CSV_CHUNK_SIZE,
            stats=ragged_stats,
        )
        for chunk, chunk_row_indices in chunk_iterator:
            chunk = pd.DataFrame(chunk, columns=internal_names, dtype=str)
            row_count = len(chunk)
            previous_rows = stats["rows_read"]
            stats["rows_read"] += row_count
            # 大文件（2018 单个文件可达 380 万行）需要可见的处理进度。
            if stats["rows_read"] // 1_000_000 > previous_rows // 1_000_000:
                print(
                    f"  [read] {info.path.name}: {stats['rows_read']:,d} rows",
                    flush=True,
                )
            # source_row 使用文件内真实记录序号（0 基，剔除表头），
            # 即使有 ragged 行被丢弃也不会错位。
            chunk_source_rows = np.asarray(chunk_row_indices, dtype=np.int64)

            raw_label_series = chunk.iloc[:, info.label_index]
            canonical_labels, raw_label_counts, unrecognized_counts, missing_label_count = (
                _map_labels_vectorized(raw_label_series, dataset=config.dataset)
            )
            # The strict GroupSpliceNet path does not retain label statistics
            # from rows outside the selected split, including unknown classes.
            if row_selector is None:
                for key, value in raw_label_counts.items():
                    stats["raw_label_counts"][key] = (
                        stats["raw_label_counts"].get(key, 0) + int(value)
                    )
                for key, value in unrecognized_counts.items():
                    stats["unrecognized_labels"][key] = (
                        stats["unrecognized_labels"].get(key, 0) + int(value)
                    )
                stats["rows_with_missing_label"] += missing_label_count
                stats["rows_with_unrecognized_label"] += int(sum(unrecognized_counts.values()))
                configured_excluded_mask = canonical_labels.notna() & ~canonical_labels.isin(allowed_set)
                for label, count in canonical_labels[configured_excluded_mask].value_counts().items():
                    key = str(label)
                    stats["configured_excluded_label_counts"][key] = (
                        stats["configured_excluded_label_counts"].get(key, 0) + int(count)
                    )
                stats["rows_with_configured_excluded_label"] += int(configured_excluded_mask.sum())
            keep_mask = canonical_labels.isin(allowed_set)
            if row_selector is not None:
                selected = np.asarray(row_selector(info, chunk, keep_mask), dtype=bool)
                if selected.shape != (row_count,):
                    raise DatasetError("严格数据选择器返回了错误的行掩码形状。")
                keep_mask = keep_mask & selected
            if not bool(keep_mask.any()):
                continue

            duplicate_input = chunk if row_selector is None else chunk.loc[keep_mask].reset_index(drop=True)
            duplicate_mismatch, group_conflicts = _duplicate_mismatch_mask(duplicate_input, info.duplicate_groups)
            stats["duplicate_column_conflict_rows_all"] += int(duplicate_mismatch.sum())
            retained_duplicate_mismatch = (
                duplicate_mismatch[keep_mask.to_numpy(dtype=bool)]
                if row_selector is None else duplicate_mismatch
            )
            stats["duplicate_column_conflict_rows_retained"] += int(retained_duplicate_mismatch.sum())
            for index, count in group_conflicts.items():
                key = str(index)
                stats["duplicate_column_group_conflicts"][key] = (
                    stats["duplicate_column_group_conflicts"].get(key, 0) + int(count)
                )

            for feature in schema.feature_names:
                index = feature_first_index.get(feature)
                if index is None:
                    raw = pd.Series([np.nan] * int(keep_mask.sum()), index=np.arange(int(keep_mask.sum())))
                    raw_nonempty = pd.Series(np.zeros(len(raw), dtype=bool))
                else:
                    raw_all = chunk.iloc[:, index]
                    raw = raw_all[keep_mask].reset_index(drop=True)
                    raw_nonempty = raw.notna() & (raw.astype("string").str.strip() != "")
                numeric = pd.to_numeric(raw, errors="coerce")
                coerced = raw_nonempty & numeric.isna()
                coercion_count = int(coerced.sum())
                stats["coercion_counts"][feature] += coercion_count
                if coercion_count and len(stats["nonnumeric_examples"][feature]) < 5:
                    examples = raw[coerced].astype(str).head(5 - len(
                        stats["nonnumeric_examples"][feature]
                    )).tolist()
                    stats["nonnumeric_examples"][feature].extend(examples)
                inf_mask = np.isinf(numeric.to_numpy(dtype=np.float64, na_value=np.nan))
                stats["inf_counts"][feature] += int(inf_mask.sum())
                numeric = numeric.replace([np.inf, -np.inf], np.nan).astype(np.float32)
                array = numeric.to_numpy(dtype=np.float32)
                stats["nan_counts_after_inf"][feature] += int(np.isnan(array).sum())
                stats["negative_counts"][feature] += int(np.sum(array < 0))
                feature_numeric[feature].append(array)

            label_values.append(
                canonical_labels[keep_mask].to_numpy(dtype=object)
            )
            source_rows.append(chunk_source_rows[keep_mask.to_numpy(dtype=bool)])
            duplicate_flags.append(retained_duplicate_mismatch)

            if info.timestamp_index is not None:
                raw_timestamp = chunk.iloc[:, info.timestamp_index][keep_mask]
                parsed, parse_format = _parse_timestamps_fast(raw_timestamp)
                stats["timestamp_parse_format"] = parse_format
                timestamp_values.append(parsed.to_numpy(dtype="datetime64[ns]"))
                num_parsed = int(parsed.notna().sum())
                stats["timestamp_parsed"] += num_parsed
                stats["timestamp_missing_or_invalid"] += int(len(parsed) - num_parsed)
            else:
                timestamp_values.append(
                    np.full(int(keep_mask.sum()), np.datetime64("NaT"), dtype="datetime64[ns]")
                )
    except UnicodeDecodeError:
        raise
    except pd.errors.ParserError as exc:
        raise DatasetError(
            f"读取 {info.path} 时 CSV 解析失败。请检查列数是否与表头一致：{exc}"
        ) from exc

    if not label_values:
        if allow_empty:
            columns = [*schema.feature_names, "_label_canonical", "_source_file", "_source_row",
                       "_duplicate_column_conflict", "_timestamp"]
            return pd.DataFrame(columns=columns), stats
        # 文件里没有任何属于当前协议的类别。给出明确诊断，避免把“列错位导致
        # 标签读不出来”伪装成“数据集里没有这些类”。
        label_samples = list(stats["raw_label_counts"].items())[:5]
        raise DatasetError(
            f"CSV {info.path} 中没有属于当前协议的类别样本。"
            f" 读到的原始标签样例：{label_samples}。"
            " 若标签列读出来是数字或特征值，通常说明表头与数据行字段数不一致"
            "（例如尾部多余逗号），请检查该文件。"
        )

    output = pd.DataFrame(
        {feature: np.concatenate(feature_numeric[feature]) for feature in schema.feature_names}
    )
    output["_label_canonical"] = np.concatenate(label_values)
    output["_source_file"] = info.path.name
    output["_source_row"] = np.concatenate(source_rows)
    output["_duplicate_column_conflict"] = np.concatenate(duplicate_flags)
    output["_timestamp"] = np.concatenate(timestamp_values)
    stats["rows_retained"] = int(len(output))
    return output, stats


def _parse_timestamps_fast(
    raw: pd.Series,
) -> tuple[pd.Series, str]:
    """优先用显式格式解析时间戳；仅在必要时回退到逐元素推断。

    ``format="mixed"`` 会对每个元素单独推断格式，在千万行规模上极慢。
    CIC-IDS 系列使用固定的 dd/mm/yyyy HH:MM(:SS) 格式，先用精确格式向量化
    解析，只有成功率不足 99% 时才回退。
    """

    if raw.empty:
        return pd.to_datetime(pd.Series([], dtype="object")), "empty"
    for fmt in (
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        parsed = pd.to_datetime(raw, format=fmt, errors="coerce")
        if float(parsed.notna().mean()) >= 0.99:
            return parsed, fmt
    try:
        parsed = pd.to_datetime(
            raw, errors="coerce", format="mixed", dayfirst=True
        )
    except (ValueError, TypeError) as exc:
        raise DatasetError(f"无法解析 Timestamp 列：{exc}") from exc
    return parsed, "mixed_dayfirst"


def read_and_clean_csv(
    info: CsvHeaderInfo,
    schema: FeatureSchema,
    known_classes: Sequence[str],
    unknown_classes: Sequence[str],
    config: ExperimentConfig,
    *,
    row_selector: Callable[[CsvHeaderInfo, pd.DataFrame, pd.Series], np.ndarray] | None = None,
    allow_empty: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """读取文件，必要时回退编码；不静默吞掉解码异常。"""

    last_error: UnicodeDecodeError | None = None
    for encoding in (info.encoding, "utf-8-sig", "latin-1"):
        try:
            return _read_file_once(
                info,
                schema,
                set(known_classes),
                set(unknown_classes),
                config,
                encoding=encoding,
                row_selector=row_selector,
                allow_empty=allow_empty,
            )
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise DatasetError(
        f"CSV {info.path} 无法以 UTF-8 或 latin-1 完整解码：{last_error}"
    )


# ---------------------------------------------------------------------------
# 去重、冲突标签审计与防泄漏切分
# ---------------------------------------------------------------------------


def deduplicate_and_report(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    conflict_policy: str = "drop",
    key_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """可复现去重，并单独报告标签冲突。

    ``key_columns`` 指定去重键。默认使用模型特征向量；真实流量数据中攻击类
    （如 SlowHTTPTest）在去掉时间/标识符后可能只剩几十个不同向量，全局按特征
    去重会把整个类别抹掉。因此在主流程中传入
    ``features + [来源文件, 时间戳]`` 做记录级去重：只有同一时刻的重复记录才会
    被删除，不同时刻的重复流量模板保留。
    """

    if frame.empty:
        raise DatasetError("所有 CSV 读取后没有保留任何协议样本。")
    features = list(feature_names)
    key = list(key_columns) if key_columns is not None else list(features)
    for column in key:
        if column not in frame.columns:
            raise DatasetError(f"去重键列 {column!r} 不存在。")
    before = len(frame)
    duplicate_mask = frame.duplicated(subset=key, keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    conflict_row_indices: list[int] = []
    conflict_groups = 0
    conflict_samples: list[dict[str, Any]] = []

    if duplicate_rows:
        duplicate_frame = frame.loc[duplicate_mask]
        # 千万行规模下，对键列做双重哈希后用单列整数分组，避免高维 groupby。
        hash_a = pd.util.hash_pandas_object(
            duplicate_frame[key], index=False
        ).to_numpy(dtype=np.uint64)
        hash_b = pd.util.hash_pandas_object(
            duplicate_frame[key[::-1]], index=False
        ).to_numpy(dtype=np.uint64)
        row_codes, _ = pd.factorize(
            pd.MultiIndex.from_arrays([hash_a, hash_b]), sort=False
        )
        label_nunique = duplicate_frame.groupby(
            row_codes, sort=False
        )["_label_canonical"].transform("nunique")
        conflict_local = label_nunique.to_numpy() > 1
        if bool(conflict_local.any()):
            conflict_rows_df = duplicate_frame.iloc[np.flatnonzero(conflict_local)]
            conflict_row_indices = conflict_rows_df.index.to_list()
            conflict_codes = row_codes[conflict_local]
            conflict_groups = int(np.unique(conflict_codes).size)
            order = np.argsort(conflict_codes, kind="stable")
            sorted_codes = conflict_codes[order]
            sorted_labels = conflict_rows_df["_label_canonical"].to_numpy()[order]
            boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
            starts = np.r_[0, boundaries]
            ends = np.r_[boundaries, len(sorted_codes)]
            for start, end in list(zip(starts, ends))[:10]:
                conflict_samples.append(
                    {"labels": sorted({str(v) for v in sorted_labels[start:end]})}
                )
    if conflict_row_indices and conflict_policy == "error":
        raise DataLeakageError(
            f"发现 {len(conflict_row_indices)} 行具有相同去重键但不同标签"
            f"（涉及 {conflict_groups} 个键）。默认禁止继续；若决定丢弃，"
            "请显式设置 duplicate_conflict_policy='drop' 并记录审计。"
        )

    frame = frame.copy()
    if conflict_row_indices:
        frame = frame.drop(index=conflict_row_indices)

    same_label_duplicate = frame.duplicated(
        subset=key + ["_label_canonical"], keep="first"
    )
    same_label_removed = int(same_label_duplicate.sum())
    frame = frame.loc[~same_label_duplicate].copy()
    frame = frame.reset_index(drop=True)
    frame["_row_id"] = np.arange(len(frame), dtype=np.int64)

    if frame.empty:
        raise DatasetError("去重与冲突标签清理后没有剩余样本。")

    audit = {
        "scope": (
            "record_level_features_plus_source_and_timestamp"
            if key_columns is not None
            else "model_input_feature_vector"
        ),
        "key_columns": key,
        "rows_before_dedup": int(before),
        "rows_with_duplicate_key": duplicate_rows,
        # 兼容旧审计字段名（语义已改为记录级去重键）
        "rows_with_any_feature_duplicate": duplicate_rows,
        "conflicting_label_rows_removed": int(len(conflict_row_indices)),
        "conflicting_key_groups": int(conflict_groups),
        "conflicting_feature_groups": int(conflict_groups),
        "conflicting_label_samples": conflict_samples,
        "same_label_duplicates_removed": same_label_removed,
        "same_label_exact_duplicates_removed": same_label_removed,
        "rows_after_dedup": int(len(frame)),
        "duplicate_removal_is_deterministic_keep_first": True,
        "conflict_policy": conflict_policy,
        "note": (
            "主流程按“特征 + 来源文件 + 时间戳”做记录级去重：不同时刻的相同流量"
            "模板会保留，避免把 SlowHTTPTest / FTP-BruteForce 这类高度重复的攻击类"
            "整体删除。标签冲突行不进入任何 split。"
        ),
    }
    return frame, audit


def _feature_hash_group_ids(
    frame: pd.DataFrame,
    feature_names: Sequence[str] | None,
    config: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """用特征向量的 64 位 FNV-1a 哈希作为 Group ID。

    同一特征向量的所有行必然同组，因此不会跨 train/val/test。64 位哈希在
    1600 万行规模下的碰撞概率约 1e-5，可忽略；碰撞只会让两个不同向量被分到
    同一组，不会造成泄漏。
    """

    if not feature_names:
        raise DatasetError("feature 分组需要显式提供特征列名。")
    n_rows = len(frame)
    hash_values = np.full(n_rows, np.uint64(1469598103934665603), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    for name in feature_names:
        column = frame[name].to_numpy(dtype=np.float32, na_value=np.float32(np.nan))
        bits = np.ascontiguousarray(column).view(np.uint32).astype(np.uint64)
        hash_values ^= bits
        hash_values *= prime
    unique_count = int(np.unique(hash_values).size)
    if unique_count < 3:
        raise DatasetError(
            f"特征哈希仅产生 {unique_count} 个 Group，无法划分 train/val/test。"
        )
    metadata = {
        "group_type": "feature_hash_fnv1a64",
        "group_id_encoding": "FNV-1a 64bit over float32 feature bits",
        "num_unique_feature_vectors": unique_count,
        "duplicate_row_fraction": float(1.0 - unique_count / max(n_rows, 1)),
        "note": (
            "相同特征向量强制同组；跨 split 共享特征向量为 0。"
            "该划分会让 SlowHTTPTest 等只有数十个唯一向量的类几乎无法拆分。"
        ),
    }
    return hash_values, metadata


def _build_group_ids(
    frame: pd.DataFrame,
    known_positions: np.ndarray,
    config: ExperimentConfig,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """构造分组 ID。优先时间分箱，否则使用来源文件+连续记录块代理。

    当 ``config.group_key == "feature"`` 时改用特征向量哈希分组：完全相同的
    特征向量被强制分配到同一个 split，从而阻断「同特征不同时间戳」的跨 split
    泄漏。返回 int64 编码而非字符串：CSE-CIC-IDS2018 有约 1600 万行，构造上千万个
    Python 字符串对象会浪费数 GB 内存并显著拖慢 np.unique/groupby。编码规则为
    ``file_code * 2**32 + local_id``（local_id 为时间桶或记录块编号），
    不同来源文件的相同编号不会冲突。
    """

    if config.group_key == "feature":
        return _feature_hash_group_ids(frame, feature_names, config)

    source = frame["_source_file"].astype(str).to_numpy()
    source_rows = frame["_source_row"].to_numpy(dtype=np.int64)
    file_codes, unique_files = pd.factorize(source, sort=True)
    file_codes = file_codes.astype(np.int64)
    if len(unique_files) >= (1 << 31):
        raise DatasetError("来源文件数量异常，无法安全编码 Group ID。")

    proxy_block = (source_rows // int(config.proxy_block_rows)).astype(np.int64)
    proxy = file_codes * (1 << 32) + proxy_block

    timestamps = (
        pd.to_datetime(frame["_timestamp"], errors="coerce")
        if "_timestamp" in frame.columns
        else pd.Series(pd.NaT, index=frame.index)
    )
    valid_mask = timestamps.notna().to_numpy()
    known_valid_fraction = (
        float(valid_mask[known_positions].mean()) if len(known_positions) else 0.0
    )
    all_files_have_timestamp = bool(self_timestamp_consistency(frame))
    use_timestamp = known_valid_fraction >= 0.999 and all_files_have_timestamp
    temporal_required = config.split_strategy == "temporal"

    if temporal_required:
        if not all_files_have_timestamp:
            raise ProtocolUnavailableError(
                "Temporal split 需要每个来源 CSV 都包含可靠 Timestamp；当前文件不足。"
                "禁止退回随机分层或代理分组并把它标成 temporal。"
            )
        if known_valid_fraction < 0.999:
            raise ProtocolUnavailableError(
                "Temporal split 需要已知样本 Timestamp 几乎全部可解析；"
                f"当前可解析比例={known_valid_fraction:.6f}。"
            )

    if use_timestamp:
        # pandas 2/3 的默认 datetime 分辨率可能是 us，不能假定为 ns。显式转换
        # 到 ns 后再换算 epoch seconds，避免所有时间落入同一桶。
        timestamp_ns = timestamps.astype("datetime64[ns]").astype("int64").to_numpy()
        epoch_seconds = timestamp_ns // 1_000_000_000
        bin_ids = epoch_seconds // int(config.group_time_bin_seconds)
        # NaT 会得到极端负值；缺失行回退到代理块编号（仍按来源文件分隔）。
        safe_bins = np.where(valid_mask, bin_ids, proxy_block).astype(np.int64)
        group_ids = file_codes * (1 << 32) + safe_bins
        group_type = (
            "source_file_plus_timestamp_bins"
            if valid_mask.all()
            else "timestamp_bins_with_proxy_for_missing_rows"
        )
    else:
        group_ids = proxy
        group_type = "source_file_plus_record_order_block_proxy"

    metadata = {
        "group_type": group_type,
        "group_id_encoding": "file_code * 2**32 + local_id (timestamp_bin or proxy_block)",
        "file_code_map": {int(index): str(name) for index, name in enumerate(unique_files)},
        "proxy_block_rows": int(config.proxy_block_rows),
        "time_bin_seconds": int(config.group_time_bin_seconds),
        "timestamp_available_in_all_files": all_files_have_timestamp,
        "known_timestamp_valid_fraction": known_valid_fraction,
        "session_metadata_available": False,
        "session_independence_guaranteed": False,
        "caveat": (
            "MachineLearningCSV 不含可验证会话 ID。即使使用时间分箱，"
            "也不能严格证明同一会话未跨训练/验证/测试；来源文件+连续记录块"
            "代理只能降低相邻重复流量泄漏风险。所有结果必须携带该限制说明。"
        )
        if group_type != "source_file_plus_timestamp_bins"
        else (
            "使用来源文件+时间分箱作为 Group ID；仍无法证明原始网络会话独立，"
            "因为数据是流量统计而非原始 pcap 会话。"
        ),
        "timestamp_column_present": all_files_have_timestamp,
    }
    return group_ids, metadata


def self_timestamp_consistency(frame: pd.DataFrame) -> bool:
    """检查每个来源文件是否都有若干可解析时间戳。"""

    if "_timestamp" not in frame.columns:
        return False
    timestamps = pd.to_datetime(frame["_timestamp"], errors="coerce")
    valid = timestamps.notna().to_numpy()
    if not valid.any():
        return False
    source_codes, unique_files = pd.factorize(frame["_source_file"].astype(str).to_numpy())
    n_files = max(len(unique_files), 1)
    file_counts = np.bincount(source_codes, minlength=n_files)
    valid_counts = np.bincount(source_codes[valid], minlength=n_files)
    return bool(np.all(valid_counts > 0) and np.all(file_counts > 0))


def _assignment_quality(
    counts: np.ndarray,
    group_sizes_by_split: np.ndarray,
    targets: np.ndarray,
    total_samples: int,
    ratios: np.ndarray,
) -> tuple[float, float, int]:
    """返回 (目标偏差, 样本比例偏差, 缺失最小样本数)。"""

    class_error = float(
        np.sum(((counts - targets) / np.maximum(targets, 1.0)) ** 2)
    )
    sample_error = float(
        np.sum(
            (
                (group_sizes_by_split / max(total_samples, 1) - ratios) ** 2
            )
        )
    )
    return class_error, sample_error, 0


def _repair_coverage(
    assignment: np.ndarray,
    group_counts: np.ndarray,
    group_sizes: np.ndarray,
    required_min: np.ndarray,
    ratios: np.ndarray,
    targets: np.ndarray,
    total_samples: int,
) -> np.ndarray:
    """在保持组不拆分的前提下，将少量组移动到缺少已知类别的 split。

    该操作只是为了满足最小可评估样本约束；最终报告仍给出真实比例与约束影响。
    """

    assignment = assignment.copy()
    num_groups = group_counts.shape[0]
    for _ in range(128):
        counts = np.zeros((3, group_counts.shape[1]), dtype=np.float64)
        sizes = np.zeros(3, dtype=np.float64)
        for split_index in range(3):
            members = assignment == split_index
            counts[split_index] = group_counts[members].sum(axis=0)
            sizes[split_index] = group_sizes[members].sum()
        missing = required_min - counts
        violations = [
            (split_index, class_index, int(deficit))
            for split_index in range(3)
            for class_index, deficit in enumerate(missing[split_index])
            if deficit > 0
        ]
        if not violations:
            return assignment
        split_index, class_index, _ = violations[0]
        best_group = None
        best_score = math.inf
        for group_index in range(num_groups):
            donor = int(assignment[group_index])
            if donor == split_index or group_counts[group_index, class_index] <= 0:
                continue
            donor_after = counts[donor] - group_counts[group_index]
            if np.any(donor_after < required_min[donor]):
                continue
            new_counts = counts.copy()
            new_sizes = sizes.copy()
            new_counts[donor] -= group_counts[group_index]
            new_sizes[donor] -= group_sizes[group_index]
            new_counts[split_index] += group_counts[group_index]
            new_sizes[split_index] += group_sizes[group_index]
            class_error = np.sum(
                ((new_counts - targets) / np.maximum(targets, 1.0)) ** 2
            )
            size_error = np.sum(
                ((new_sizes / max(total_samples, 1) - ratios) ** 2)
            )
            score = float(class_error + size_error)
            if score < best_score:
                best_score = score
                best_group = group_index
        if best_group is None:
            # 没有合法移动方案，交由调用方报错。
            break
        assignment[best_group] = split_index
    return assignment


def _local_search_refine(
    assignment: np.ndarray,
    group_counts: np.ndarray,
    group_sizes: np.ndarray,
    targets: np.ndarray,
    ratios: np.ndarray,
    required_min: np.ndarray,
    total_samples: int,
    rng: np.random.Generator,
    max_passes: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对贪心划分做组级局部搜索，使实际比例逼近 70/15/15。

    每次尝试把一个组从当前 split 移到另一个 split，只有当目标函数严格下降
    且移动后仍满足每类最小样本约束时才接受。目标函数同时考虑每类样本比例
    偏差与整体样本比例偏差，因此不会为了凑比例而破坏类别覆盖。
    """

    assignment = assignment.copy()
    num_groups = group_counts.shape[0]
    counts = np.zeros((3, group_counts.shape[1]), dtype=np.float64)
    sizes = np.zeros(3, dtype=np.float64)
    for split_index in range(3):
        members = assignment == split_index
        counts[split_index] = group_counts[members].sum(axis=0)
        sizes[split_index] = group_sizes[members].sum()

    def objective(current_counts: np.ndarray, current_sizes: np.ndarray) -> float:
        class_error = float(
            np.sum(
                (
                    (current_counts - targets) / np.maximum(targets, 1.0)
                )
                ** 2
            )
        )
        size_error = float(
            np.sum(
                ((current_sizes / max(total_samples, 1) - ratios) ** 2)
            )
        )
        return class_error + size_error

    current_objective = objective(counts, sizes)
    order = rng.permutation(num_groups)
    for _ in range(max_passes):
        improved = False
        for group_index in order:
            source = int(assignment[group_index])
            group_vector = group_counts[group_index]
            group_size = group_sizes[group_index]
            best_target = source
            best_objective = current_objective
            for target in range(3):
                if target == source:
                    continue
                new_counts = counts.copy()
                new_sizes = sizes.copy()
                new_counts[source] -= group_vector
                new_sizes[source] -= group_size
                new_counts[target] += group_vector
                new_sizes[target] += group_size
                if np.any(new_counts < required_min):
                    continue
                candidate = objective(new_counts, new_sizes)
                if candidate < best_objective - 1e-12:
                    best_objective = candidate
                    best_target = target
            if best_target != source:
                counts[source] -= group_vector
                sizes[source] -= group_size
                counts[best_target] += group_vector
                sizes[best_target] += group_size
                assignment[group_index] = best_target
                current_objective = best_objective
                improved = True
        if not improved:
            break
    return assignment, counts, sizes


def split_from_group_counts(
    group_counts: np.ndarray,
    num_classes: int,
    config: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """仅凭 group×class 计数矩阵完成严格 Group-aware 划分。

    与 ``_group_aware_split`` 使用完全相同的算法，但不需要行级数据，
    因此可在超低内存环境下（例如先做外存分组聚合）复用。
    返回 (每组的 split 编号, 审计信息)。
    """

    group_counts = np.asarray(group_counts, dtype=np.float64)
    if group_counts.ndim != 2 or group_counts.shape[1] != num_classes:
        raise ValueError("group_counts 形状与 num_classes 不匹配。")
    num_groups = group_counts.shape[0]
    if num_groups < 3:
        raise DatasetError(
            f"仅有 {num_groups} 个 Group，无法形成互斥 train/val/test。"
            "请检查来源/时间元数据或减小代理块大小。"
        )
    group_sizes = group_counts.sum(axis=1)
    total_per_class = group_counts.sum(axis=0)
    if np.any(total_per_class == 0):
        raise DatasetError("Group split 前有已知类别样本数为 0。")
    ratios = np.asarray(
        [config.train_ratio, config.val_ratio, config.test_ratio], dtype=np.float64
    )
    targets = ratios[:, None] * total_per_class[None, :]
    required_min = np.asarray(
        [
            [config.min_train_per_class] * num_classes,
            [config.min_val_per_class] * num_classes,
            [config.min_test_per_class] * num_classes,
        ],
        dtype=np.float64,
    )
    for class_index in range(num_classes):
        needed = int(required_min[:, class_index].sum())
        if total_per_class[class_index] < needed:
            raise DatasetError(
                f"类别 {class_index} 清洗后仅 {int(total_per_class[class_index])} 个样本，"
                f"少于 split 最小可评估要求 {needed}。"
            )
    rng = np.random.default_rng(config.seed)
    best_assignment: np.ndarray | None = None
    best_quality = math.inf
    best_counts: np.ndarray | None = None
    total_samples = int(group_sizes.sum())
    attempts = 32 if num_groups <= 2000 else (16 if num_groups <= 8000 else 8)
    local_passes = 40 if num_groups <= 2000 else (20 if num_groups <= 8000 else 10)
    for attempt in range(attempts):
        if attempt == 0:
            # 大组优先；同尺寸组用 seed 派生的随机键打破平局，保证不同 seed
            # 产生真正不同的划分。
            tie_break = rng.random(num_groups)
            order = np.lexsort((tie_break, -group_sizes))
        else:
            order = rng.permutation(num_groups)
        assignment = np.full(num_groups, -1, dtype=np.int8)
        counts = np.zeros((3, num_classes), dtype=np.float64)
        sizes = np.zeros(3, dtype=np.float64)
        for group_index in order:
            group_vector = group_counts[group_index]
            group_size = group_sizes[group_index]
            candidate_scores = np.empty(3, dtype=np.float64)
            for split_index in range(3):
                new_counts = counts[split_index] + group_vector
                new_size = sizes[split_index] + group_size
                class_error = np.sum(
                    (
                        (new_counts - targets[split_index])
                        / np.maximum(targets[split_index], 1.0)
                    )
                    ** 2
                )
                ratio_error = (
                    new_size / max(total_samples, 1) - ratios[split_index]
                ) ** 2
                candidate_scores[split_index] = class_error + 0.5 * ratio_error
            minimum = candidate_scores.min()
            tied = np.flatnonzero(
                np.isclose(candidate_scores, minimum, rtol=1e-12, atol=1e-12)
            )
            chosen = int(tied[rng.integers(0, len(tied))])
            assignment[group_index] = chosen
            counts[chosen] += group_vector
            sizes[chosen] += group_size
        assignment, counts, sizes = _local_search_refine(
            assignment,
            group_counts,
            group_sizes,
            targets,
            ratios,
            required_min,
            total_samples,
            rng,
            max_passes=local_passes,
        )
        assignment = _repair_coverage(
            assignment,
            group_counts,
            group_sizes,
            required_min,
            ratios,
            targets,
            total_samples,
        )
        counts = np.zeros((3, num_classes), dtype=np.float64)
        sizes = np.zeros(3, dtype=np.float64)
        for split_index in range(3):
            members = assignment == split_index
            counts[split_index] = group_counts[members].sum(axis=0)
            sizes[split_index] = group_sizes[members].sum()
        coverage_deficit = int(np.maximum(required_min - counts, 0).sum())
        class_error, ratio_error, _ = _assignment_quality(
            counts, sizes, targets, total_samples, ratios
        )
        quality = coverage_deficit * 1e9 + class_error + ratio_error
        if quality < best_quality:
            best_quality = quality
            best_assignment = assignment.copy()
            best_counts = counts.copy()
        if coverage_deficit == 0 and class_error + ratio_error < 1e-8:
            break

    if best_assignment is None or best_counts is None:
        raise DatasetError("Group split 未能产生任何候选分配。")
    if np.any(best_counts < required_min):
        deficit_details = {
            ["train", "val", "test"][split_index]: {
                str(class_index): int(
                    max(
                        0,
                        required_min[split_index, class_index]
                        - best_counts[split_index, class_index],
                    )
                )
                for class_index in range(num_classes)
                if best_counts[split_index, class_index]
                < required_min[split_index, class_index]
            }
            for split_index in range(3)
        }
        raise DatasetError(
            "严格 Group-aware Split 无法同时满足最小类别覆盖约束；"
            "禁止回退到随机分层并宣称无泄漏。"
            f" 诊断：{deficit_details}"
        )

    info = {
        "strategy": "group",
        "num_groups": int(num_groups),
        "assignment_attempts": attempts,
        "coverage_minimums": {
            "train_per_class": config.min_train_per_class,
            "val_per_class": config.min_val_per_class,
            "test_per_class": config.min_test_per_class,
        },
        "group_counts_per_class": {
            name: best_counts[index].astype(int).tolist()
            for index, name in enumerate(("train", "val", "test"))
        },
        "achieved": {
            name: {
                "n_samples": int(best_counts[index].sum()),
                "ratio": float(best_counts[index].sum() / max(total_samples, 1)),
                "target_ratio": {
                    "train": config.train_ratio,
                    "val": config.val_ratio,
                    "test": config.test_ratio,
                }[name],
            }
            for index, name in enumerate(("train", "val", "test"))
        },
    }
    return best_assignment, info


def _fast_feature_group_split(
    group_ids: Sequence[str],
    labels: np.ndarray,
    num_classes: int,
    config: ExperimentConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """特征哈希分组的快速分层划分（O(G log G)）。

    对每个已知类，把它的 Group 按随机键排序后按样本量切成 70/15/15。
    与 ``split_from_group_counts`` 的区别是不做多轮启发式搜索——在
    数百万个 Group 的规模下，逐组 Python 循环不可接受。每个 Group 仍然
    只属于一个 split，且各类比例精确可控。
    """

    unique_groups, codes = np.unique(np.asarray(group_ids), return_inverse=True)
    num_groups = len(unique_groups)
    if num_groups < 3:
        raise DatasetError(
            f"特征哈希仅产生 {num_groups} 个 Group，无法形成 train/val/test。"
        )
    counts = np.zeros((num_groups, num_classes), dtype=np.int64)
    np.add.at(counts, (codes, labels.astype(np.int64)), 1)
    group_class = counts.argmax(axis=1).astype(np.int64)
    multi_class = (counts > 0).sum(axis=1) > 1
    sizes = counts.sum(axis=1)

    rng = np.random.default_rng(config.seed)
    key = rng.random(num_groups)
    assignment = np.full(num_groups, -1, dtype=np.int8)
    ratios = np.asarray([config.train_ratio, config.val_ratio, config.test_ratio], dtype=np.float64)
    cuts = np.cumsum(ratios)[:-1]

    per_class_groups: dict[str, int] = {}
    for class_index in range(num_classes):
        members = np.flatnonzero(group_class == class_index)
        per_class_groups[str(class_index)] = int(members.size)
        if members.size < 3:
            raise DatasetError(
                f"类别索引 {class_index} 仅有 {members.size} 个唯一特征向量 Group，"
                "无法拆分 train/val/test。请把该类别移出已知集或调整协议。"
            )
        order = members[np.argsort(key[members], kind="stable")]
        class_counts = counts[order, class_index]
        cumulative = np.cumsum(class_counts)
        midpoint = cumulative - class_counts / 2.0
        assignment[order] = np.searchsorted(cuts * cumulative[-1], midpoint, side="right").astype(np.int8)

    positions: dict[str, np.ndarray] = {}
    for split_index, name in enumerate(("train", "val", "test")):
        positions[name] = np.flatnonzero(assignment[codes] == split_index)

    achieved_counts = np.zeros((3, num_classes), dtype=np.int64)
    for split_index in range(3):
        mask = assignment == split_index
        achieved_counts[split_index] = counts[mask].sum(axis=0)
    minimum = np.asarray(
        [config.min_train_per_class, config.min_val_per_class, config.min_test_per_class]
    )
    for split_index, name in enumerate(("train", "val", "test")):
        deficit = minimum[split_index] - achieved_counts[split_index]
        if np.any(deficit > 0):
            raise DatasetError(
                f"特征哈希划分后 {name} 的类别样本不足：{deficit.tolist()}。"
                "请减少 min_*_per_class 或调整协议。"
            )

    info = {
        "strategy": "feature_hash_stratified",
        "num_groups": int(num_groups),
        "groups_per_class": per_class_groups,
        "groups_with_conflicting_labels": int(multi_class.sum()),
        "achieved": {
            name: {
                "n_samples": int(positions[name].size),
                "ratio": float(positions[name].size / max(int(sizes.sum()), 1)),
                "target_ratio": float(ratios[index]),
            }
            for index, name in enumerate(("train", "val", "test"))
        },
        "class_counts": {
            name: achieved_counts[index].astype(int).tolist()
            for index, name in enumerate(("train", "val", "test"))
        },
    }
    return positions, info


def _group_aware_split(
    group_ids: Sequence[str],
    labels: np.ndarray,
    num_classes: int,
    config: ExperimentConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Group-aware 分层近似 70/15/15；组绝不跨 split。"""

    unique_groups, group_codes = np.unique(np.asarray(group_ids), return_inverse=True)
    num_groups = len(unique_groups)
    group_counts = np.zeros((num_groups, num_classes), dtype=np.float64)
    np.add.at(group_counts, (group_codes, labels.astype(np.int64)), 1.0)
    best_assignment, info = split_from_group_counts(
        group_counts, num_classes, config
    )

    positions: dict[str, np.ndarray] = {}
    for split_index, name in enumerate(("train", "val", "test")):
        positions[name] = np.flatnonzero(best_assignment[group_codes] == split_index)
    split_group_sets = {
        name: set(unique_groups[best_assignment == index])
        for index, name in enumerate(("train", "val", "test"))
    }
    overlaps = {
        "train_val": len(split_group_sets["train"] & split_group_sets["val"]),
        "train_test": len(split_group_sets["train"] & split_group_sets["test"]),
        "val_test": len(split_group_sets["val"] & split_group_sets["test"]),
    }
    if any(overlaps.values()):
        raise DataLeakageError(f"Group split 内部错误：Group 交集非零 {overlaps}")
    info["group_overlap"] = overlaps
    return positions, info


def _temporal_split(
    group_ids: Sequence[str],
    labels: np.ndarray,
    timestamps: pd.Series,
    num_classes: int,
    config: ExperimentConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """按时间顺序的 Group Block Split；只在时间元数据完整时执行。

    实现针对百万至千万行规模做了向量化：不再逐个 Group 做 O(N) 的布尔扫描。
    """

    group_array = np.asarray(group_ids)
    unique_groups, group_codes = np.unique(group_array, return_inverse=True)
    num_groups = len(unique_groups)
    if num_groups < 3:
        raise ProtocolUnavailableError(
            "时间顺序下少于 3 个 Group，无法执行 temporal split。"
        )

    ts_ns = pd.to_datetime(timestamps).astype("datetime64[ns]").astype("int64").to_numpy()
    if np.any(pd.isna(timestamps.to_numpy())):
        raise ProtocolUnavailableError("Temporal split 需要所有 Group 的时间戳均有效。")

    # 每个 Group 的最早时间：按 (group, time) 排序后取每组首元素。
    order_by_group = np.lexsort((ts_ns, group_codes))
    sorted_codes = group_codes[order_by_group]
    first_positions = np.searchsorted(sorted_codes, np.arange(num_groups), side="left")
    group_min_time = ts_ns[order_by_group][first_positions]
    group_order = np.argsort(group_min_time, kind="stable")

    # 每个 Group 的类别计数：np.add.at 一次性聚合，避免 O(G*N) 循环。
    group_class_counts = np.zeros((num_groups, num_classes), dtype=np.int64)
    np.add.at(group_class_counts, (group_codes, labels.astype(np.int64)), 1)
    ordered_counts = group_class_counts[group_order]

    cumulative = np.cumsum(ordered_counts, axis=0)
    total = cumulative[-1]
    total_samples = int(total.sum())
    target_train = config.train_ratio * total_samples
    target_val = (config.train_ratio + config.val_ratio) * total_samples
    cumulative_sizes = cumulative.sum(axis=1)
    train_boundary = int(np.argmin(np.abs(cumulative_sizes - target_train))) + 1
    val_boundary = int(np.argmin(np.abs(cumulative_sizes - target_val))) + 1
    if train_boundary < 1 or val_boundary <= train_boundary or val_boundary >= len(group_order):
        raise ProtocolUnavailableError(
            f"时间边界非法：groups={len(group_order)}, train_boundary={train_boundary}, "
            f"val_boundary={val_boundary}。"
        )
    split_group_indices = {
        "train": group_order[:train_boundary],
        "val": group_order[train_boundary:val_boundary],
        "test": group_order[val_boundary:],
    }
    positions: dict[str, np.ndarray] = {}
    required = {
        "train": config.min_train_per_class,
        "val": config.min_val_per_class,
        "test": config.min_test_per_class,
    }
    split_counts: dict[str, np.ndarray] = {}
    for name, selected in split_group_indices.items():
        selected_mask = np.isin(group_codes, selected)
        positions[name] = np.flatnonzero(selected_mask)
        split_counts[name] = np.bincount(
            labels[positions[name]], minlength=num_classes
        )[:num_classes]
        if np.any(split_counts[name] < required[name]):
            deficits = {
                int(class_index): int(required[name] - split_counts[name][class_index])
                for class_index in range(num_classes)
                if split_counts[name][class_index] < required[name]
            }
            raise ProtocolUnavailableError(
                f"Temporal split 的 {name} 部分无法满足最小类别覆盖 {deficits}。"
                "该协议在当前数据上不可执行，禁止静默改变类别或退回随机划分。"
            )
    overlaps = {
        pair: len(set(split_group_indices[a]) & set(split_group_indices[b]))
        for pair, (a, b) in {
            "train_val": ("train", "val"),
            "train_test": ("train", "test"),
            "val_test": ("val", "test"),
        }.items()
    }
    if any(overlaps.values()):
        raise DataLeakageError("Temporal Group 边界发生重叠。")
    return positions, {
        "strategy": "temporal",
        "num_groups": int(num_groups),
        "group_overlap": overlaps,
        "ordered_group_count": int(len(group_order)),
        "train_group_boundary": int(train_boundary),
        "val_group_boundary": int(val_boundary),
        "group_counts_per_class": {
            name: split_counts[name].astype(int).tolist()
            for name in ("train", "val", "test")
        },
        "first_group_time": str(pd.Timestamp(group_min_time[group_order[0]])),
        "last_group_time": str(pd.Timestamp(group_min_time[group_order[-1]])),
    }


def _random_reference_split(
    labels: np.ndarray, config: ExperimentConfig
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """随机分层对照；明确标记为可能含分组泄漏，不能作为主实验。"""

    indices = np.arange(labels.size)
    class_counts = np.bincount(labels, minlength=config.num_classes)
    if np.any(class_counts < 2):
        raise DatasetError("随机分层对照要求每个已知类至少有 2 个样本。")
    try:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=config.val_ratio + config.test_ratio,
            random_state=config.seed,
            stratify=labels,
        )
        relative_test_size = config.test_ratio / (config.val_ratio + config.test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=relative_test_size,
            random_state=config.seed + 1,
            stratify=labels[temp_idx],
        )
    except ValueError as exc:
        raise DatasetError(f"随机分层对照划分失败：{exc}") from exc
    positions = {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }
    required = {
        "train": config.min_train_per_class,
        "val": config.min_val_per_class,
        "test": config.min_test_per_class,
    }
    split_counts: dict[str, np.ndarray] = {}
    for name, subset in positions.items():
        counts = np.bincount(labels[subset], minlength=config.num_classes)[: config.num_classes]
        split_counts[name] = counts
        if np.any(counts < required[name]):
            raise DatasetError(f"随机参考划分的 {name} 不满足最小类别样本要求。")
    return positions, {
        "strategy": "random",
        "reference_only": True,
        "leakage_risk": "HIGH_EXPECTED_GROUP_OVERLAP",
        "group_overlap_not_enforced": True,
        "group_counts_per_class": {
            name: split_counts[name].astype(int).tolist()
            for name in ("train", "val", "test")
        },
        "note": (
            "random_split_reference 忽略来源/时间 Group，可能把高度相关流量放入"
            "不同 split。只能作为划分敏感性对照，不能宣称无泄漏。"
        ),
    }


def _exact_duplicate_intersection_count(
    feature_frame_a: pd.DataFrame,
    feature_frame_b: pd.DataFrame,
    features: Sequence[str],
) -> int:
    """精确计算两个特征矩阵的交集行数（先哈希筛选，再精确 merge）。"""

    if len(feature_frame_a) == 0 or len(feature_frame_b) == 0:
        return 0
    hash_a = np.asarray(
        pd.util.hash_pandas_object(feature_frame_a[list(features)], index=False)
    )
    hash_b = np.asarray(
        pd.util.hash_pandas_object(feature_frame_b[list(features)], index=False)
    )
    common = np.intersect1d(np.unique(hash_a), np.unique(hash_b))
    if common.size == 0:
        return 0
    candidates_a = feature_frame_a.loc[
        np.isin(hash_a, common), list(features)
    ].drop_duplicates()
    candidates_b = feature_frame_b.loc[
        np.isin(hash_b, common), list(features)
    ].drop_duplicates()
    if candidates_a.empty or candidates_b.empty:
        return 0
    merged = candidates_a.merge(candidates_b, how="inner", on=list(features))
    return int(len(merged))


# ---------------------------------------------------------------------------
# 主数据模块
# ---------------------------------------------------------------------------


def _merge_counts(target: dict[str, int], source: Mapping[str, int]) -> None:
    for key, value in source.items():
        target[str(key)] = target.get(str(key), 0) + int(value)


class CICIDSDataModule:
    """读取、审计、隔离、分组划分并拟合训练专用预处理器。"""

    def __init__(self, config: ExperimentConfig, logger: Any | None = None) -> None:
        self.config = config
        self.logger = logger

    def _log(self, message: str, level: str = "info") -> None:
        if self.logger is not None:
            getattr(self.logger, level)(message)

    def prepare(self) -> PreparedData:
        config = self.config
        if config.smoke_test:
            ensure_synthetic_dataset(config.data_dir, config)
            self._log(
                "SYNTHETIC_SMOKE_TEST：使用合成数据验证流程，不得作为 CICIDS2017 结果。",
                "warning",
            )
        if set(config.known_classes) & set(config.unknown_classes):
            raise DataLeakageError("配置中的已知类与未知类重叠。")
        unknown_set = set(config.unknown_classes)

        files = discover_csv_files(config.data_dir)
        self._log(f"发现 {len(files)} 个 CSV：{[path.name for path in files]}")
        infos = [inspect_csv_header(path) for path in files]

        if config.split_strategy == "temporal":
            missing_timestamp = [info.path.name for info in infos if info.timestamp_index is None]
            if missing_timestamp:
                raise ProtocolUnavailableError(
                    "Temporal split 不可执行：以下文件缺少 Timestamp 列 "
                    f"{missing_timestamp}。不会静默退回其他划分。"
                )

        available_by_group: dict[str, set[str]] = {group: set() for group in GROUP_ORDER}
        for info in infos:
            for canonical in info.canonical_to_indices:
                group = FEATURE_TO_GROUP.get(canonical)
                if group is not None:
                    available_by_group[group].add(canonical)
        if config.include_destination_port and any(
            "Destination Port" in info.canonical_to_indices for info in infos
        ):
            available_by_group["direction"].add("Destination Port")
        schema, schema_audit = build_feature_schema(
            available_by_group, include_destination_port=config.include_destination_port
        )
        if schema.missing_groups and not config.allow_missing_groups:
            raise DatasetError(
                f"完全缺失语义组 {list(schema.missing_groups)}。严格模式默认禁止；"
                "若确认研究需要，请显式启用 --allow-missing-groups 并使用可学习"
                "缺失 Token。"
            )
        self._log(
            f"特征 Schema：input_dim={schema.input_dim}, group_dims={schema.group_dims}, "
            f"hash={schema.feature_hash[:16]}..."
        )

        raw_frames: list[pd.DataFrame] = []
        file_audits: list[dict[str, Any]] = []
        aggregated: dict[str, Any] = {
            "rows_read": 0,
            "rows_with_missing_label": 0,
            "rows_with_unrecognized_label": 0,
            "rows_with_configured_excluded_label": 0,
            "rows_retained": 0,
            "raw_label_counts": {},
            "unrecognized_labels": {},
            "configured_excluded_label_counts": {},
            "duplicate_column_conflict_rows_all": 0,
            "duplicate_column_conflict_rows_retained": 0,
            "timestamp_parsed": 0,
            "timestamp_missing_or_invalid": 0,
            "coercion_counts": {feature: 0 for feature in schema.feature_names},
            "inf_counts": {feature: 0 for feature in schema.feature_names},
            "nan_counts_after_inf": {feature: 0 for feature in schema.feature_names},
            "negative_counts": {feature: 0 for feature in schema.feature_names},
            "nonnumeric_examples": {feature: [] for feature in schema.feature_names},
        }
        for info in infos:
            frame, stats = read_and_clean_csv(
                info,
                schema,
                config.known_classes,
                config.unknown_classes,
                config,
            )
            file_audits.append(stats)
            for key in (
                "rows_read",
                "rows_with_missing_label",
                "rows_with_unrecognized_label",
                "rows_with_configured_excluded_label",
                "rows_retained",
                "duplicate_column_conflict_rows_all",
                "duplicate_column_conflict_rows_retained",
                "timestamp_parsed",
                "timestamp_missing_or_invalid",
            ):
                aggregated[key] += int(stats.get(key, 0))
            _merge_counts(aggregated["raw_label_counts"], stats["raw_label_counts"])
            _merge_counts(aggregated["unrecognized_labels"], stats["unrecognized_labels"])
            _merge_counts(
                aggregated["configured_excluded_label_counts"],
                stats["configured_excluded_label_counts"],
            )
            for feature in schema.feature_names:
                aggregated["coercion_counts"][feature] += int(
                    stats["coercion_counts"].get(feature, 0)
                )
                aggregated["inf_counts"][feature] += int(
                    stats["inf_counts"].get(feature, 0)
                )
                aggregated["nan_counts_after_inf"][feature] += int(
                    stats["nan_counts_after_inf"].get(feature, 0)
                )
                aggregated["negative_counts"][feature] += int(
                    stats["negative_counts"].get(feature, 0)
                )
                existing_examples = aggregated["nonnumeric_examples"][feature]
                for sample in stats["nonnumeric_examples"].get(feature, []):
                    if sample not in existing_examples and len(existing_examples) < 8:
                        existing_examples.append(sample)
            if not frame.empty:
                raw_frames.append(frame)

        if not raw_frames:
            raise DatasetError(
                "所有 CSV 中都没有属于当前协议的已知/未知类别样本。"
                f"配置 known={list(config.known_classes)}, "
                f"unknown={list(config.unknown_classes)}。"
            )
        frame = pd.concat(raw_frames, ignore_index=True)
        self._log(
            f"读取完成：读取行={aggregated['rows_read']}, "
            f"协议保留行={len(frame)}"
        )

        if aggregated["duplicate_column_conflict_rows_retained"] > 0:
            if config.duplicate_conflict_policy == "error":
                raise DatasetError(
                    "重复列值存在冲突。为安全起见已拒绝继续，"
                    "请检查 CSV 表头或显式选择 drop 策略并记录。"
                )
            conflict_rows = int(frame["_duplicate_column_conflict"].sum())
            frame = frame.loc[~frame["_duplicate_column_conflict"]].copy()
            self._log(
                f"重复列值冲突导致删除 {conflict_rows} 行（已写入审计）。",
                "warning",
            )
        frame = frame.drop(columns=["_duplicate_column_conflict"])
        frame = frame.reset_index(drop=True)

        # 特征级去重与冲突标签报告（任何类别进入 Split 之前）。
        frame, dedup_audit = deduplicate_and_report(
            frame,
            schema.feature_names,
            conflict_policy=config.duplicate_conflict_policy,
            key_columns=[*schema.feature_names, "_source_file", "_timestamp"],
        )

        known_set = set(config.known_classes)
        unknown_set = set(config.unknown_classes)
        canonical_labels = frame["_label_canonical"].astype(str)
        known_mask = canonical_labels.isin(known_set).to_numpy(dtype=bool)
        unknown_mask = canonical_labels.isin(unknown_set).to_numpy(dtype=bool)
        if not known_mask.any():
            raise DatasetError("没有任何已知类别样本，无法训练。")
        unaccounted = ~(known_mask | unknown_mask)
        if unaccounted.any():
            raise RuntimeError(
                "内部错误：去重后存在未隔离的标签样本；禁止继续。"
            )
        known_positions = np.flatnonzero(known_mask)
        unknown_positions = np.flatnonzero(unknown_mask)
        label_to_index = {label: index for index, label in enumerate(config.known_classes)}
        known_labels = np.asarray(
            [label_to_index[label] for label in canonical_labels.iloc[known_positions]],
            dtype=np.int64,
        )

        class_counts_after_dedup = {
            label: int((canonical_labels == label).sum()) for label in config.known_classes
        }
        missing_known = [label for label, count in class_counts_after_dedup.items() if count == 0]
        if missing_known:
            raise DatasetError(
                f"本协议要求的已知类别在清洗后没有样本：{missing_known}。"
                "禁止删除类别或把它静默并入其他类别。"
            )
        unknown_counts_after_dedup = {
            label: int((canonical_labels == label).sum()) for label in config.unknown_classes
        }

        group_ids, group_metadata = _build_group_ids(
            frame, known_positions, config, schema.feature_names
        )
        if config.split_strategy == "group":
            if config.group_key == "feature":
                local_positions, split_info = _fast_feature_group_split(
                    group_ids[known_positions],
                    known_labels,
                    config.num_classes,
                    config,
                )
            else:
                local_positions, split_info = _group_aware_split(
                    group_ids[known_positions],
                    known_labels,
                    config.num_classes,
                    config,
                )
        elif config.split_strategy == "temporal":
            timestamps = pd.to_datetime(frame["_timestamp"], errors="coerce")
            local_positions, split_info = _temporal_split(
                group_ids[known_positions],
                known_labels,
                timestamps.iloc[known_positions].reset_index(drop=True),
                config.num_classes,
                config,
            )
        elif config.split_strategy == "random":
            local_positions, split_info = _random_reference_split(
                known_labels, config
            )
            split_info.update(
                {
                    "group_metadata_for_audit": group_metadata,
                    "result_label": "random_split_reference",
                }
            )
        else:
            raise ValueError(f"未知 split_strategy：{config.split_strategy}")

        global_split_positions: dict[str, np.ndarray] = {}
        for name in ("train", "val", "test"):
            local = local_positions[name]
            global_positions = np.sort(known_positions[local])
            global_split_positions[name] = global_positions
            if global_positions.size == 0:
                raise DatasetError(f"{name} split 为空。")
        global_split_positions["unknown_test"] = np.sort(unknown_positions)

        # ---------- 划分/类别隔离/重复审计 ----------
        split_label_counts: dict[str, dict[str, int]] = {}
        achieved_ratios: dict[str, dict[str, float]] = {}
        total_known = int(known_positions.size)
        for name in ("train", "val", "test"):
            positions = global_split_positions[name]
            labels = known_labels[
                np.searchsorted(known_positions, positions)
            ]
            counts = np.bincount(labels, minlength=config.num_classes)[: config.num_classes]
            split_label_counts[name] = {
                label: int(counts[index]) for index, label in enumerate(config.known_classes)
            }
            achieved_ratios[name] = {
                "n_samples": int(positions.size),
                "ratio": float(positions.size / total_known) if total_known else 0.0,
                "target_ratio": {
                    "train": config.train_ratio,
                    "val": config.val_ratio,
                    "test": config.test_ratio,
                }[name],
            }
        unknown_count_by_class = {
            label: int((canonical_labels.iloc[unknown_positions] == label).sum())
            for label in config.unknown_classes
        }

        split_sets = {
            name: set(global_split_positions[name].tolist()) for name in ("train", "val", "test")
        }
        index_overlap = {
            "train_val": len(split_sets["train"] & split_sets["val"]),
            "train_test": len(split_sets["train"] & split_sets["test"]),
            "val_test": len(split_sets["val"] & split_sets["test"]),
            "known_unknown": len(
                (split_sets["train"] | split_sets["val"] | split_sets["test"])
                & set(unknown_positions.tolist())
            ),
        }
        if any(index_overlap.values()):
            raise DataLeakageError(f"数据索引交集非零：{index_overlap}")

        group_overlap: dict[str, int] = {}
        group_sets = {
            name: set(np.asarray(group_ids)[global_split_positions[name]].tolist())
            for name in ("train", "val", "test")
        }
        group_overlap = {
            "train_val": len(group_sets["train"] & group_sets["val"]),
            "train_test": len(group_sets["train"] & group_sets["test"]),
            "val_test": len(group_sets["val"] & group_sets["test"]),
        }
        if config.split_strategy in {"group", "temporal"} and any(group_overlap.values()):
            raise DataLeakageError(
                f"严格 Group/Temporal Split 的 Group 交集非零：{group_overlap}。"
                "实验必须终止。"
            )
        if config.split_strategy == "random" and any(group_overlap.values()):
            self._log(
                f"random_split_reference 检测到组交集 {group_overlap}；"
                "这是明确允许但不可用于无泄漏结论的对照条件。",
                "warning",
            )

        # 精确重复记录审计：去重键 = 模型特征 + 来源文件 + 时间戳。
        # 不同时刻的相同流量模板属于不同事件，不视为重复记录；同一记录被严格
        # 去重后不可能跨 split。
        record_key = [*schema.feature_names, "_source_file", "_timestamp"]
        record_frame = frame[record_key]
        duplicate_intersections: dict[str, int] = {}
        for name_a, name_b in (("train", "val"), ("train", "test"), ("val", "test")):
            duplicate_intersections[f"{name_a}_{name_b}"] = _exact_duplicate_intersection_count(
                record_frame.iloc[global_split_positions[name_a]],
                record_frame.iloc[global_split_positions[name_b]],
                record_key,
            )
        duplicate_intersections["known_unknown"] = _exact_duplicate_intersection_count(
            record_frame.iloc[np.sort(np.concatenate([
                global_split_positions["train"],
                global_split_positions["val"],
                global_split_positions["test"],
            ]))],
            record_frame.iloc[unknown_positions],
            record_key,
        )
        if any(duplicate_intersections.values()):
            raise DataLeakageError(
                f"数据划分之间存在精确重复记录：{duplicate_intersections}。"
            )

        training_labels = known_labels[
            np.searchsorted(known_positions, global_split_positions["train"])
        ]
        unknown_in_training = int(np.sum(training_labels < 0))
        if unknown_in_training != 0:
            raise DataLeakageError("训练集中出现 Unknown(-1) 标签。")
        if any(known_counts == 0 for known_counts in split_label_counts["train"].values()):
            raise DatasetError("训练集存在零样本已知类别。")
        unknown_in_known_splits = int(
            canonical_labels.iloc[
                np.concatenate(
                    [
                        global_split_positions["train"],
                        global_split_positions["val"],
                        global_split_positions["test"],
                    ]
                )
            ].isin(unknown_set).sum()
        )
        if unknown_in_known_splits != 0:
            raise DataLeakageError("未知类别样本进入已知 train/val/test。")

        leakage_audit = {
            "split_strategy": config.split_strategy,
            "split_seed": config.seed,
            "index_overlap": index_overlap,
            "group_overlap": group_overlap,
            "exact_duplicate_feature_overlap": duplicate_intersections,
            "exact_duplicate_key": record_key,
            "duplicate_scope": "record_level_features_plus_source_and_timestamp",
            "feature_only_duplicate_note": (
                "不同时刻可能产生完全相同的 71 维流量模板（尤其 SlowHTTPTest / "
                "FTP-BruteForce）。它们属于不同网络事件，按记录级键去重后仍可能"
                "跨 split 出现相同特征向量，因此不作为泄漏断言；同一记录"
                "（特征+来源+时间戳）跨 split 会被硬性拦截。"
            ),
            "unknown_in_training": unknown_in_training,
            "unknown_in_known_splits": unknown_in_known_splits,
            "strict_group_disjoint": config.split_strategy != "random",
            "group_disjoint_assertion_passed": (
                all(value == 0 for value in group_overlap.values())
                if config.split_strategy in {"group", "temporal"}
                else None
            ),
            "random_reference_leakage_warning": (
                "random_split_reference 不保证 Group 独立，可能高估泛化性能。"
                if config.split_strategy == "random"
                else None
            ),
            "all_required_checks_passed": bool(
                all(value == 0 for value in index_overlap.values())
                and all(value == 0 for value in duplicate_intersections.values())
                and (config.split_strategy not in {"group", "temporal"} or all(
                    value == 0 for value in group_overlap.values()
                ))
            ),
        }
        if not leakage_audit["all_required_checks_passed"]:
            raise DataLeakageError(f"防泄漏审计未通过：{leakage_audit}")

        # ---------- 仅用已知训练集拟合预处理 ----------
        raw_features = frame[list(schema.feature_names)].to_numpy(dtype=np.float32, copy=True)
        if np.isinf(raw_features).any():
            raise RuntimeError("内部错误：特征数组仍包含 Inf。")
        X_train_raw = raw_features[global_split_positions["train"]]
        preprocessor, _ = FeaturePreprocessor.fit(
            X_train_raw, schema.feature_names, config
        )
        transform_reports: dict[str, Any] = {}
        split_arrays: dict[str, np.ndarray] = {}
        split_loop = ("train", "val", "test", "unknown_test")
        if not config.materialize_test_splits:
            split_loop = ("train", "val")
        for name in split_loop:
            split_name_for_log = (
                "known_train" if name == "train" else
                "known_val" if name == "val" else
                "known_test" if name == "test" else "unknown_test"
            )
            transformed, report = preprocessor.transform(
                raw_features[global_split_positions[name]], split_name_for_log
            )
            transform_reports[split_name_for_log] = report
            split_arrays[split_name_for_log] = transformed

        if config.materialize_test_splits:
            y_test = known_labels[
                np.searchsorted(known_positions, global_split_positions["test"])
            ].astype(np.int64)
            y_unknown_names = canonical_labels.iloc[unknown_positions].to_numpy(dtype=object)
            x_known_test = split_arrays["known_test"]
            x_unknown_test = split_arrays["unknown_test"]
        else:
            y_test = np.empty(0, dtype=np.int64)
            y_unknown_names = np.empty(0, dtype=object)
            x_known_test = np.empty((0, schema.input_dim), dtype=np.float32)
            x_unknown_test = np.empty((0, schema.input_dim), dtype=np.float32)

        y_train = known_labels[
            np.searchsorted(known_positions, global_split_positions["train"])
        ].astype(np.int64)
        y_val = known_labels[
            np.searchsorted(known_positions, global_split_positions["val"])
        ].astype(np.int64)
        if config.materialize_test_splits:
            observed_unknown = set(map(str, np.unique(y_unknown_names)))
            unexpected_unknown = observed_unknown - set(config.unknown_classes)
            if unexpected_unknown:
                raise DatasetError(
                    f"未知测试集出现未配置的未知类别：{sorted(unexpected_unknown)}。"
                    "禁止静默扩展开集类别。"
                )

        class_counts = {
            "raw_after_cleaning": class_counts_after_dedup,
            "unknown_after_cleaning": unknown_counts_after_dedup,
            "unknown_test_by_class": unknown_count_by_class,
            "split_by_class": split_label_counts,
            "train_total": int(y_train.size),
            "val_total": int(y_val.size),
            "known_test_total": int(sum(split_label_counts["test"].values())),
            "unknown_test_total": int(sum(unknown_count_by_class.values())),
            "classes_evaluable": {
                "known_train": all(v > 0 for v in split_label_counts["train"].values()),
                "known_val": all(v > 0 for v in split_label_counts["val"].values()),
                "known_test": all(v > 0 for v in split_label_counts["test"].values()),
                "unknown_test": {label: count > 0 for label, count in unknown_count_by_class.items()},
            },
        }

        group_ids_all = np.asarray(group_ids)
        manifest_split = np.full(len(frame), "unknown", dtype=object)
        for name in ("train", "val", "test"):
            manifest_split[global_split_positions[name]] = name
        manifest_split[global_split_positions["unknown_test"]] = "unknown_test"
        known_index_all = np.full(len(frame), -1, dtype=np.int64)
        for index, label in enumerate(config.known_classes):
            known_index_all[(canonical_labels == label).to_numpy()] = index
        manifest = pd.DataFrame(
            {
                "row_id": frame["_row_id"].to_numpy(dtype=np.int64),
                "source_file": frame["_source_file"].astype(str).to_numpy(),
                "source_row": frame["_source_row"].to_numpy(dtype=np.int64),
                "label": canonical_labels.to_numpy(dtype=object),
                "known_index": known_index_all,
                "split": manifest_split,
                # 编码为 file_code*2**32 + local_id，避免为上千万行创建字符串对象。
                "group_id_code": group_ids_all.astype(np.int64),
            }
        )
        split_source_rows = {
            name: frame["_source_row"].to_numpy(dtype=np.int64)[positions]
            for name, positions in global_split_positions.items()
        }
        split_row_ids = {
            name: frame["_row_id"].to_numpy(dtype=np.int64)[positions]
            for name, positions in global_split_positions.items()
        }

        split_audit = {
            **split_info,
            "requested_ratios": {
                "train": config.train_ratio,
                "val": config.val_ratio,
                "test": config.test_ratio,
            },
            "achieved": achieved_ratios,
            "split_seed": config.seed,
            "n_known_total": total_known,
            "n_unknown_test_total": int(unknown_positions.size),
            "class_counts": split_label_counts,
            "unknown_test_counts": unknown_count_by_class,
            "precise_duplicate_group_overlap_zero": (
                all(value == 0 for value in group_overlap.values())
                if config.split_strategy in {"group", "temporal"}
                else False
            ),
            "split_positions_reference": (
                "去重与冲突清理后保留行（已知+未知）的位置；"
                "split_indices.npz 与 data_split_manifest.csv 保存完整映射。"
            ),
        }
        if config.split_strategy != "random":
            caveat = group_metadata.get("caveat")
        else:
            caveat = (
                "random_split_reference 忽略组结构，存在高度相关流量跨 split 风险；"
                "不得与严格 Group 实验合并报告。"
            )

        audit: dict[str, Any] = {
            "dataset": "CICIDS2017" if not config.is_synthetic else "SYNTHETIC_SMOKE_TEST",
            "data_source": config.data_source,
            "source_files": [str(path) for path in files],
            "file_audits": file_audits,
            "raw_rows_read": int(aggregated["rows_read"]),
            "rows_with_missing_label": int(aggregated["rows_with_missing_label"]),
            "rows_with_unrecognized_label": int(
                aggregated["rows_with_unrecognized_label"]
            ),
            "rows_with_configured_excluded_label": int(
                aggregated["rows_with_configured_excluded_label"]
            ),
            "raw_label_counts": aggregated["raw_label_counts"],
            "unrecognized_labels": aggregated["unrecognized_labels"],
            "configured_excluded_label_counts": aggregated[
                "configured_excluded_label_counts"
            ],
            "duplicate_columns": {
                "file_audits": [
                    {
                        "file": item["file"],
                        "duplicate_column_groups": item["duplicate_column_groups"],
                        "conflict_rows_all": item[
                            "duplicate_column_conflict_rows_all"
                        ],
                        "conflict_rows_retained": item[
                            "duplicate_column_conflict_rows_retained"
                        ],
                    }
                    for item in file_audits
                ],
                "conflict_rows_removed": int(
                    aggregated["duplicate_column_conflict_rows_retained"]
                ),
            },
            "ungrouped_headers": {
                info.path.name: list(info.ungrouped_headers) for info in infos
            },
            "excluded_identifier_fields_found": {
                info.path.name: list(info.excluded_headers) for info in infos
            },
            "feature_audit": {
                **schema_audit,
                "coercion_counts": aggregated["coercion_counts"],
                "inf_counts": aggregated["inf_counts"],
                "nan_counts_after_inf": aggregated["nan_counts_after_inf"],
                "negative_counts": aggregated["negative_counts"],
                "nonnumeric_examples": aggregated["nonnumeric_examples"],
                "constant_features_after_dedup": [
                    feature
                    for feature in schema.feature_names
                    if int(frame[feature].nunique(dropna=False)) <= 1
                ],
                "log1p_reasons": preprocessor.log1p_reasons,
                "log1p_features": [
                    feature
                    for feature, selected in zip(
                        schema.feature_names, preprocessor.log1p_mask
                    )
                    if selected
                ],
            },
            "deduplication": dedup_audit,
            "known_classes": list(config.known_classes),
            "unknown_classes": list(config.unknown_classes),
            "known_class_to_index": label_to_index,
            "unknown_label_id": -1,
            "class_counts": class_counts,
            "unknown_isolation": {
                "unknown_never_in_train": True,
                "unknown_never_in_val": True,
                "unknown_never_used_for_scaler": True,
                "unknown_never_used_for_prototypes": True,
                "unknown_never_used_for_threshold_calibration": True,
                "unknown_never_used_for_early_stopping": True,
                "verified_counts": {
                    "train_unknown": 0,
                    "val_unknown": 0,
                    "known_test_unknown": 0,
                    "unknown_test_only": int(unknown_positions.size),
                },
            },
            "grouping": group_metadata,
            "split": split_audit,
            "leakage_audit": leakage_audit,
            "preprocessing": {
                **preprocessor.to_dict(),
                "transform_reports": transform_reports,
                "fit_only_on": "known_train",
            },
            "warnings": [
                caveat,
                "MachineLearningCSV 本身不含可靠 pcap 会话 ID；"
                "Group-aware 划分降低但不能证明完全消除会话级相关性。",
                "Random Stratified 仅是对照 reference，结果标签为 "
                "random_split_reference。",
            ],
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic
                else None
            ),
        }

        prepared = PreparedData(
            schema=schema,
            preprocessor=preprocessor,
            X_train=split_arrays["known_train"],
            y_train=y_train,
            X_val=split_arrays["known_val"],
            y_val=y_val,
            X_known_test=x_known_test,
            y_known_test=y_test,
            X_unknown_test=x_unknown_test,
            y_unknown_names=y_unknown_names,
            split_positions=global_split_positions,
            known_classes=tuple(config.known_classes),
            unknown_classes=tuple(config.unknown_classes),
            class_counts=class_counts,
            manifest=manifest,
            audit=audit,
            config=config,
            split_source_rows=split_source_rows,
            split_row_ids=split_row_ids,
        )
        self._log(
            f"划分完成：train={y_train.size}, val={y_val.size}, "
            f"known_test={y_test.size}, unknown_test={y_unknown_names.size}; "
            f"feature_hash={schema.feature_hash[:16]}..."
        )
        return prepared

    def materialize_test_splits(self, prepared: PreparedData) -> PreparedData:
        """在冻结训练/校准包之后，物化已知与未知测试特征。"""

        expected_known = int(prepared.class_counts.get("known_test_total", 0))
        expected_unknown = int(prepared.class_counts.get("unknown_test_total", 0))
        if prepared.X_known_test.shape[0] >= expected_known and prepared.X_unknown_test.shape[0] >= expected_unknown:
            if expected_known == 0 or prepared.X_known_test.shape[0] == expected_known:
                return prepared
        config = replace(prepared.config, materialize_test_splits=True)
        full = CICIDSDataModule(config, self.logger).prepare()
        if full.schema.feature_hash != prepared.schema.feature_hash:
            raise DataLeakageError("物化测试集时特征 Schema 哈希不一致。")
        if not np.array_equal(full.split_positions["train"], prepared.split_positions["train"]):
            raise DataLeakageError("物化测试集时训练划分索引不一致。")
        prepared.X_known_test = full.X_known_test
        prepared.y_known_test = full.y_known_test
        prepared.X_unknown_test = full.X_unknown_test
        prepared.y_unknown_names = full.y_unknown_names
        return prepared


def load_prepared_artifacts(path: Path) -> dict[str, Any]:
    """辅助读取预处理 JSON，不用于训练期拟合。"""

    import json as _json

    with Path(path).open("r", encoding="utf-8") as handle:
        return _json.load(handle)


# ---------------------------------------------------------------------------
# 合成 Smoke Test 数据
# ---------------------------------------------------------------------------

SYNTHETIC_GENERATION_SEED = 20261019
SYNTHETIC_FILE_COUNT = 6
SYNTHETIC_MARKER = "PGE_PROTONET_SYNTHETIC_SMOKE_DATA_V1"


def _synthetic_class_values(
    rng: np.random.Generator,
    class_signal: np.ndarray,
    group_layout: Mapping[str, np.ndarray],
    projection: Mapping[str, np.ndarray],
    file_shift: np.ndarray,
) -> np.ndarray:
    total_dim = int(sum(len(indices) for indices in group_layout.values()))
    values = rng.normal(0.0, 0.18, size=total_dim) + file_shift
    for group, indices in group_layout.items():
        if len(indices) == 0:
            continue
        values[indices] += projection[group] @ class_signal
    return values


def ensure_synthetic_dataset(directory: Path, config: ExperimentConfig) -> Path:
    """创建能跑通完整流程的合成 CICIDS 风格 CSV。

    该数据仅用于验证代码路径。未知类通过明显分布偏移生成，但不对其检测效果
    作任何科学声明。
    """

    directory = Path(directory)
    marker_path = directory / "synthetic_marker.json"
    directory.mkdir(parents=True, exist_ok=True)
    existing_csv = list(directory.glob("*.csv"))
    if existing_csv and not marker_path.exists():
        raise DatasetError(
            f"合成数据目录 {directory} 中已有非本工具生成的 CSV。为避免混入，"
            "请清空该专用目录或改用其他 --data-dir。"
        )
    if marker_path.exists():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("marker") != SYNTHETIC_MARKER:
            raise DatasetError(f"合成数据目录标记不匹配：{marker_path}")
        for path in existing_csv:
            path.unlink()

    rng = np.random.default_rng(SYNTHETIC_GENERATION_SEED)
    generation_features = list(CANONICAL_FEATURES)
    group_layout: dict[str, np.ndarray] = {
        group: np.asarray(
            [
                generation_features.index(feature)
                for feature in GROUP_FEATURES[group]
                if feature in generation_features
            ],
            dtype=np.int64,
        )
        for group in GROUP_ORDER
    }
    projection: dict[str, np.ndarray] = {}
    for group_index, group in enumerate(GROUP_ORDER):
        size = len(group_layout[group])
        basis = rng.normal(0.0, 1.0, size=(size, 2))
        # 固定 2D 方向，使已知类在各组中沿同一条环形流形分布。
        angle = 2.0 * math.pi * group_index / len(GROUP_ORDER)
        basis = basis * 0.55 + np.asarray([[math.cos(angle), math.sin(angle)]]) * 0.8
        projection[group] = basis
    feature_scale = rng.uniform(0.8, 1.8, size=len(generation_features))
    feature_scale_log = np.log(feature_scale)

    known_classes = list(config.known_classes)
    unknown_classes = list(config.unknown_classes)
    files = SYNTHETIC_FILE_COUNT
    known_per_file = math.ceil(config.smoke_samples_per_class / files)
    unknown_per_file = math.ceil(config.smoke_unknown_samples_per_class / files)
    label_display = {
        "Web Attack-Brute Force": "Web Attack – Brute Force",
        "Web Attack-XSS": "Web Attack – XSS",
        "Web Attack-Sql Injection": "Web Attack – Sql Injection",
        "BENIGN": "BENIGN",
    }

    for file_index in range(files):
        rows: list[dict[str, Any]] = []
        file_shift = rng.normal(0.0, 0.08, size=len(generation_features))
        for class_index, label in enumerate(known_classes):
            theta = 2.0 * math.pi * class_index / max(len(known_classes), 1)
            class_signal = np.asarray([math.cos(theta), math.sin(theta)]) * 1.45
            for _ in range(known_per_file):
                log_values = (
                    _synthetic_class_values(
                        rng, class_signal, group_layout, projection, file_shift
                    )
                    + feature_scale_log
                )
                values = np.exp(np.clip(log_values, -5.0, 6.0))
                row = {feature: float(value) for feature, value in zip(generation_features, values)}
                row["Protocol"] = 6.0 if (class_index + file_index) % 3 else 17.0
                row["Destination Port"] = float(
                    [80, 443, 8080, 22, 53, 21, 3389, 8000][class_index % 8]
                )
                row["Fwd Avg Bytes/Bulk"] = float(max(0.0, values[0] * 0.1))
                row["Label"] = label_display.get(label, label)
                row["Flow ID"] = f"smoke-{file_index}-k{class_index}-{rng.integers(1_000_000):06d}"
                row["Source IP"] = f"10.0.{file_index}.{1 + class_index}"
                row["Destination IP"] = f"10.1.{file_index}.{1 + class_index}"
                rows.append(row)

        for unknown_index, label in enumerate(unknown_classes):
            theta = 2.0 * math.pi * unknown_index / max(len(unknown_classes), 1) + 0.4
            # 已知类位于半径约 1.45 的环；未知类位于半径约 4.0 的环外。
            class_signal = np.asarray([math.cos(theta), math.sin(theta)]) * 4.0
            for _ in range(unknown_per_file):
                log_values = (
                    _synthetic_class_values(
                        rng, class_signal, group_layout, projection, file_shift
                    )
                    + feature_scale_log
                )
                values = np.exp(np.clip(log_values, -5.0, 6.5))
                row = {feature: float(value) for feature, value in zip(generation_features, values)}
                row["Protocol"] = 17.0
                row["Destination Port"] = float([12345, 4444, 9001, 31337][unknown_index % 4])
                row["Fwd Avg Bytes/Bulk"] = float(max(0.0, values[0] * 0.15))
                row["Label"] = label_display.get(label, label)
                row["Flow ID"] = f"smoke-{file_index}-u{unknown_index}-{rng.integers(1_000_000):06d}"
                row["Source IP"] = f"10.2.{file_index}.{1 + unknown_index}"
                row["Destination IP"] = f"10.3.{file_index}.{1 + unknown_index}"
                rows.append(row)

        # 显式加入当前协议未配置的攻击类，用于验证不会静默并入 BENIGN。
        configured_labels = set(known_classes) | set(unknown_classes)
        extra_candidates = [
            label
            for label in DATASET_LABELS[config.dataset]
            if label not in configured_labels
        ]
        for extra_label in extra_candidates[:2]:
            for duplicate_index in range(2):
                row = {feature: float(value) for feature, value in zip(
                    generation_features, np.exp(rng.normal(0.0, 0.5, size=len(generation_features)))
                )}
                row["Protocol"] = 6.0
                row["Destination Port"] = 443.0
                row["Fwd Avg Bytes/Bulk"] = 0.0
                row["Label"] = extra_label
                row["Flow ID"] = f"smoke-{file_index}-x-{extra_label}-{duplicate_index}"
                row["Source IP"] = "10.9.0.1"
                row["Destination IP"] = "10.9.0.2"
                rows.append(row)

        file_frame = pd.DataFrame(rows)
        # 可复现的顺序打乱；随后按写入顺序作为代理分组依据。
        file_frame = file_frame.sample(
            frac=1.0, random_state=SYNTHETIC_GENERATION_SEED + file_index
        ).reset_index(drop=True)

        # 少量 NaN/Inf，验证异常清洗与显式记录。
        if len(file_frame) > 10:
            nan_row = int(rng.integers(0, len(file_frame)))
            inf_row = int(rng.integers(0, len(file_frame)))
            file_frame.loc[nan_row, "Flow Duration"] = np.nan
            file_frame.loc[inf_row, "Flow Bytes/s"] = np.inf

        # 精确重复行（同特征同标签），检验全局去重；Flow ID 会被复制。
        if len(file_frame) > 8:
            duplicate_indices = rng.choice(len(file_frame), size=min(3, len(file_frame)), replace=False)
            file_frame = pd.concat(
                [file_frame, file_frame.iloc[duplicate_indices]], ignore_index=True
            )

        header_map: dict[str, str] = {}
        for column in file_frame.columns:
            if column == "Label":
                header_map[column] = " Label " if file_index % 2 == 0 else "Label"
            elif column in {"Flow ID", "Source IP", "Destination IP"}:
                header_map[column] = column
            elif file_index == 2 and column in {"Total Fwd Packets", "Fwd Packet Length Mean"}:
                header_map[column] = f" {column} "
            elif file_index == 4 and column in {"Flow Duration", "Subflow Fwd Packets"}:
                header_map[column] = column.lower()
            else:
                header_map[column] = column
        write_frame = file_frame.rename(columns=header_map)
        output_path = directory / f"synthetic_smoke_{file_index:02d}.csv"
        write_frame.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
            float_format="%.6g",
        )

    marker = {
        "marker": SYNTHETIC_MARKER,
        "notice": "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS",
        "generation_seed": SYNTHETIC_GENERATION_SEED,
        "file_count": files,
        "known_classes": known_classes,
        "unknown_classes": unknown_classes,
        "known_per_class": known_per_file * files,
        "unknown_per_class": unknown_per_file * files,
    }
    save_json(marker, marker_path)
    notice = (
        "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS\n"
        "本目录仅含合成流量，用于验证代码流程。禁止用于论文性能声明。\n"
    )
    (directory / "SYNTHETIC_DATA_NOTICE.txt").write_text(notice, encoding="utf-8")
    return directory




