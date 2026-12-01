"""Leakage-resistant, two-stage input for the GroupSpliceNet protocol A.

The CSV files interleave train, validation and test rows.  A deterministic
group-stratified plan uses only known-class labels and timestamps to assign
each (source filename, 30-second time bin) to one split.  During the training
pass only known train/validation features are parsed, cleaned, deduplicated and
transformed.  Test features are parsed only after freezing the threshold.

CSV parsing necessarily scans raw records; labels and timestamps are used to
filter rows before feature conversion, and unselected raw text is transient.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config import (
    CICIDS2018_KNOWN_CLASSES,
    CICIDS2018_UNKNOWN_CLASSES,
    FEATURE_TO_GROUP,
    GROUP_ORDER,
    ExperimentConfig,
    canonicalize_label,
)
from dataset import (
    DataLeakageError,
    DatasetError,
    FeaturePreprocessor,
    PreparedData,
    ProtocolUnavailableError,
    _iter_normalized_rows,
    _parse_timestamps_fast,
    build_feature_schema,
    deduplicate_and_report,
    discover_csv_files,
    inspect_csv_header,
    read_and_clean_csv,
    split_from_group_counts,
)


STRICT_SPLIT_VERSION = "group-splice-time30-known-stratified-v2"
EXPECTED_GROUP_DIMS = (11, 16, 14, 7, 15, 8)


def _time_bins(timestamps: pd.Series, seconds: int) -> np.ndarray:
    parsed, _ = _parse_timestamps_fast(timestamps)
    if not bool(parsed.notna().all()):
        missing = int(parsed.isna().sum())
        raise ProtocolUnavailableError(
            f"严格 30 秒时间箱需要每条候选记录都有可解析 Timestamp；缺失/无效 {missing} 条。"
        )
    ns = parsed.astype("datetime64[ns]").astype("int64").to_numpy()
    bins = (ns // 1_000_000_000) // int(seconds)
    if np.any(bins < 0) or np.any(bins >= (1 << 32)):
        raise ProtocolUnavailableError("时间箱超出支持的编码范围。")
    return bins.astype(np.int64, copy=False)


class StrictTimeDataModule:
    """Prepare known train/val first; materialize the held-out split later."""

    def __init__(self, config: ExperimentConfig, logger: Any | None = None) -> None:
        if (config.dataset, config.protocol, config.split_strategy, config.group_key,
            config.group_time_bin_seconds) != ("CICIDS2018", "A", "group", "time", 30):
            raise ProtocolUnavailableError(
                "GroupSpliceNet 主实验只支持 CICIDS2018 协议 A 的 30 秒时间箱 group split。"
            )
        if config.include_destination_port or config.allow_missing_groups:
            raise ProtocolUnavailableError("主实验需要完整的 71 维特征，且不包含 Destination Port。")
        if (len(config.known_classes) != len(CICIDS2018_KNOWN_CLASSES) or
            set(config.known_classes) != set(CICIDS2018_KNOWN_CLASSES) or
            len(config.unknown_classes) != len(CICIDS2018_UNKNOWN_CLASSES) or
            set(config.unknown_classes) != set(CICIDS2018_UNKNOWN_CLASSES)):
            raise ProtocolUnavailableError("GroupSpliceNet 主实验只支持协议 A 的 8 个已知类和 4 个未知类。")
        self.config = config
        self.logger = logger
        self.files = discover_csv_files(config.data_dir)
        names = [path.name for path in self.files]
        if len(set(names)) != len(names):
            raise DatasetError("存在重名 CSV，无法构造唯一的来源文件时间箱。")
        self.infos = [inspect_csv_header(path) for path in self.files]
        missing = [info.path.name for info in self.infos if info.timestamp_index is None]
        if missing:
            raise ProtocolUnavailableError(f"严格时间箱要求所有 CSV 含 Timestamp：{missing}")
        available = {group: set() for group in GROUP_ORDER}
        for info in self.infos:
            for name in info.canonical_to_indices:
                group = FEATURE_TO_GROUP.get(name)
                if group is not None:
                    available[group].add(name)
        self.schema, self.schema_audit = build_feature_schema(available, include_destination_port=False)
        if tuple(self.schema.group_dims) != EXPECTED_GROUP_DIMS or self.schema.input_dim != 71:
            raise DatasetError(
                f"特征 Schema 与 71 维六组协议不符：{self.schema.input_dim}, {self.schema.group_dims}"
            )
        self.file_codes = {name: index for index, name in enumerate(sorted(names))}
        self.group_codes = np.empty(0, dtype=np.int64)
        self.group_assignments = np.empty(0, dtype=np.int8)
        self.provenance = {
            "version": STRICT_SPLIT_VERSION,
            "seed": int(config.seed),
            "group_time_bin_seconds": int(config.group_time_bin_seconds),
            "train_ratio": float(config.train_ratio),
            "val_ratio": float(config.val_ratio),
            "test_ratio": float(config.test_ratio),
            "feature_hash": self.schema.feature_hash,
            "known_classes": list(config.known_classes),
            "unknown_classes": list(config.unknown_classes),
            "use_log1p": bool(config.use_log1p),
            "duplicate_conflict_policy": config.duplicate_conflict_policy,
            "files": [
                {"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                for path in self.files
            ],
        }

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)
        else:
            print(message, flush=True)

    def _split(self, filename: str, bins: np.ndarray) -> np.ndarray:
        if not len(self.group_codes):
            raise DataLeakageError("尚未建立或恢复已知类时间箱划分计划。")
        groups = np.int64(self.file_codes[filename]) * (1 << 32) + np.asarray(bins, dtype=np.int64)
        offsets = np.searchsorted(self.group_codes, groups)
        matched = offsets < len(self.group_codes)
        matched[matched] &= self.group_codes[offsets[matched]] == groups[matched]
        # Time bins without any known-class rows cannot overlap known train or
        # validation and are assigned to test, independently of unknown labels.
        output = np.full(len(groups), 2, dtype=np.int8)
        output[matched] = self.group_assignments[offsets[matched]]
        return output

    def _restore_plan(self, provenance: dict[str, Any]) -> None:
        base = {key: value for key, value in provenance.items() if key not in {"known_group_plan", "plan_summary"}}
        if base != self.provenance:
            changed = sorted(key for key in set(base) | set(self.provenance) if base.get(key) != self.provenance.get(key))
            raise DataLeakageError(f"当前数据或划分配置与冻结计划不一致：{changed}。")
        entries = np.asarray(provenance.get("known_group_plan", []), dtype=np.int64)
        if (entries.ndim != 2 or entries.shape[1:] != (2,) or not len(entries) or
            not np.isin(entries[:, 1], [0, 1, 2]).all() or np.any(np.diff(entries[:, 0]) <= 0)):
            raise DataLeakageError("冻结的已知类时间箱计划为空或格式错误。")
        self.group_codes = entries[:, 0]
        self.group_assignments = entries[:, 1].astype(np.int8)
        self.provenance = provenance

    def plan_known_groups(self) -> dict[str, Any]:
        """Plan groups from known label/time metadata only; reuse a matching cache."""
        if len(self.group_codes):
            return self.provenance["plan_summary"]
        plan_path = Path(self.config.output_dir) / f"known_time_group_plan_seed_{self.config.seed}.json"
        if plan_path.is_file():
            self._restore_plan(json.loads(plan_path.read_text(encoding="utf-8")))
            self._check_provenance(self.provenance)
            self._log(f"已读取已知类时间箱划分计划：{plan_path}")
            return self.provenance["plan_summary"]

        self._log("构建时间箱划分：只统计已知类标签和时间戳，不解析流量特征或未知类。")
        num_classes = len(self.config.known_classes)
        label_codes = {label: idx for idx, label in enumerate(self.config.known_classes)}
        label_cache: dict[str, int] = {}
        totals: dict[int, np.ndarray] = {}

        for info in self.infos:
            file_counts: dict[int, np.ndarray] | None = None
            for encoding in dict.fromkeys((info.encoding, "utf-8-sig", "latin-1")):
                current: dict[int, np.ndarray] = {}
                ragged = {"rows_total": 0, "rows_exact": 0, "rows_trailing_empty_trimmed": 0,
                          "rows_padded_missing_fields": 0, "rows_dropped_ragged": 0, "ragged_examples": []}
                try:
                    for chunk, _ in _iter_normalized_rows(
                        info.path, info.delimiter, encoding, len(info.raw_headers), 100_000, ragged
                    ):
                        timestamps: list[str] = []
                        indices: list[int] = []
                        for record in chunk:
                            raw_label = record[info.label_index].strip()
                            if raw_label not in label_cache:
                                name = canonicalize_label(raw_label, dataset=self.config.dataset)
                                label_cache[raw_label] = label_codes.get(name, -1)
                            code = label_cache[raw_label]
                            if code >= 0:
                                timestamps.append(record[info.timestamp_index])
                                indices.append(code)
                        if not indices:
                            continue
                        bins = _time_bins(pd.Series(timestamps), self.config.group_time_bin_seconds)
                        groups = np.int64(self.file_codes[info.path.name]) * (1 << 32) + bins
                        combined = groups * num_classes + np.asarray(indices, dtype=np.int64)
                        keys, counts = np.unique(combined, return_counts=True)
                        for key, count in zip(keys.tolist(), counts.tolist()):
                            group, class_index = divmod(key, num_classes)
                            if group not in current:
                                current[group] = np.zeros(num_classes, dtype=np.int64)
                            current[group][class_index] += count
                    file_counts = current
                    break
                except UnicodeDecodeError:
                    continue
            if file_counts is None:
                raise DatasetError(f"无法读取已知类时间箱元信息：{info.path}")
            for group, counts in file_counts.items():
                totals.setdefault(group, np.zeros(num_classes, dtype=np.int64))[:] += counts
            self._log(f"已知类时间箱元信息完成：{info.path.name}")

        groups = np.asarray(sorted(totals), dtype=np.int64)
        counts = np.stack([totals[int(group)] for group in groups]) if len(groups) else np.empty((0, num_classes))
        # Known validation needs at least eight samples per class to fit IQR.
        plan_config = replace(self.config, min_val_per_class=max(self.config.min_val_per_class, 8))
        self._log(f"分配 {len(groups)} 个已知类时间箱，保证训练、验证及测试的已知类别覆盖。")
        assignment, summary = split_from_group_counts(counts, num_classes, plan_config)
        self.group_codes = groups
        self.group_assignments = assignment.astype(np.int8)
        self.provenance["known_group_plan"] = [[int(g), int(a)] for g, a in zip(groups, assignment)]
        self.provenance["plan_summary"] = summary
        self._check_provenance(self.provenance)
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = plan_path.with_suffix(plan_path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.provenance, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(plan_path)
        self._log(f"已冻结已知类时间箱划分计划：{plan_path}")
        return summary

    def _selector(self, allowed_splits: Sequence[int]):
        allowed = np.asarray(allowed_splits, dtype=np.int8)

        def select(info, chunk: pd.DataFrame, candidates: pd.Series) -> np.ndarray:
            candidate_positions = np.flatnonzero(candidates.to_numpy(dtype=bool))
            result = np.zeros(len(chunk), dtype=bool)
            if not len(candidate_positions):
                return result
            values = chunk.iloc[candidate_positions, info.timestamp_index]
            bins = _time_bins(values, self.config.group_time_bin_seconds)
            result[candidate_positions] = np.isin(self._split(info.path.name, bins), allowed)
            return result

        return select

    def _load(self, splits: Sequence[int], include_unknown: bool) -> pd.DataFrame:
        frames = []
        selector = self._selector(splits)
        for info in self.infos:
            frame, _ = read_and_clean_csv(
                info, self.schema, self.config.known_classes,
                self.config.unknown_classes if include_unknown else (), self.config,
                row_selector=selector, allow_empty=True,
            )
            if not frame.empty:
                frames.append(frame)
        if not frames:
            raise DatasetError(f"严格划分没有可用样本：splits={list(splits)}。")
        frame = pd.concat(frames, ignore_index=True)
        conflicts = frame["_duplicate_column_conflict"].to_numpy(dtype=bool)
        if conflicts.any():
            if self.config.duplicate_conflict_policy == "error":
                raise DatasetError("选中数据含冲突的重复特征列。")
            frame = frame.loc[~conflicts].copy()
        frame = frame.drop(columns=["_duplicate_column_conflict"]).reset_index(drop=True)
        frame, _ = deduplicate_and_report(
            frame, self.schema.feature_names,
            conflict_policy=self.config.duplicate_conflict_policy,
            key_columns=[*self.schema.feature_names, "_source_file", "_timestamp"],
        )
        return frame.reset_index(drop=True)

    def _metadata(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bins = _time_bins(frame["_timestamp"], self.config.group_time_bin_seconds)
        names = frame["_source_file"].astype(str).to_numpy()
        groups = np.empty(len(frame), dtype=np.int64)
        splits = np.empty(len(frame), dtype=np.int8)
        row_ids = np.empty(len(frame), dtype=np.int64)
        source_rows = frame["_source_row"].to_numpy(dtype=np.int64)
        if np.any(source_rows < 0) or np.any(source_rows >= (1 << 32)):
            raise DatasetError("来源行号超出支持的编码范围。")
        for name in np.unique(names):
            mask = names == name
            code = self.file_codes[name]
            groups[mask] = np.int64(code) * (1 << 32) + bins[mask]
            row_ids[mask] = np.int64(code) * (1 << 32) + source_rows[mask]
            splits[mask] = self._split(name, bins[mask])
        return groups, splits, row_ids

    def _check_provenance(self, expected: dict[str, Any]) -> None:
        if self.provenance != expected:
            changed = [key for key in self.provenance if self.provenance[key] != expected.get(key)]
            raise DataLeakageError(f"当前数据或划分配置与冻结包不一致：{changed}。")
        files = [{"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                 for path in self.files]
        if files != self.provenance["files"]:
            raise DataLeakageError("源数据文件在划分或训练期间发生变化。")

    def prepare(self) -> PreparedData:
        self.plan_known_groups()
        self._log("严格训练阶段：仅解析已知 train/val 特征，不物化测试数据。")
        frame = self._load((0, 1), include_unknown=False)
        groups, splits, row_ids = self._metadata(frame)
        labels = pd.Categorical(frame["_label_canonical"], categories=self.config.known_classes).codes.astype(np.int64)
        if np.any(labels < 0) or not np.isin(splits, [0, 1]).all():
            raise DataLeakageError("训练阶段出现未知标签或测试时间箱。")
        positions = {"train": np.flatnonzero(splits == 0), "val": np.flatnonzero(splits == 1),
                     "test": np.empty(0, dtype=np.int64), "unknown_test": np.empty(0, dtype=np.int64)}
        counts: dict[str, dict[str, int]] = {}
        for name, minimum in (("train", self.config.min_train_per_class),
                              ("val", max(self.config.min_val_per_class, 8))):
            class_counts = np.bincount(labels[positions[name]], minlength=len(self.config.known_classes))
            counts[name] = dict(zip(self.config.known_classes, map(int, class_counts)))
            missing = {name_: int(count) for name_, count in counts[name].items() if count < minimum}
            if missing:
                raise DatasetError(f"预先固定的时间箱划分在 {name} 中类别样本不足（至少 {minimum}）：{missing}")
        if np.intersect1d(groups[positions["train"]], groups[positions["val"]]).size:
            raise DataLeakageError("训练和验证时间箱重叠。")
        raw = frame[list(self.schema.feature_names)].to_numpy(dtype=np.float32, copy=True)
        preprocessor, _ = FeaturePreprocessor.fit(raw[positions["train"]], self.schema.feature_names, self.config)
        x_train, _ = preprocessor.transform(raw[positions["train"]], "known_train")
        x_val, _ = preprocessor.transform(raw[positions["val"]], "known_val")
        manifest = frame[["_source_file", "_source_row"]].copy()
        manifest["group_id_code"] = groups
        manifest["split"] = np.where(splits == 0, "train", "val")
        empty_x = np.empty((0, self.schema.input_dim), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.int64)
        audit = {"strict_split": self.provenance, "known_split_class_counts": counts,
                 "unknown_features_used_before_freeze": False, "test_features_used_before_freeze": False,
                 "csv_scan_note": "源 CSV 混有不同划分，扫描原始记录后先按标签和时间箱过滤，再解析特征。",
                 "session_independence_guaranteed": False}
        prepared = PreparedData(
            schema=self.schema, preprocessor=preprocessor, X_train=x_train, y_train=labels[positions["train"]],
            X_val=x_val, y_val=labels[positions["val"]], X_known_test=empty_x, y_known_test=empty_y,
            X_unknown_test=empty_x.copy(), y_unknown_names=np.empty(0, dtype=object),
            split_positions=positions, known_classes=tuple(self.config.known_classes),
            unknown_classes=tuple(self.config.unknown_classes), class_counts={"split_by_class": counts},
            manifest=manifest, audit=audit, config=self.config,
            split_source_rows={name: frame["_source_row"].to_numpy(dtype=np.int64)[pos] for name, pos in positions.items()},
            split_row_ids={name: row_ids[pos] for name, pos in positions.items()},
        )
        self._log(f"严格划分完成：train={len(prepared.y_train)} val={len(prepared.y_val)}；阈值尚未冻结。")
        return prepared

    def materialize_test_splits(self, prepared: PreparedData) -> PreparedData:
        self._check_provenance(prepared.audit["strict_split"])
        self._log("冻结完成后物化固定测试时间箱，使用已冻结的训练预处理器。")
        frame = self._load((2,), include_unknown=True)
        groups, splits, row_ids = self._metadata(frame)
        if not np.all(splits == 2):
            raise DataLeakageError("测试数据包含非测试时间箱。")
        existing = prepared.manifest["group_id_code"].to_numpy(dtype=np.int64)
        if np.intersect1d(existing, groups).size:
            raise DataLeakageError("测试时间箱与训练或验证时间箱重叠。")
        labels = frame["_label_canonical"].astype(str)
        known = labels.isin(self.config.known_classes).to_numpy(dtype=bool)
        unknown = labels.isin(self.config.unknown_classes).to_numpy(dtype=bool)
        if not (known | unknown).all():
            raise DataLeakageError("测试集中存在未配置标签。")
        known_codes = pd.Categorical(labels[known], categories=self.config.known_classes).codes.astype(np.int64)
        missing_known = [name for name, count in zip(self.config.known_classes,
                         np.bincount(known_codes, minlength=len(self.config.known_classes))) if count == 0]
        missing_unknown = [name for name in self.config.unknown_classes if not (labels == name).any()]
        if missing_known or missing_unknown:
            raise DatasetError(f"固定测试时间箱缺少类别：known={missing_known}, unknown={missing_unknown}；不得根据测试结果自动换种子。")
        raw = frame[list(self.schema.feature_names)].to_numpy(dtype=np.float32, copy=True)
        prepared.X_known_test, _ = prepared.preprocessor.transform(raw[known], "known_test")
        prepared.y_known_test = known_codes
        prepared.X_unknown_test, _ = prepared.preprocessor.transform(raw[unknown], "unknown_test")
        prepared.y_unknown_names = labels[unknown].to_numpy(dtype=object)
        offset = len(prepared.manifest)
        test_manifest = frame[["_source_file", "_source_row"]].copy()
        test_manifest["group_id_code"] = groups
        test_manifest["split"] = np.where(known, "test", "unknown_test")
        prepared.manifest = pd.concat([prepared.manifest, test_manifest], ignore_index=True)
        for name, mask in (("test", known), ("unknown_test", unknown)):
            prepared.split_positions[name] = np.flatnonzero(mask) + offset
            prepared.split_source_rows[name] = frame["_source_row"].to_numpy(dtype=np.int64)[mask]
            prepared.split_row_ids[name] = row_ids[mask]
        prepared.class_counts["unknown_test_by_class"] = {
            name: int((labels[unknown] == name).sum()) for name in self.config.unknown_classes
        }
        prepared.audit["test_time_bin_disjoint_from_train_val"] = True
        return prepared

    def prepare_test_from_frozen(self, bundle: dict[str, Any]) -> PreparedData:
        """Resume evaluation without rereading or refitting training features."""
        expected = bundle.get("strict_split")
        if not isinstance(expected, dict):
            raise DataLeakageError("旧冻结包缺少严格划分信息；不能与新协议静默混用，需要重新训练。")
        self._restore_plan(expected)
        self._check_provenance(expected)
        preprocessor = FeaturePreprocessor.from_dict(bundle["preprocessor"])
        if tuple(preprocessor.feature_names) != tuple(self.schema.feature_names):
            raise DataLeakageError("冻结预处理器的特征顺序不一致。")
        empty_x = np.empty((0, self.schema.input_dim), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.int64)
        prepared = PreparedData(
            schema=self.schema, preprocessor=preprocessor, X_train=empty_x, y_train=empty_y,
            X_val=empty_x.copy(), y_val=empty_y.copy(), X_known_test=empty_x.copy(), y_known_test=empty_y.copy(),
            X_unknown_test=empty_x.copy(), y_unknown_names=np.empty(0, dtype=object),
            split_positions={name: empty_y.copy() for name in ("train", "val", "test", "unknown_test")},
            known_classes=tuple(self.config.known_classes), unknown_classes=tuple(self.config.unknown_classes),
            class_counts={}, manifest=pd.DataFrame({"_source_file": pd.Series(dtype=str),
                "_source_row": pd.Series(dtype=np.int64), "group_id_code": pd.Series(dtype=np.int64),
                "split": pd.Series(dtype=str)}), audit={"strict_split": expected}, config=self.config,
        )
        return self.materialize_test_splits(prepared)
