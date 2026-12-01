"""模型无关的数据划分与预处理工件导出。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dataset import PreparedData
from utils import save_json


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
            "group_time_bin_seconds": prepared.config.group_time_bin_seconds,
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


def load_split_summary(artifact_dir: Path) -> dict[str, Any]:
    import json

    path = Path(artifact_dir) / "split_summary.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "load_split_summary",
    "save_data_artifacts",
    "save_manifest_notice",
]
