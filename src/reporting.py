"""单模型多 seed 报表：均值 ± 标准差与逐 run 明细。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config import ExperimentConfig
from engine import RunResult
from utils import environment_metadata, save_json

PRIMARY_METRICS: tuple[str, ...] = (
    "known_accuracy",
    "known_macro_f1",
    "known_macro_precision",
    "known_macro_recall",
    "known_weighted_f1",
    "known_correct_acceptance_rate",
    "unknown_auroc",
    "unknown_aupr",
    "oscr_auc",
    "tpr_at_5fpr",
    "fpr_at_95tpr",
    "unknown_detection_rate",
    "known_rejection_rate",
)

RESOURCE_METRICS: tuple[str, ...] = (
    "parameter_count",
    "training_seconds",
    "latency_ms_per_batch",
)

ALL_METRICS = PRIMARY_METRICS + RESOURCE_METRICS


def _numeric(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _mean_std(values: Sequence[Any]) -> tuple[float | None, float | None, int]:
    nums = [x for x in (_numeric(v) for v in values) if x is not None]
    if not nums:
        return None, None, 0
    arr = np.asarray(nums, dtype=np.float64)
    return (
        float(arr.mean()),
        float(arr.std(ddof=1)) if len(arr) > 1 else None,
        len(arr),
    )


def _fmt(mean: float | None, std: float | None, digits: int = 4) -> str:
    if mean is None:
        return "N/A"
    if std is None:
        return f"{mean:.{digits}f} ± N/A"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def write_reports(
    results: Sequence[RunResult],
    config: ExperimentConfig,
    run_root: Path,
    *,
    seeds: Sequence[int],
) -> dict[str, pd.DataFrame]:
    if not results:
        raise ValueError("没有可报告的结果。")
    metrics_dir = Path(run_root) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    per_seed = pd.DataFrame([dict(r.metrics) for r in results])
    known = pd.DataFrame(
        [{**row, "seed": r.seed} for r in results for row in r.per_known]
    )
    unknown = pd.DataFrame(
        [{**row, "seed": r.seed} for r in results for row in r.per_unknown]
    )
    thresholds = pd.DataFrame(
        [{**row, "seed": r.seed} for r in results for row in r.threshold_report]
    )

    summary_rows = []
    for metric in ALL_METRICS:
        if metric not in per_seed:
            continue
        mean, std, n = _mean_std(per_seed[metric].tolist())
        summary_rows.append(
            {
                "model": "PGE_MiTA_ProtoNet",
                "metric": metric,
                "n_seeds": n,
                "requested_seeds": len(per_seed),
                "mean": mean,
                "std": std,
                "mean_std": _fmt(mean, std),
                "missing_or_unavailable": n < len(per_seed),
            }
        )
    summary = pd.DataFrame(summary_rows)

    _write_csv(per_seed, metrics_dir / "per_seed_results.csv")
    _write_csv(known, metrics_dir / "known_per_class.csv")
    _write_csv(unknown, metrics_dir / "unknown_per_class.csv")
    _write_csv(thresholds, metrics_dir / "threshold_report.csv")
    _write_csv(summary, metrics_dir / "final_summary.csv")

    save_json(
        {
            "model_name": "PGE_MiTA_ProtoNet",
            "data_source": config.data_source,
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic else None
            ),
            "base_config": config.to_dict(),
            "seeds": [int(s) for s in seeds],
            "feature_hash": results[0].metrics.get("feature_hash"),
            "environment": environment_metadata(int(seeds[0]), config.deterministic),
            "metric_availability_policy": "缺失指标写 N/A，绝不填 0 或 1。",
            "threshold_policy": (
                "阈值仅由已知验证集 Vacuity 分位数确定，并在读取测试集前冻结。"
            ),
            "split_policy": (
                "group/temporal 为主分析；random 结果标记为 random_split_reference。"
            ),
            "aggregation": "每行是一个独立重新训练的 seed，不把攻击样本当重复。",
            "files": {
                "per_seed_results.csv": str(metrics_dir / "per_seed_results.csv"),
                "known_per_class.csv": str(metrics_dir / "known_per_class.csv"),
                "unknown_per_class.csv": str(metrics_dir / "unknown_per_class.csv"),
                "threshold_report.csv": str(metrics_dir / "threshold_report.csv"),
                "final_summary.csv": str(metrics_dir / "final_summary.csv"),
            },
        },
        metrics_dir / "experiment_config.json",
    )

    show = ["known_accuracy", "known_macro_f1", "unknown_auroc", "oscr_auc", "tpr_at_5fpr"]
    terminal = pd.DataFrame(
        {
            "metric": [m for m in show if m in per_seed],
            "mean_std": [
                _fmt(*_mean_std(per_seed[m].tolist())[:2]) for m in show if m in per_seed
            ],
        }
    )
    print("\n" + "=" * 96)
    print(
        "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
        if config.is_synthetic
        else "PGE_MiTA_ProtoNet results (verify data provenance before citing)"
    )
    print("=" * 96)
    print(terminal.to_string(index=False))
    print(f"\nseeds: {list(seeds)}")
    print(f"metrics: {metrics_dir}")
    print("所有数值来自实际训练/预测；N/A 表示不可计算。\n")

    return {
        "per_seed_results": per_seed,
        "known_per_class": known,
        "unknown_per_class": unknown,
        "threshold_report": thresholds,
        "final_summary": summary,
    }


__all__ = ["PRIMARY_METRICS", "RESOURCE_METRICS", "write_reports"]
