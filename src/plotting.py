"""论文排版级别的结果可视化。

图中标签使用英文以避免不同系统缺少中文字体。合成实验会在所有图中加入
醒目的 SYNTHETIC 水印。Attention 图只作描述性分析，不能解释为因果贡献。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config import ExperimentConfig, GROUP_DISPLAY_NAMES, GROUP_ORDER


def _load_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import average_precision_score, precision_recall_curve
    except ImportError as exc:  # pragma: no cover - 依赖环境
        raise RuntimeError(
            "生成图表需要 matplotlib（以及 scikit-learn）。请安装 requirements.txt，"
            "或使用 --no-figures 跳过绘图；数值评测不会被伪造。"
        ) from exc
    return plt, average_precision_score, precision_recall_curve


def _save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _watermark(fig, synthetic: bool) -> None:
    if synthetic:
        fig.text(
            0.995,
            0.998,
            "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS",
            ha="right",
            va="top",
            fontsize=7.5,
            color="crimson",
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.5),
        )


def _placeholder(plt, path: Path, title: str, message: str, synthetic: bool, dpi: int, figsize=(8, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=11)
    _watermark(fig, synthetic)
    _save(fig, path, dpi)


def _safe_unavailable_message(reason: str | None) -> str:
    return f"Metric unavailable: {reason}" if reason else "Metric unavailable for this run."


def plot_training_curves(
    history: pd.DataFrame,
    path: Path,
    config: ExperimentConfig,
    model_name: str,
    plt,
) -> None:
    synthetic = config.is_synthetic
    if history.empty:
        _placeholder(plt, path, "Training Curves", "No training history.", synthetic, config.figure_dpi)
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    stage1 = history[history["stage"] == "stage1"].reset_index(drop=True)
    stage3 = history[history["stage"] == "stage3"].reset_index(drop=True)
    x1 = np.arange(1, len(stage1) + 1)
    x3 = np.arange(len(stage1) + 1, len(stage1) + len(stage3) + 1)

    def concatenate(column: str) -> np.ndarray:
        values: list[float] = []
        for frame in (stage1, stage3):
            if column in frame:
                values.extend(pd.to_numeric(frame[column], errors="coerce").to_numpy().tolist())
            else:
                values.extend([np.nan] * len(frame))
        return np.asarray(values, dtype=np.float64)

    axes[0, 0].plot(x1, stage1["train_loss"], label="Stage 1 train", marker="o", ms=2)
    axes[0, 0].plot(x3, stage3["train_loss"], label="Stage 3 train", marker="o", ms=2)
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch (sequential display)")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(x1, stage1["val_loss"], label="Stage 1 val", marker="o", ms=2)
    axes[0, 1].plot(x3, stage3["val_loss"], label="Stage 3 val", marker="o", ms=2)
    axes[0, 1].set_title("Validation Loss (known only)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(x1, stage1["val_macro_f1"], label="Stage 1", marker="o", ms=2)
    axes[1, 0].plot(x3, stage3["val_macro_f1"], label="Stage 3", marker="o", ms=2)
    axes[1, 0].set_title("Known Validation Macro-F1")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylim(-0.02, 1.02)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    if "val_mean_unknown_score" in stage3:
        axes[1, 1].plot(
            x3,
            stage3["val_mean_unknown_score"],
            label="Mean unknown score",
            color="tab:purple",
            marker="o",
            ms=2,
        )
        if "train_loss_evid" in stage3:
            twin = axes[1, 1].twinx()
            twin.plot(
                x3,
                stage3["train_loss_evid"],
                label="Train L_evid",
                color="tab:orange",
                alpha=0.75,
                lw=1,
            )
            twin.set_ylabel("L_evid")
            twin.legend(loc="upper right", fontsize=7)
        axes[1, 1].set_title("Validation Unknown Score")
        axes[1, 1].set_ylabel("Score")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(alpha=0.25)
    else:
        axes[1, 1].axis("off")
        axes[1, 1].text(
            0.5,
            0.5,
            "No mean unknown score for this run.",
            ha="center",
            va="center",
        )
    if len(stage1) and len(stage3):
        boundary = len(stage1) + 0.5
        for axis in axes.flat:
            axis.axvline(boundary, color="grey", linestyle="--", lw=0.8)
    fig.suptitle(f"Training Curves — {model_name}", fontsize=13)
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    _watermark(fig, synthetic)
    _save(fig, path, config.figure_dpi)


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: Sequence[str],
    path: Path,
    title: str,
    config: ExperimentConfig,
    plt,
) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.85), max(7, len(labels) * 0.75)))
    matrix = np.asarray(matrix)
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = matrix.max() * 0.5 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{int(value)}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if value > threshold else "black",
            )
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_vacuity_distribution(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    unknown_names: Sequence[str],
    threshold: float,
    score_name: str,
    path: Path,
    config: ExperimentConfig,
    plt,
) -> None:
    known = np.asarray(known_scores)
    unknown = np.asarray(unknown_scores)
    names = list(unknown_names)
    if known.size == 0 and unknown.size == 0:
        _placeholder(plt, path, "Unknown Score Distribution", "No test scores.", config.is_synthetic, config.figure_dpi)
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    combined = np.concatenate([known, unknown]) if known.size and unknown.size else known if known.size else unknown
    low, high = float(combined.min()), float(combined.max())
    if high <= low:
        high = low + 1e-6
    bins = np.linspace(low, high, 32)
    if known.size:
        ax.hist(
            known,
            bins=bins,
            density=True,
            alpha=0.35,
            color="tab:blue",
            label=f"Known test (n={known.size})",
        )
    for class_name in dict.fromkeys(names):
        values = unknown[np.asarray([name == class_name for name in names], dtype=bool)]
        if values.size:
            ax.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                lw=1.5,
                label=f"Unknown: {class_name} (n={values.size})",
            )
    ax.axvline(threshold, color="crimson", linestyle="--", label=f"Threshold={threshold:.4f}")
    ax.set_xlabel(f"{score_name} (higher = more unknown)")
    ax.set_ylabel("Density")
    ax.set_title("Known vs Unknown Score Distribution")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.2)
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_roc(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    path: Path,
    config: ExperimentConfig,
    plt,
) -> None:
    known = np.asarray(known_scores)
    unknown = np.asarray(unknown_scores)
    if known.size == 0 or unknown.size == 0:
        _placeholder(plt, path, "ROC Curve", "Known and unknown test samples are both required.", config.is_synthetic, config.figure_dpi)
        return
    from sklearn.metrics import roc_auc_score, roc_curve

    y = np.concatenate([np.zeros(known.size), np.ones(unknown.size)])
    scores = np.concatenate([known, unknown])
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, label=f"AUROC = {auc:.4f}", color="tab:blue")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("Unknown vs Known Detection ROC")
    ax.grid(alpha=0.25)
    ax.legend()
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_pr(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    path: Path,
    config: ExperimentConfig,
    plt,
    precision_recall_curve,
    average_precision_score,
) -> None:
    known = np.asarray(known_scores)
    unknown = np.asarray(unknown_scores)
    if known.size == 0 or unknown.size == 0:
        _placeholder(plt, path, "Precision-Recall Curve", "Known and unknown test samples are both required.", config.is_synthetic, config.figure_dpi)
        return
    y = np.concatenate([np.zeros(known.size), np.ones(unknown.size)])
    scores = np.concatenate([known, unknown])
    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)
    prevalence = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(recall, precision, label=f"AUPR-Unknown = {ap:.4f}", color="tab:green")
    ax.axhline(prevalence, linestyle="--", color="grey", label=f"Prevalence={prevalence:.4f}")
    ax.set_xlabel("Recall (Unknown)")
    ax.set_ylabel("Precision (Unknown)")
    ax.set_title("Unknown Detection Precision-Recall")
    ax.grid(alpha=0.25)
    ax.legend()
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_oscr(oscr: Mapping[str, Any], path: Path, config: ExperimentConfig, plt) -> None:
    if not oscr.get("available"):
        _placeholder(
            plt,
            path,
            "OSCR Curve",
            _safe_unavailable_message(oscr.get("reason")),
            config.is_synthetic,
            config.figure_dpi,
        )
        return
    fpr = np.asarray(oscr["fpr"])
    ccr = np.asarray(oscr["ccr"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, ccr, color="tab:red", label=f"OSCR-AUC = {oscr['oscr_auc']:.4f}")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("FPR on unknown test")
    ax.set_ylabel("CCR: correctly accepted known / all known")
    ax.set_title("Open-Set Classification Rate (OSCR)")
    ax.grid(alpha=0.25)
    ax.legend()
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_prototypes(
    prototype_matrix: np.ndarray | None,
    known_classes: Sequence[str],
    path: Path,
    config: ExperimentConfig,
    plt,
) -> None:
    if prototype_matrix is None or np.asarray(prototype_matrix).size == 0:
        _placeholder(
            plt,
            path,
            "Prototype Distance Matrix",
            "This run has no evidential prototypes.",
            config.is_synthetic,
            config.figure_dpi,
        )
        return
    matrix = np.asarray(prototype_matrix, dtype=np.float64)
    distances = np.linalg.norm(matrix[:, None, :] - matrix[None, :, :], axis=-1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(distances, cmap="viridis")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Euclidean distance")
    ax.set_xticks(np.arange(len(known_classes)))
    ax.set_yticks(np.arange(len(known_classes)))
    ax.set_xticklabels(known_classes, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(known_classes, fontsize=7)
    ax.set_title("Normalized Prototype Distance Matrix")
    for i in range(len(known_classes)):
        for j in range(len(known_classes)):
            ax.text(j, i, f"{distances[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def _save_group_attention_csv(
    evaluation: Mapping[str, Any], figure_dir: Path
) -> str | None:
    attention = evaluation.get("attention_matrix")
    gate = evaluation.get("gate_weights")
    pool = evaluation.get("pool_weights")
    present = evaluation.get("present_group_mask")
    if attention is None and gate is None and pool is None:
        return None
    rows: list[dict[str, Any]] = []
    attention_array = np.asarray(attention) if attention is not None else None
    for index, group in enumerate(GROUP_ORDER):
        row: dict[str, Any] = {
            "group": group,
            "display_name": GROUP_DISPLAY_NAMES[group],
            "present_in_schema": bool(present[index]) if present is not None else None,
            "gate_mean": float(gate[index]) if gate is not None else None,
            "pool_weight_mean": float(pool[index]) if pool is not None else None,
            "attention_received_mean": (
                float(attention_array[:, index].mean()) if attention_array is not None else None
            ),
            "attention_emitted_mean": (
                float(attention_array[index, :].mean()) if attention_array is not None else None
            ),
            "self_attention_mean": (
                float(attention_array[index, index]) if attention_array is not None else None
            ),
        }
        if attention_array is not None:
            row["cross_attention_mean"] = float(
                np.delete(attention_array[index, :], index).mean()
            )
            for other_index, other in enumerate(GROUP_ORDER):
                row[f"attention_to_{other}"] = float(attention_array[index, other_index])
        rows.append(row)
    path = figure_dir / "group_attention_statistics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def plot_group_attention(
    evaluation: Mapping[str, Any],
    path: Path,
    config: ExperimentConfig,
    plt,
) -> None:
    attention = evaluation.get("attention_matrix")
    gate = evaluation.get("gate_weights")
    pool = evaluation.get("pool_weights")
    if attention is None and gate is None:
        _placeholder(
            plt,
            path,
            "Group Attention Statistics",
            "No cross-group attention diagnostics were collected for this run.",
            config.is_synthetic,
            config.figure_dpi,
        )
        return
    labels = [GROUP_DISPLAY_NAMES[group] for group in GROUP_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.35, 1]})
    if attention is not None:
        attention_array = np.asarray(attention)
        im = axes[0].imshow(attention_array, cmap="magma")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
        axes[0].set_xticks(np.arange(len(labels)))
        axes[0].set_yticks(np.arange(len(labels)))
        axes[0].set_xticklabels(labels, rotation=40, ha="right", fontsize=7)
        axes[0].set_yticklabels(labels, fontsize=7)
        axes[0].set_title("Mean attention: query (rows) → key (cols)")
        for i in range(len(labels)):
            for j in range(len(labels)):
                axes[0].text(
                    j,
                    i,
                    f"{attention_array[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
    else:
        axes[0].axis("off")
    x = np.arange(len(GROUP_ORDER))
    width = 0.38
    if gate is not None:
        axes[1].bar(x - width / 2, gate, width=width, label="Sigmoid gate mean", color="tab:orange")
    if pool is not None:
        axes[1].bar(x + width / 2, pool, width=width, label="Pooling weight", color="tab:blue")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=40, ha="right", fontsize=7)
    axes[1].set_ylabel("Mean value")
    axes[1].set_title("Gate / pooling statistics")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Semantic Group Interaction (descriptive, not causal)", fontsize=12)
    fig.text(
        0.5,
        0.02,
        "Attention weights are not feature causal contributions.",
        ha="center",
        fontsize=8,
        style="italic",
    )
    fig.subplots_adjust(bottom=0.24, top=0.84, wspace=0.24)
    _watermark(fig, config.is_synthetic)
    _save(fig, path, config.figure_dpi)


def plot_experiment_figures(
    evaluation: Mapping[str, Any],
    history: pd.DataFrame,
    known_classes: Sequence[str],
    figure_dir: Path,
    config: ExperimentConfig,
    model_name: str,
) -> dict[str, str]:
    """生成全部要求的论文图；不可计算的指标使用明确占位图。"""

    plt, average_precision_score, precision_recall_curve = _load_matplotlib()
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    score_name = evaluation["primary_score"]
    known_scores = np.asarray(evaluation["known_scores"])
    unknown_scores = np.asarray(evaluation["unknown_scores"])
    unknown_names = list(evaluation["unknown_names"])

    training_path = figure_dir / "training_curves.png"
    plot_training_curves(history, training_path, config, model_name, plt)
    paths["training_curves"] = str(training_path)

    known_matrix = evaluation["known_metrics"].get("confusion_matrix")
    known_path = figure_dir / "known_confusion_matrix.png"
    if known_matrix is None:
        _placeholder(
            plt,
            known_path,
            "Known Confusion Matrix",
            "Known confusion matrix unavailable.",
            config.is_synthetic,
            config.figure_dpi,
        )
    else:
        plot_confusion_matrix(
            np.asarray(known_matrix),
            list(known_classes),
            known_path,
            "Known-Test Confusion Matrix (no rejection)",
            config,
            plt,
        )
    paths["known_confusion_matrix"] = str(known_path)

    open_confusion = evaluation["openset_confusion"]
    open_path = figure_dir / "openset_confusion_matrix.png"
    if not open_confusion.get("available"):
        _placeholder(
            plt,
            open_path,
            "Open-Set Confusion Matrix",
            _safe_unavailable_message(open_confusion.get("reason")),
            config.is_synthetic,
            config.figure_dpi,
        )
    else:
        labels = list(known_classes) + ["Unknown"]
        plot_confusion_matrix(
            np.asarray(open_confusion["matrix"]),
            labels,
            open_path,
            f"Open-Set Confusion Matrix (unknown id=-1, threshold={evaluation['primary_threshold']:.4f})",
            config,
            plt,
        )
    paths["openset_confusion_matrix"] = str(open_path)

    vacuity_path = figure_dir / "vacuity_distribution.png"
    plot_vacuity_distribution(
        known_scores,
        unknown_scores,
        unknown_names,
        evaluation["primary_threshold"],
        score_name,
        vacuity_path,
        config,
        plt,
    )
    paths["vacuity_distribution"] = str(vacuity_path)

    roc_path = figure_dir / "roc_curve.png"
    plot_roc(known_scores, unknown_scores, roc_path, config, plt)
    paths["roc_curve"] = str(roc_path)

    pr_path = figure_dir / "pr_curve.png"
    plot_pr(
        known_scores,
        unknown_scores,
        pr_path,
        config,
        plt,
        precision_recall_curve,
        average_precision_score,
    )
    paths["pr_curve"] = str(pr_path)

    oscr_path = figure_dir / "oscr_curve.png"
    plot_oscr(evaluation["oscr"], oscr_path, config, plt)
    paths["oscr_curve"] = str(oscr_path)

    prototype_path = figure_dir / "prototype_distance_matrix.png"
    plot_prototypes(
        evaluation.get("prototype_matrix"), known_classes, prototype_path, config, plt
    )
    paths["prototype_distance_matrix"] = str(prototype_path)

    attention_path = figure_dir / "group_attention_statistics.png"
    plot_group_attention(evaluation, attention_path, config, plt)
    paths["group_attention_statistics"] = str(attention_path)
    attention_csv = _save_group_attention_csv(evaluation, figure_dir)
    if attention_csv:
        paths["group_attention_statistics_csv"] = attention_csv
    return paths


__all__ = ["plot_experiment_figures"]
