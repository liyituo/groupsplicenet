"""Independent protocol-A baselines on the exact LW4 time-bin plan.

Fit and calibrate on known train/validation only.  Freeze the baseline bundle,
then wait for the main run to finish before evaluating held-out test samples.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score

from baselines.detectors import DeepKNNScorer, RawMahalanobisDetector, SharedMahalanobisScorer, build_reference_bank, score_energy, score_maxlogit, score_msp
from baselines.mlp import BaselineMLP
from config import ExperimentConfig
from group_splice_data import StrictTimeDataModule
from train_group_splice import class_weights_from_labels, iter_tensor_batches, p95_threshold_numpy
from utils import seed_everything


METHODS = ("Raw Mahalanobis", "CE-MLP + MSP", "CE-MLP + MaxLogit", "CE-MLP + Energy",
           "CE-MLP + Mahalanobis", "CE-MLP + Deep kNN")


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def json_write(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def tensors_only(value: Any) -> Any:
    """Serialize numpy data as tensors, allowing weights_only=True on reload."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OUS":
            return value.tolist()
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: tensors_only(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tensors_only(item) for item in value]
    if isinstance(value, tuple):
        return tuple(tensors_only(item) for item in value)
    return value


def save_bundle(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensors_only(payload), temporary)
    temporary.replace(path)


def gpu_mahalanobis(detector: RawMahalanobisDetector, features: np.ndarray, device: torch.device):
    if device.type != "cuda":
        return detector.min_squared_mahalanobis(features)
    precision = torch.as_tensor(detector.precision, dtype=torch.float64, device=device)
    means = torch.as_tensor(detector.class_means, dtype=torch.float64, device=device)
    mean_proj = means @ precision
    mean_quad = (mean_proj * means).sum(dim=1)
    distances = np.empty(len(features), dtype=np.float64)
    predictions = np.empty(len(features), dtype=np.int64)
    for start in range(0, len(features), 32768):
        block = torch.as_tensor(features[start:start + 32768], dtype=torch.float64, device=device)
        quadratic = ((block @ precision) * block).sum(dim=1, keepdim=True)
        best, pred = (quadratic - 2.0 * (block @ mean_proj.T) + mean_quad).min(dim=1)
        distances[start:start + len(block)] = best.cpu().numpy()
        predictions[start:start + len(block)] = pred.cpu().numpy()
    return distances, predictions


def gpu_knn(scorer: DeepKNNScorer, features: np.ndarray, device: torch.device, chunk: int = 512) -> np.ndarray:
    if device.type != "cuda":
        return scorer.score(features, query_chunk=min(chunk, 128))
    data = np.asarray(features, dtype=np.float64)
    data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
    ref = torch.as_tensor(scorer.reference_features, dtype=torch.float64, device=device)
    k = min(int(scorer.k), len(ref))
    if k < 1:
        raise ValueError("Deep kNN 参考库为空")
    result = np.empty(len(data), dtype=np.float64)
    for start in range(0, len(data), chunk):
        query = torch.as_tensor(data[start:start + chunk], dtype=torch.float64, device=device)
        kth_dot = torch.topk(query @ ref.T, k=k, dim=1, largest=True, sorted=True).values[:, -1]
        result[start:start + len(query)] = torch.sqrt(torch.clamp(2.0 - 2.0 * kth_dot, min=0.0)).cpu().numpy()
    return result


def train_mlp(prepared: Any, device: torch.device, out: Path, *, seed: int, epochs: int,
              batch_size: int, patience: int) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = BaselineMLP(prepared.schema.input_dim, len(prepared.known_classes)).to(device)
    weights = class_weights_from_labels(prepared.y_train, len(prepared.known_classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_x = torch.as_tensor(np.ascontiguousarray(prepared.X_train), dtype=torch.float32, device=device)
    train_y = torch.as_tensor(prepared.y_train, dtype=torch.long, device=device)
    val_x = torch.as_tensor(np.ascontiguousarray(prepared.X_val), dtype=torch.float32, device=device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best, best_epoch, stale = -1.0, 0, 0
    best_state: dict[str, torch.Tensor] = {}
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        loss_sum, seen = 0.0, 0
        for batch_x, batch_y in iter_tensor_batches(train_x, train_y, batch_size, True, generator):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            if not torch.isfinite(loss):
                raise FloatingPointError("CE-MLP 训练出现非有限损失")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += len(batch_y)
            loss_sum += float(loss.item()) * len(batch_y)
        model.eval()
        with torch.inference_mode():
            predictions = np.concatenate([model(val_x[i:i + 65536]).argmax(dim=1).cpu().numpy()
                                          for i in range(0, len(val_x), 65536)])
        score = float(f1_score(prepared.y_val, predictions, labels=np.arange(len(prepared.known_classes)),
                               average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "val_macro_f1": score,
                        "seconds": time.monotonic() - start})
        log(f"CE-MLP epoch={epoch} val_macro_f1={score:.6f} loss={history[-1]['train_loss']:.6f}")
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            save_bundle(out / "mlp_best.pt", {"state_dict": best_state, "epoch": best_epoch,
                                              "best_val_macro_f1": best})
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "best_epoch": best_epoch, "best_val_macro_f1": best, "history": history}


def evaluate_scores(features: np.ndarray, model: BaselineMLP, raw: RawMahalanobisDetector,
                    maha: SharedMahalanobisScorer, knn: DeepKNNScorer, device: torch.device,
                    batch_size: int) -> dict[str, np.ndarray]:
    raw_dist, raw_predictions = gpu_mahalanobis(raw, features, device)
    logits, embedding = model.predict_logits_and_penultimate(features, device, batch_size)
    maha_dist, _ = gpu_mahalanobis(maha.detector, embedding, device)
    scores = {"Raw Mahalanobis": raw_dist, "CE-MLP + MSP": score_msp(logits),
              "CE-MLP + MaxLogit": score_maxlogit(logits), "CE-MLP + Energy": score_energy(logits),
              "CE-MLP + Mahalanobis": maha_dist, "CE-MLP + Deep kNN": gpu_knn(knn, embedding, device),
              "_raw_predictions": raw_predictions, "_mlp_predictions": logits.argmax(axis=1)}
    return scores


def fit(config: ExperimentConfig, output: Path, *, device: torch.device, epochs: int,
        batch_size: int, patience: int, max_reference: int, k: int) -> Path:
    seed_everything(config.seed, deterministic=False)
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / "freeze_bundle.pt"
    if frozen_path.exists() or (output / "mlp_best.pt").exists():
        raise FileExistsError(f"基线输出目录已有权重，禁止覆盖：{output}")
    module = StrictTimeDataModule(config)
    prepared = module.prepare()
    if len(prepared.X_known_test) or len(prepared.X_unknown_test):
        raise RuntimeError("基线冻结前不得物化测试集")
    log(f"基线复用 LW4 划分：train={len(prepared.y_train)} val={len(prepared.y_val)}")
    identity = {"split_version": prepared.audit["strict_split"]["version"],
                "feature_hash": prepared.schema.feature_hash,
                "train_row_ids_sha256": sha_array(prepared.split_row_ids["train"]),
                "val_row_ids_sha256": sha_array(prepared.split_row_ids["val"]),
                "train_count": len(prepared.y_train), "val_count": len(prepared.y_val)}
    json_write(output / "split_identity.json", identity)

    log("拟合原始特征 Mahalanobis（仅已知训练集）")
    raw = RawMahalanobisDetector.fit(prepared.X_train, prepared.y_train)
    cpu_d, cpu_c = raw.min_squared_mahalanobis(prepared.X_val[:32])
    gpu_d, gpu_c = gpu_mahalanobis(raw, prepared.X_val[:32], device)
    if not np.allclose(cpu_d, gpu_d, atol=1e-6, rtol=1e-8) or not np.array_equal(cpu_c, gpu_c):
        raise AssertionError("加速 Mahalanobis 与原计算不一致")

    log("开始独立 CE-MLP 训练（只按已知验证 Macro-F1 选模）")
    result = train_mlp(prepared, device, output, seed=config.seed, epochs=epochs,
                       batch_size=batch_size, patience=patience)
    model: BaselineMLP = result["model"]
    bank = build_reference_bank(prepared.X_train, prepared.y_train, prepared.split_row_ids["train"],
                                max_per_class=max_reference, seed=config.seed)
    _, reference = model.predict_logits_and_penultimate(bank["features"], device, batch_size)
    maha = SharedMahalanobisScorer.fit(reference, bank["labels"])
    knn = DeepKNNScorer.from_bank({"features": reference}, k=k)
    original_knn = knn.score(reference[:8], query_chunk=8)
    accelerated_knn = gpu_knn(knn, reference[:8], device)
    if not np.allclose(original_knn, accelerated_knn, atol=1e-9, rtol=1e-9):
        raise AssertionError("加速 Deep kNN 与原计算不一致")

    log("仅使用已知验证集拟合并冻结六个阈值")
    validation = evaluate_scores(prepared.X_val, model, raw, maha, knn, device, batch_size)
    calibration = {}
    for name in METHODS:
        threshold = p95_threshold_numpy(validation[name], 0.95)
        calibration[name] = {"threshold": threshold, "val_rejection_rate": float((validation[name] > threshold).mean()),
                             "n_val": len(validation[name]), "quantile": 0.95}
    payload = {"version": "lw4-independent-baselines-v1", "seed": config.seed,
               "strict_split": prepared.audit["strict_split"], "preprocessor": prepared.preprocessor.to_dict(),
               "known_classes": list(prepared.known_classes), "unknown_classes": list(prepared.unknown_classes),
               "identity": identity, "mlp": {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                   "input_dim": prepared.schema.input_dim, "num_classes": len(prepared.known_classes),
                   "hidden_dims": list(model.hidden_dims), "best_epoch": result["best_epoch"],
                   "best_val_macro_f1": result["best_val_macro_f1"]},
               "raw_mahalanobis": raw.to_dict(), "embedding_mahalanobis": maha.detector.to_dict(),
               "deep_knn": knn.to_dict(), "reference_bank": {"row_ids": bank["row_ids"],
                   "labels": bank["labels"], "per_class_counts": bank["per_class_counts"],
                   "max_per_class": max_reference, "seed": config.seed, "k": k},
               "calibration": calibration, "test_materialized_at_freeze": False}
    save_bundle(frozen_path, payload)
    json_write(output / "calibration.json", {"calibration": calibration, "identity": identity,
               "best_epoch": result["best_epoch"], "best_val_macro_f1": result["best_val_macro_f1"],
               "history": result["history"], "reference_count": len(bank["labels"]), "k": k})
    log(f"基线模型和阈值已冻结：{frozen_path}")
    del validation, prepared, module, model, bank, reference, raw, maha, knn, result, payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return frozen_path


def main_process_running(lw4_root: Path) -> bool:
    pid_file = lw4_root / "run.pid"
    if not pid_file.exists():
        return False
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"train_group_splice.py" in cmdline
    except (OSError, ValueError):
        return False


def wait_for_main_and_verify(
    lw4_root: Path, frozen: dict[str, Any], *, wait: bool = True
) -> dict[str, Any] | None:
    path = lw4_root / "CICIDS2018_A_group_swap" / "seed_42" / "freeze_bundle.pt"
    if not wait:
        log("按请求跳过等待主模型，直接用基线冻结包物化测试集")
        return None
    log("等待主模型结束后再读取测试集，避免主模型及基线同时物化测试数据")
    while main_process_running(lw4_root):
        time.sleep(60)
    if not path.is_file():
        raise RuntimeError("LW4 主模型尚无冻结包，禁止基线读取未知测试集；保留已冻结的基线权重。")
    main = torch.load(path, map_location="cpu", weights_only=True)
    if main.get("strict_split") != frozen["strict_split"]:
        raise RuntimeError("主模型和基线时间箱计划不一致，禁止比较。")
    for key in ("feature_names", "log1p_mask", "median", "scaler_mean", "scaler_scale"):
        left, right = main["preprocessor"][key], frozen["preprocessor"][key]
        equal = left == right if key == "feature_names" else np.array_equal(np.asarray(left), np.asarray(right))
        if not equal:
            raise RuntimeError(f"主模型和基线预处理参数不同：{key}")
    thresholds = main.get("thresholds", {})
    if not math.isfinite(float(thresholds.get("unknown_threshold", float("inf")))):
        raise RuntimeError("主模型未知拒识阈值未冻结")
    log("主模型与基线的时间箱计划、训练预处理及主阈值核对通过")
    return main


def compute_metrics(known: dict[str, np.ndarray], unknown: dict[str, np.ndarray],
                    labels: np.ndarray, names: np.ndarray, frozen: dict[str, Any]):
    classes = frozen["known_classes"]
    unknown_classes = frozen["unknown_classes"]
    summary, by_unknown, by_known = [], [], []
    blocks = {}
    for method in METHODS:
        ks = np.asarray(known[method], dtype=np.float64)
        us = np.asarray(unknown[method], dtype=np.float64)
        if not np.isfinite(ks).all() or not np.isfinite(us).all():
            raise ValueError(f"{method} 出现非有限分数")
        threshold = float(frozen["calibration"][method]["threshold"])
        predictions = np.asarray(known["_raw_predictions" if method == "Raw Mahalanobis" else "_mlp_predictions"])
        rejected = ks > threshold
        post = np.where(rejected, -1, predictions)
        y = np.r_[np.zeros(len(ks), dtype=np.int8), np.ones(len(us), dtype=np.int8)]
        scores = np.r_[ks, us]
        row = {"method": method, "auroc": float(roc_auc_score(y, scores)),
               "aupr_unknown": float(average_precision_score(y, scores)),
               "known_rejection_rate_test": float(rejected.mean()),
               "unknown_detection_rate_p95": float((us > threshold).mean()),
               "known_macro_f1_pre_rejection": float(f1_score(labels, predictions, labels=np.arange(len(classes)), average="macro", zero_division=0)),
               "known_macro_f1_post_rejection": float(f1_score(labels, post, labels=np.arange(len(classes)), average="macro", zero_division=0)),
               "known_accuracy": float(accuracy_score(labels, predictions)),
               "val_rejection_rate": float(frozen["calibration"][method]["val_rejection_rate"]),
               "val_p95_threshold": threshold, "n_known": len(ks), "n_unknown": len(us)}
        family_rows = []
        for family in unknown_classes:
            family_scores = us[names == family]
            if not len(family_scores):
                raise ValueError(f"未知类别测试样本为空：{family}")
            yy = np.r_[np.zeros(len(ks), dtype=np.int8), np.ones(len(family_scores), dtype=np.int8)]
            ss = np.r_[ks, family_scores]
            entry = {"method": method, "unknown_class": family, "n_samples": len(family_scores),
                     "auroc_vs_known": float(roc_auc_score(yy, ss)),
                     "aupr_vs_known": float(average_precision_score(yy, ss)),
                     "unknown_detection_rate": float((family_scores > threshold).mean())}
            family_rows.append(entry)
            by_unknown.append(entry)
        row["macro_auroc_four_unknown"] = float(np.mean([item["auroc_vs_known"] for item in family_rows]))
        pre_p, pre_r, pre_f1, support = precision_recall_fscore_support(labels, predictions, labels=np.arange(len(classes)), zero_division=0)
        _, _, post_f1, _ = precision_recall_fscore_support(labels, post, labels=np.arange(len(classes)), zero_division=0)
        for index, name in enumerate(classes):
            mask = labels == index
            by_known.append({"method": method, "known_class": name, "n_samples": int(support[index]),
                             "precision_pre_rejection": float(pre_p[index]), "recall_pre_rejection": float(pre_r[index]),
                             "f1_pre_rejection": float(pre_f1[index]), "f1_post_rejection": float(post_f1[index]),
                             "known_rejection_rate": float(rejected[mask].mean())})
        summary.append(row)
        blocks[method] = {"overall": row, "per_unknown_class": family_rows}
        log(f"完成 {method}: AUROC={row['auroc']:.5f} 未知检出率={row['unknown_detection_rate_p95']:.5f}")
    return summary, by_unknown, by_known, blocks


def evaluate(
    config: ExperimentConfig,
    output: Path,
    bundle_path: Path,
    *,
    device: torch.device,
    batch_size: int,
    wait_for_main: bool = True,
) -> None:
    frozen = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if frozen.get("version") != "lw4-independent-baselines-v1" or frozen.get("test_materialized_at_freeze"):
        raise ValueError("基线冻结包不符合 LW4 测试隔离要求")
    main = wait_for_main_and_verify(config.output_dir, frozen, wait=wait_for_main)
    prepared = StrictTimeDataModule(config).prepare_test_from_frozen(frozen)
    model = BaselineMLP(int(frozen["mlp"]["input_dim"]), int(frozen["mlp"]["num_classes"]),
                        hidden_dims=tuple(frozen["mlp"]["hidden_dims"])).to(device)
    model.load_state_dict(frozen["mlp"]["state_dict"])
    raw = RawMahalanobisDetector.from_dict(frozen["raw_mahalanobis"])
    maha = SharedMahalanobisScorer(RawMahalanobisDetector.from_dict(frozen["embedding_mahalanobis"]))
    knn = DeepKNNScorer.from_dict(frozen["deep_knn"])
    log(f"测试集评分：已知={len(prepared.y_known_test)} 未知={len(prepared.y_unknown_names)}")
    with torch.inference_mode():
        known = evaluate_scores(prepared.X_known_test, model, raw, maha, knn, device, batch_size)
        unknown = evaluate_scores(prepared.X_unknown_test, model, raw, maha, knn, device, batch_size)
    np.savez(output / "known_scores.npz", **known)
    np.savez(output / "unknown_scores.npz", **unknown)
    summary, per_unknown, per_known, blocks = compute_metrics(
        known, unknown, prepared.y_known_test, np.asarray(prepared.y_unknown_names, dtype=str), frozen)
    csv_write(output / "baseline_summary.csv", summary)
    csv_write(output / "baseline_per_unknown.csv", per_unknown)
    csv_write(output / "baseline_per_known.csv", per_known)
    json_write(output / "metrics.json", {"identity": frozen["identity"], "methods": blocks,
               "main_split_and_preprocessor_match": main is not None, "main_best_epoch": None if main is None else main.get("best_epoch"),
               "evaluated_before_main_freeze": main is None,
               "known_f1_after_rejection": "rejected known samples count as false negatives"})
    log(f"六项基线与逐类指标已保存：{output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--lw4-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-ref-per-class", type=int, default=15000)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--eval-only", action="store_true", help="只评测已有 freeze_bundle.pt，不再拟合。")
    parser.add_argument("--no-wait-main", action="store_true", help="不等主模型训完，立即物化测试集。")
    args = parser.parse_args()
    config = ExperimentConfig(dataset="CICIDS2018", protocol="A", data_dir=args.data_dir,
                              output_dir=args.lw4_root, seed=args.seed, split_strategy="group",
                              group_key="time", group_time_bin_seconds=30, materialize_test_splits=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    frozen = args.output_dir / "freeze_bundle.pt"
    if args.eval_only:
        if not frozen.is_file():
            raise SystemExit(f"评测需要已有冻结包：{frozen}")
    else:
        frozen = fit(config, args.output_dir, device=device, epochs=args.epochs, batch_size=args.batch_size,
                     patience=args.patience, max_reference=args.max_ref_per_class, k=args.knn_k)
    evaluate(config, args.output_dir, frozen, device=device, batch_size=max(args.batch_size, 4096),
             wait_for_main=not args.no_wait_main)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
