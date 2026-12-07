"""Train and evaluate CADE (USENIX Security 2021, sota2) under the strict LW4 protocol.

Preserves all four CADE modules without omission:
  1. Target Classifier (MLPClassifier: [71, 30, 8], Dropout=0.2, Adam lr=1e-3, bs=256, 30 epochs)
  2. Contrastive Autoencoder (Symmetric AE [71, 64, 32, 16, 8], contrastive + MSE loss,
     similar_ratio=0.25, margin=10.0, lambda_1=0.1, lr=1e-4, bs=512, 250 epochs)
  3. Centroid & MAD Drift Detector (class centroids, median distance, MAD=1.4826*median(|d-med|),
     anomaly score min_i |d(z, mu_i) - med_i| / mad_i, plus frozen LW4 P95 & CADE MAD=3.5 cutoffs)
  4. Distance-Based Drift Explanation (OptimizeExp with Concrete Gumbel mask * m1, ElasticNet,
     adaptive lambda scheduling, and centroid-crossing verification via feature perturbation)

Zero test or unknown samples are loaded or materialized prior to freezing the model bundle
and validation threshold.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


TRAINING_REVISION = "cade_lw4_strict_v1"
SEED = 42


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def tensors_only(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OUS":
            return value.tolist()
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: tensors_only(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tensors_only(v) for v in value)
    return value


def write_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(tensors_only(payload), tmp)
    tmp.replace(path)


def xavier_zero_init(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class CADEMLPClassifier(nn.Module):
    """Module 1: CADE target MLP classifier ([71, 30, 8], ReLU, Dropout=0.2)."""

    def __init__(self, input_dim: int = 71, hidden_dims: tuple[int, ...] = (30,), num_classes: int = 8, dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_d = h
        layers.append(nn.Linear(in_d, num_classes))
        self.net = nn.Sequential(*layers)
        xavier_zero_init(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CADEContrastiveAE(nn.Module):
    """Module 2: CADE symmetric Contrastive Autoencoder ([71, 64, 32, 16, 8])."""

    def __init__(self, dims: tuple[int, ...] = (71, 64, 32, 16, 8)) -> None:
        super().__init__()
        self.dims = tuple(dims)
        enc_layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            enc_layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                enc_layers.append(nn.ReLU())
        dec_layers: list[nn.Module] = []
        rev = list(reversed(dims))
        for i in range(len(rev) - 1):
            dec_layers.append(nn.Linear(rev[i], rev[i + 1]))
            if i < len(rev) - 2:
                dec_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*enc_layers)
        self.decoder = nn.Sequential(*dec_layers)
        xavier_zero_init(self)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat


def binary_metrics(ks: np.ndarray, us: np.ndarray, threshold: float) -> dict[str, Any]:
    if not len(ks) or not len(us):
        return {"available": False, "n_known": int(len(ks)), "n_unknown": int(len(us))}
    labels = np.concatenate((np.zeros(len(ks), dtype=np.int8), np.ones(len(us), dtype=np.int8)))
    values = np.concatenate((ks, us))
    return {
        "available": True,
        "n_known": int(len(ks)),
        "n_unknown": int(len(us)),
        "auroc": float(roc_auc_score(labels, values)),
        "aupr_unknown": float(average_precision_score(labels, values)),
        "known_rejection_rate": float((ks > threshold).mean()),
        "unknown_detection_rate": float((us > threshold).mean()),
        "threshold": float(threshold),
        "score_direction": "higher_is_more_unknown",
    }


def make_lw4_config(reference: dict[str, Any], data_dir: Path, output: Path):
    from config import ExperimentConfig

    split = reference["strict_split"]
    if split["version"] != "group-splice-time30-known-stratified-v2" or split["seed"] != 42:
        raise ValueError("Expected LW4 seed-42 strict time-bin plan")
    return ExperimentConfig(
        data_dir=data_dir,
        output_dir=output,
        dataset="CICIDS2018",
        protocol="A",
        known_classes=tuple(reference["known_classes"]),
        unknown_classes=tuple(reference["unknown_classes"]),
        seed=split["seed"],
        split_strategy="group",
        group_key="time",
        group_time_bin_seconds=split["group_time_bin_seconds"],
        train_ratio=split["train_ratio"],
        val_ratio=split["val_ratio"],
        test_ratio=split["test_ratio"],
        duplicate_conflict_policy=split["duplicate_conflict_policy"],
        use_log1p=split["use_log1p"],
        materialize_test_splits=False,
        make_figures=False,
        device="cuda",
    )


def open_and_verify_known_cache(cache_dir: Path, bundle_path: Path, split_identity_path: Path, reference: dict[str, Any]):
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["reference_bundle_sha256"] != sha_file(bundle_path):
        raise ValueError("Cache reference_bundle_sha256 differs from LW4 bundle")
    expected = json.loads(split_identity_path.read_text(encoding="utf-8"))
    for k, v in manifest["known_split_identity"].items():
        if expected.get(k) != v:
            raise ValueError(f"Cached known_split_identity differs from LW4 on {k}")
    if (
        manifest["features"] != reference["feature_hash"]
        or manifest["test_features_materialized"] is not False
        or manifest["preprocessor_matches_lw4"] is not True
    ):
        raise ValueError("Unexpected cache schema or test materialization state")
    arrays: dict[str, np.ndarray] = {}
    for name in ("X_train", "y_train", "X_val", "y_val"):
        target = cache_dir / f"{name}.npy"
        info = manifest["files"][name]
        if target.stat().st_size != info["size"] or sha_file(target) != info["sha256"]:
            raise ValueError(f"Corrupt cache file {name}")
        arr = np.load(target, mmap_mode="r", allow_pickle=False)
        if list(arr.shape) != info["shape"] or str(arr.dtype) != info["dtype"]:
            raise ValueError(f"Shape/dtype mismatch for {name}")
        arrays[name] = arr
    if arrays["X_train"].shape != (expected["train_count"], 71) or arrays["X_val"].shape != (expected["val_count"], 71):
        raise ValueError("Cached feature shapes inconsistent with LW4")
    return arrays, manifest, expected


def train_module1_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va_np: np.ndarray,
    num_classes: int,
    output_dir: Path,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    dropout: float = 0.2,
) -> tuple[CADEMLPClassifier, dict[str, Any]]:
    print("\n=== Module 1: Training CADE MLPClassifier [71, 30, 8] ===", flush=True)
    mlp = CADEMLPClassifier(input_dim=71, hidden_dims=(30,), num_classes=num_classes, dropout=dropout).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=lr, capturable=True, fused=True)
    crit = nn.CrossEntropyLoss()

    n_train = len(x_tr)
    nb = n_train // batch_size
    static_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mlp.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            bx = x_tr.index_select(0, static_idx)
            by = y_tr.index_select(0, static_idx)
            loss = crit(mlp(bx), by)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        bx = x_tr.index_select(0, static_idx)
        by = y_tr.index_select(0, static_idx)
        loss = crit(mlp(bx), by)
        loss.backward()
        opt.step()
        loss_acc.add_(loss.detach())

    best_f1 = -1.0
    best_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []
    labels_arr = np.arange(num_classes)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        mlp.train()
        loss_acc.zero_()
        perm = torch.randperm(n_train, device=device)[: nb * batch_size].view(nb, batch_size)
        for b in range(nb):
            static_idx.copy_(perm[b])
            graph.replay()
        torch.cuda.synchronize()
        mean_loss = float(loss_acc.item()) / nb
        if not np.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite MLP training loss at epoch {epoch}")

        mlp.eval()
        preds_chunks = []
        with torch.inference_mode():
            for s in range(0, len(x_va), 65536):
                preds_chunks.append(mlp(x_va[s : s + 65536]).argmax(dim=1).cpu().numpy())
        pred_va = np.concatenate(preds_chunks)
        val_f1 = float(f1_score(y_va_np, pred_va, labels=labels_arr, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_va_np, pred_va))
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": mean_loss, "val_macro_f1": val_f1, "val_acc": val_acc, "seconds": dt})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            write_torch(output_dir / "best_mlp.pt", {"model": best_state, "epoch": epoch, "val_macro_f1": val_f1, "val_acc": val_acc})
        print(f"MLP epoch {epoch:2d}/{epochs} | loss={mean_loss:.5f} | val_macro_f1={val_f1:.6f} | val_acc={val_acc:.6f} | best={best_f1:.6f} ({dt:.2f}s)", flush=True)

    write_json(output_dir / "mlp_history.json", history)
    mlp.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mlp.eval()
    return mlp, {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "best_val_acc": best_acc, "epochs": epochs}


def train_module2_cae(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    output_dir: Path,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 512,
    similar_ratio: float = 0.25,
    margin: float = 10.0,
    lambda_1: float = 0.1,
    lr: float = 1e-4,
) -> tuple[CADEContrastiveAE, dict[str, Any]]:
    print("\n=== Module 2: Training CADE ContrastiveAE [71, 64, 32, 16, 8] ===", flush=True)
    if batch_size % 4 != 0:
        raise ValueError("cae batch_size must be a multiple of 4")
    half_size = batch_size // 2
    num_sim = int(batch_size * similar_ratio)
    n_train = len(x_tr)
    nb = n_train // half_size

    cae = CADEContrastiveAE((71, 64, 32, 16, 8)).to(device)
    opt = torch.optim.Adam(cae.parameters(), lr=lr, capturable=True, fused=True)

    cls_idx = [torch.nonzero(y_tr == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
    nocls_idx = [torch.nonzero(y_tr != c, as_tuple=False).squeeze(1) for c in range(num_classes)]

    static_pair_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    is_same = torch.cat([
        torch.ones(num_sim, dtype=torch.float32, device=device),
        torch.zeros(half_size - num_sim, dtype=torch.float32, device=device),
    ])
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    cl_acc = torch.zeros((), dtype=torch.float32, device=device)
    ae_acc = torch.zeros((), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cae.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            bx = x_tr.index_select(0, static_pair_idx)
            z, x_hat = cae(bx)
            d = torch.sqrt(torch.sum((z[:half_size] - z[half_size:]) ** 2, dim=1) + 1e-10)
            cl = torch.mean(is_same * d + (1.0 - is_same) * torch.relu(margin - d))
            al = torch.mean((bx - x_hat) ** 2)
            loss = lambda_1 * cl + al
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        bx = x_tr.index_select(0, static_pair_idx)
        z, x_hat = cae(bx)
        d = torch.sqrt(torch.sum((z[:half_size] - z[half_size:]) ** 2, dim=1) + 1e-10)
        cl = torch.mean(is_same * d + (1.0 - is_same) * torch.relu(margin - d))
        al = torch.mean((bx - x_hat) ** 2)
        loss = lambda_1 * cl + al
        loss.backward()
        opt.step()
        loss_acc.add_(loss.detach())
        cl_acc.add_(cl.detach())
        ae_acc.add_(al.detach())

    min_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        cae.train()
        loss_acc.zero_()
        cl_acc.zero_()
        ae_acc.zero_()

        perm = torch.randperm(n_train, device=device)[: nb * half_size].view(nb, half_size)
        ly = y_tr[perm]
        right_sim = torch.empty((nb, num_sim), dtype=torch.long, device=device)
        right_dis = torch.empty((nb, half_size - num_sim), dtype=torch.long, device=device)
        ly_sim = ly[:, :num_sim]
        ly_dis = ly[:, num_sim:]
        for c in range(num_classes):
            ms = ly_sim == c
            ns = int(ms.sum().item())
            if ns > 0:
                p_sim = cls_idx[c]
                right_sim[ms] = p_sim[torch.randint(0, len(p_sim), (ns,), device=device)]
            md = ly_dis == c
            nd = int(md.sum().item())
            if nd > 0:
                p_dis = nocls_idx[c]
                right_dis[md] = p_dis[torch.randint(0, len(p_dis), (nd,), device=device)]
        epoch_pairs = torch.cat([perm, right_sim, right_dis], dim=1)  # (nb, 512)

        for b in range(nb):
            static_pair_idx.copy_(epoch_pairs[b])
            graph.replay()
        torch.cuda.synchronize()

        cur_loss = float(loss_acc.item()) / nb
        cur_cl = float(cl_acc.item()) / nb
        cur_ae = float(ae_acc.item()) / nb
        if not np.isfinite(cur_loss):
            raise FloatingPointError(f"Non-finite CAE loss at epoch {epoch}")
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "loss": cur_loss, "contrastive_loss": cur_cl, "ae_loss": cur_ae, "seconds": dt})
        if cur_loss < min_loss:
            min_loss = cur_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in cae.state_dict().items()}
            write_torch(output_dir / "best_cae.pt", {"model": best_state, "epoch": epoch, "loss": cur_loss})
        print(f"CAE epoch {epoch:2d}/{epochs} | loss={cur_loss:.6f} (cl={cur_cl:.6f}, ae={cur_ae:.6f}) | best={min_loss:.6f} ({dt:.2f}s)", flush=True)

    write_json(output_dir / "cae_history.json", history)
    cae.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    cae.eval()
    return cae, {"best_epoch": best_epoch, "best_loss": min_loss, "epochs": epochs}


@torch.inference_mode()
def encode_chunks(cae: CADEContrastiveAE, x: np.ndarray | torch.Tensor, device: torch.device, batch_size: int = 65536) -> np.ndarray:
    cae.eval()
    outs = []
    n = len(x)
    for s in range(0, n, batch_size):
        chunk = x[s : s + batch_size]
        t = chunk if isinstance(chunk, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(chunk), dtype=torch.float32, device=device)
        outs.append(cae.encode(t).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.inference_mode()
def predict_mlp_chunks(mlp: CADEMLPClassifier, x: np.ndarray | torch.Tensor, device: torch.device, batch_size: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    mlp.eval()
    preds, probs = [], []
    n = len(x)
    for s in range(0, n, batch_size):
        chunk = x[s : s + batch_size]
        t = chunk if isinstance(chunk, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(chunk), dtype=torch.float32, device=device)
        pr = F.softmax(mlp(t), dim=-1)
        probs.append(pr.max(dim=-1).values.cpu().numpy())
        preds.append(pr.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def score_cade_detector(
    z: np.ndarray,
    centroids: np.ndarray,
    dis_medians: np.ndarray,
    mad_family: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Module 3 scoring from cade/detect.py L671-678."""
    n = len(z)
    k = len(centroids)
    closest_family = np.empty(n, dtype=np.int64)
    min_dis = np.empty(n, dtype=np.float64)
    min_anomaly_score = np.empty(n, dtype=np.float64)
    closest_anomaly_score = np.empty(n, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    c64 = np.asarray(centroids, dtype=np.float64)
    m64 = np.asarray(dis_medians, dtype=np.float64)[None, :]
    mad64 = np.maximum(np.asarray(mad_family, dtype=np.float64), 1e-12)[None, :]
    for s in range(0, n, 65536):
        zb = z64[s : s + 65536]
        dis = np.sqrt(np.sum((zb[:, None, :] - c64[None, :, :]) ** 2, axis=2))
        anom = np.abs(dis - m64) / mad64
        cf = dis.argmin(axis=1)
        closest_family[s : s + len(zb)] = cf
        min_dis[s : s + len(zb)] = dis[np.arange(len(zb)), cf]
        min_anomaly_score[s : s + len(zb)] = anom.min(axis=1)
        closest_anomaly_score[s : s + len(zb)] = anom[np.arange(len(zb)), cf]
    if not np.isfinite(min_anomaly_score).all():
        raise FloatingPointError("Non-finite CADE anomaly scores")
    return closest_family, min_dis, min_anomaly_score, closest_anomaly_score


def compute_cade_inspection_pr_curve(
    known_min_dis: np.ndarray,
    known_scores: np.ndarray,
    unknown_min_dis: np.ndarray,
    unknown_scores: np.ndarray,
    mad_threshold: float = 3.5,
) -> dict[str, Any]:
    """Replicate cade/evaluate.py one-by-one inspection effort P/R/best-F1 among flagged drift samples."""
    mask_k = known_scores > mad_threshold
    mask_u = unknown_scores > mad_threshold
    flagged_dis = np.concatenate([known_min_dis[mask_k], unknown_min_dis[mask_u]])
    flagged_is_unk = np.concatenate([
        np.zeros(int(mask_k.sum()), dtype=np.int8),
        np.ones(int(mask_u.sum()), dtype=np.int8),
    ])
    total_unk = int(len(unknown_scores))
    if len(flagged_dis) == 0:
        return {"n_flagged": 0, "best_inspection_count": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    order = np.argsort(-flagged_dis, kind="mergesort")
    tp = np.cumsum(flagged_is_unk[order], dtype=np.float64)
    effort = np.arange(1, len(order) + 1, dtype=np.float64)
    prec = tp / effort
    rec = tp / float(max(total_unk, 1))
    denom = prec + rec
    f1_arr = np.where(denom > 0, 2.0 * prec * rec / denom, 0.0)
    best_idx = int(np.argmax(f1_arr))
    return {
        "mad_threshold": float(mad_threshold),
        "n_flagged": int(len(order)),
        "n_flagged_known": int(mask_k.sum()),
        "n_flagged_unknown": int(mask_u.sum()),
        "best_inspection_count": best_idx + 1,
        "best_inspection_percent": float((best_idx + 1) / len(order)),
        "precision": float(prec[best_idx]),
        "recall": float(rec[best_idx]),
        "f1": float(f1_arr[best_idx]),
    }


def explain_drift_instance_pytorch(
    x_target: np.ndarray,
    closest_sample: np.ndarray,
    centroid: np.ndarray,
    distance_lowerbound: float,
    encoder: nn.Module,
    device: torch.device,
    batch_size: int = 10,
    num_sync: int = 50,
    num_changed_fea: int = 1,
    epochs: int = 250,
    lr: float = 1e-2,
    lambda_1: float = 1e-3,
    temp: float = 0.1,
    lambda_patience: int = 20,
    lambda_multiplier: float = 1.5,
    early_stop_patience: int = 10,
    iteration_threshold: float = 1e-4,
    display_interval: int = 10,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float, int]:
    """Module 4: CADE OptimizeExp (cade/mask_exp_by_distance_mask_m1.py) in PyTorch."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    dim = len(x_target)
    m1_np = (x_target != closest_sample).astype(np.float32)

    sync_x = np.repeat(x_target[None, :], num_sync, axis=0)
    diff_coords = np.flatnonzero(m1_np > 0)
    if len(diff_coords) > 0:
        for i in range(num_sync):
            picks = rng.choice(diff_coords, size=min(num_changed_fea, len(diff_coords)), replace=False)
            sync_x[i, picks] = closest_sample[picks]
    input_np = np.vstack([x_target[None, :], sync_x]).astype(np.float32)

    input_t = torch.as_tensor(input_np, dtype=torch.float32, device=device)
    anchor_t = torch.as_tensor(closest_sample[None, :], dtype=torch.float32, device=device)
    cent_t = torch.as_tensor(centroid[None, :], dtype=torch.float32, device=device)
    m1_t = torch.as_tensor(m1_np, dtype=torch.float32, device=device)

    p = nn.Parameter(torch.rand(dim, device=device))
    opt = torch.optim.Adam([p], lr=lr)

    loss_best = float("inf")
    loss_sparse_best = float("inf")
    loss_last = float("inf")
    loss_sparse_last = float("inf")
    mask_best: np.ndarray | None = None
    early_stop_cnt = 0
    lam_up = 0
    lam_dn = 0
    lam = float(lambda_1)
    eps = 1e-7
    n_samples = len(input_np)
    num_batches = (n_samples + batch_size - 1) // batch_size

    for param in encoder.parameters():
        param.requires_grad_(False)
    encoder.eval()

    for step in range(epochs):
        loss_tmp, exp_tmp, reg_tmp = [], [], []
        for b in range(num_batches):
            xb = input_t[b * batch_size : min((b + 1) * batch_size, n_samples)]
            bsz = len(xb)
            opt.zero_grad(set_to_none=True)
            p_norm = torch.clamp(p, 0.0, 1.0)
            u = torch.rand((bsz, dim), device=device).clamp(eps, 1.0 - eps)
            logit = (
                torch.log(p_norm + eps)
                - torch.log(1.0 - p_norm + eps)
                + torch.log(u)
                - torch.log(1.0 - u)
            ) / temp
            c_mask = torch.sigmoid(logit)
            eff = c_mask * m1_t
            x_exp = xb * (1.0 - eff) + anchor_t * eff
            z_exp = encoder(x_exp)
            loss_exp = torch.mean(torch.sqrt(torch.sum((z_exp - cent_t) ** 2, dim=1) + 1e-10))
            pm = p_norm * m1_t
            loss_reg = torch.sum(torch.abs(pm)) + torch.sqrt(torch.sum(pm ** 2) + 1e-12)
            loss = loss_exp + lam * loss_reg
            loss.backward()
            opt.step()
            with torch.no_grad():
                p.clamp_(0.0, 1.0)
            loss_tmp.append(float(loss.detach().item()))
            exp_tmp.append(float(loss_exp.detach().item()))
            reg_tmp.append(float(loss_reg.detach().item()))

        avg_loss = sum(loss_tmp) / len(loss_tmp)
        avg_exp = sum(exp_tmp) / len(exp_tmp)
        avg_reg = sum(reg_tmp) / len(reg_tmp)

        if avg_exp <= distance_lowerbound:
            lam_up += 1
            if lam_up >= lambda_patience:
                lam *= lambda_multiplier
                lam_up = 0
        else:
            lam_dn += 1
            if lam_dn >= lambda_patience:
                lam /= lambda_multiplier
                lam_dn = 0

        if abs(avg_loss - loss_last) < iteration_threshold or abs(avg_reg - loss_sparse_last) < iteration_threshold:
            early_stop_cnt += 1

        if avg_exp <= distance_lowerbound and early_stop_cnt >= early_stop_patience:
            with torch.no_grad():
                mask_best = (torch.clamp(p, 0.0, 1.0) * m1_t).cpu().numpy()
            break

        if (step + 1) % display_interval == 0:
            if avg_loss < loss_best or avg_reg < loss_sparse_best:
                loss_best = min(loss_best, avg_loss)
                loss_sparse_best = min(loss_sparse_best, avg_reg)
                with torch.no_grad():
                    mask_best = (torch.clamp(p, 0.0, 1.0) * m1_t).cpu().numpy()

        loss_last = avg_loss
        loss_sparse_last = avg_reg

    if mask_best is None:
        with torch.no_grad():
            mask_best = (torch.clamp(p, 0.0, 1.0) * m1_t).cpu().numpy()

    imp = np.flatnonzero(mask_best >= 0.5)
    if len(imp) == 0 and np.any(mask_best > 0):
        order = np.argsort(-mask_best)
        imp = order[: max(1, min(10, int((mask_best > 0).sum())))]

    x_pert = x_target.copy()
    x_pert[imp] = closest_sample[imp]
    with torch.inference_mode():
        orig_z = encoder(torch.as_tensor(x_target[None, :], dtype=torch.float32, device=device)).cpu().numpy()[0]
        pert_z = encoder(torch.as_tensor(x_pert[None, :], dtype=torch.float32, device=device)).cpu().numpy()[0]
    orig_dist = float(np.linalg.norm(orig_z - centroid))
    pert_dist = float(np.linalg.norm(pert_z - centroid))
    return mask_best, orig_dist, pert_dist, int(len(imp))


def run_module4_explanation(
    cae: CADEContrastiveAE,
    x_unknown: np.ndarray,
    unk_names: np.ndarray,
    unk_closest: np.ndarray,
    unk_scores: np.ndarray,
    centroids: np.ndarray,
    closest_samples: np.ndarray,
    distance_lowerbounds: np.ndarray,
    mad_threshold: float,
    output_dir: Path,
    device: torch.device,
    max_per_class: int = 50,
) -> dict[str, Any]:
    print("\n=== Module 4: Running CADE Distance-Based Drift Explanation (distance_mm1) ===", flush=True)
    rng = np.random.default_rng(SEED)
    selected_idx: list[int] = []
    for name in sorted(set(map(str, unk_names))):
        cls_pos = np.flatnonzero(unk_names == name)
        flagged = cls_pos[unk_scores[cls_pos] > mad_threshold]
        pool = flagged if len(flagged) >= max_per_class else cls_pos[np.argsort(-unk_scores[cls_pos])]
        selected_idx.extend(pool[:max_per_class].tolist())

    masks = []
    orig_dists = []
    pert_dists = []
    imp_lens = []
    success_flags = []
    per_class_stats: dict[str, list[dict[str, Any]]] = {}

    for idx in selected_idx:
        cf = int(unk_closest[idx])
        mask, od, pd_val, n_imp = explain_drift_instance_pytorch(
            x_target=x_unknown[idx],
            closest_sample=closest_samples[cf],
            centroid=centroids[cf],
            distance_lowerbound=float(distance_lowerbounds[cf]),
            encoder=cae.encoder,
            device=device,
            rng=rng,
        )
        ok = bool(pd_val <= float(distance_lowerbounds[cf]))
        masks.append(mask)
        orig_dists.append(od)
        pert_dists.append(pd_val)
        imp_lens.append(n_imp)
        success_flags.append(ok)
        cname = str(unk_names[idx])
        per_class_stats.setdefault(cname, []).append({
            "orig_dist": od,
            "pert_dist": pd_val,
            "n_important_features": n_imp,
            "crossed_to_in_dist": ok,
        })

    np.savez_compressed(output_dir / "mask_distance_mm1_0.001.npz", masks=np.asarray(masks, dtype=np.float32), sample_indices=np.asarray(selected_idx, dtype=np.int64))
    summary = {
        "method": "distance_mm1",
        "n_explained": int(len(selected_idx)),
        "original_distance_mean": float(np.mean(orig_dists)),
        "original_distance_std": float(np.std(orig_dists)),
        "perturbed_distance_mean": float(np.mean(pert_dists)),
        "perturbed_distance_std": float(np.std(pert_dists)),
        "important_features_mean": float(np.mean(imp_lens)),
        "important_features_std": float(np.std(imp_lens)),
        "crossing_success_count": int(sum(success_flags)),
        "crossing_success_ratio": float(np.mean(success_flags)) if success_flags else 0.0,
        "per_unknown_class": {
            c: {
                "n": len(rows),
                "orig_dist_mean": float(np.mean([r["orig_dist"] for r in rows])),
                "pert_dist_mean": float(np.mean([r["pert_dist"] for r in rows])),
                "important_features_mean": float(np.mean([r["n_important_features"] for r in rows])),
                "crossing_success_ratio": float(np.mean([r["crossed_to_in_dist"] for r in rows])),
            }
            for c, rows in per_class_stats.items()
        },
    }
    write_json(output_dir / "explanation_evaluation.json", summary)
    print(
        f"Explanation done on n={len(selected_idx)}: orig_dist={summary['original_distance_mean']:.3f} -> "
        f"pert_dist={summary['perturbed_distance_mean']:.3f}, imp_feas={summary['important_features_mean']:.2f}, "
        f"success_ratio={summary['crossing_success_ratio']*100:.2f}%",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lw4-code", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/code"))
    p.add_argument("--bundle", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"))
    p.add_argument("--cache", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/ablations/shared_known_seed42_loss_20261107"))
    p.add_argument("--data-dir", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/data/raw"))
    p.add_argument("--split-identity", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/baselines/seed_42/split_identity.json"))
    p.add_argument("--test-audit", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/rejection_calibration/seed_42_audit/metrics.json"))
    p.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/PGE-ProtoNet/LW4/sota/CADE_20261120/seed_42_cae250"))
    p.add_argument("--mlp-epochs", type=int, default=30)
    p.add_argument("--cae-epochs", type=int, default=250)
    p.add_argument("--mad-threshold", type=float, default=3.5)
    args = p.parse_args()

    sys.path.insert(0, str(args.lw4_code))
    from group_splice_data import StrictTimeDataModule

    set_all_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for strict LW4 CADE run")

    reference = torch.load(args.bundle, map_location="cpu", weights_only=True)
    test_audit = json.loads(args.test_audit.read_text(encoding="utf-8"))
    expected_test = test_audit["test_row_ids_sha256"]
    config = make_lw4_config(reference, args.data_dir, args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    arrays, manifest, expected_known = open_and_verify_known_cache(args.cache, args.bundle, args.split_identity, reference)

    write_json(args.output_dir / "known_split_verification.json", {
        "matched": True,
        "preprocessor_matches": True,
        **expected_known,
    })
    write_json(args.output_dir / "protocol_frozen.json", {
        "dataset": "CICIDS2018",
        "protocol": "A",
        "method": "CADE",
        "training_revision": TRAINING_REVISION,
        "seed": SEED,
        "reference_bundle_sha256": sha_file(args.bundle),
        "feature_hash": reference["feature_hash"],
        "known_classes": reference["known_classes"],
        "unknown_classes": reference["unknown_classes"],
        "strict_split": reference["strict_split"],
        "expected_known_split_identity": expected_known,
        "expected_test_row_ids_sha256": expected_test,
        "mlp_config": {"hidden": "30", "dropout": 0.2, "lr": 1e-3, "batch_size": 256, "epochs": args.mlp_epochs},
        "cae_config": {"hidden": "64-32-16-8", "lr": 1e-4, "batch_size": 512, "epochs": args.cae_epochs, "similar_ratio": 0.25, "margin": 10.0, "lambda_1": 0.1},
        "detect_config": {"mad_constant": 1.4826, "native_mad_threshold": args.mad_threshold, "lw4_primary_threshold": "known-val P95 inverted_cdf"},
        "explain_config": {"method": "distance_mm1", "lr": 1e-2, "epochs": 250, "lambda_1": 1e-3, "temp": 0.1, "num_sync": 50},
        "unknown_features_used_before_freeze": False,
        "test_features_used_before_freeze": False,
    })

    num_classes = len(reference["known_classes"])
    print(f"Loading LW4 verified cache to GPU: train={arrays['X_train'].shape}, val={arrays['X_val'].shape}", flush=True)
    x_tr_gpu = torch.as_tensor(np.array(arrays["X_train"], copy=True), dtype=torch.float32, device=device)
    y_tr_gpu = torch.as_tensor(np.array(arrays["y_train"], copy=True), dtype=torch.long, device=device)
    x_va_gpu = torch.as_tensor(np.array(arrays["X_val"], copy=True), dtype=torch.float32, device=device)
    y_tr_np = np.array(arrays["y_train"], copy=True)
    y_va_np = np.array(arrays["y_val"], copy=True)

    # Module 1: MLPClassifier
    mlp, mlp_meta = train_module1_mlp(x_tr_gpu, y_tr_gpu, x_va_gpu, y_va_np, num_classes, args.output_dir, device, epochs=args.mlp_epochs)

    # Module 2: Contrastive Autoencoder
    cae, cae_meta = train_module2_cae(x_tr_gpu, y_tr_gpu, num_classes, args.output_dir, device, epochs=args.cae_epochs)

    # Module 3: Centroids, Medians, MADs on known train + Threshold freeze on known val
    print("\n=== Module 3: Fitting CADE Centroids / MAD & Freezing P95 Threshold ===", flush=True)
    z_train = encode_chunks(cae, x_tr_gpu, device)
    centroids = np.empty((num_classes, 8), dtype=np.float64)
    dis_medians = np.empty(num_classes, dtype=np.float64)
    mad_family = np.empty(num_classes, dtype=np.float64)
    distance_lowerbounds = np.empty(num_classes, dtype=np.float64)
    closest_samples = np.empty((num_classes, 71), dtype=np.float32)

    for c in range(num_classes):
        idx_c = np.flatnonzero(y_tr_np == c)
        z_c = z_train[idx_c].astype(np.float64)
        mu = z_c.mean(axis=0)
        dists = np.linalg.norm(z_c - mu[None, :], axis=1)
        med = float(np.median(dists))
        mad = max(float(1.4826 * np.median(np.abs(dists - med))), 1e-12)
        closest_local = int(np.argmin(dists))
        centroids[c] = mu
        dis_medians[c] = med
        mad_family[c] = mad
        distance_lowerbounds[c] = args.mad_threshold * mad + med
        closest_samples[c] = np.asarray(arrays["X_train"][idx_c[closest_local]], dtype=np.float32)
        print(f"  class {c} ({reference['known_classes'][c]:22s}): n={len(idx_c):7d} | med={med:.4f} | mad={mad:.4f} | lb={distance_lowerbounds[c]:.4f}", flush=True)

    z_val = encode_chunks(cae, x_va_gpu, device)
    val_cf, val_min_dis, val_scores, _ = score_cade_detector(z_val, centroids, dis_medians, mad_family)
    threshold_p95 = float(np.quantile(val_scores, 0.95, method="inverted_cdf"))
    val_rej_p95 = float((val_scores > threshold_p95).mean())
    val_rej_mad = float((val_scores > args.mad_threshold).mean())
    print(f"Frozen thresholds: LW4 P95={threshold_p95:.6f} (val_rej={val_rej_p95:.6f}), native MAD={args.mad_threshold} (val_rej={val_rej_mad:.6f})", flush=True)

    frozen = {
        "model_name": "CADE",
        "training_revision": TRAINING_REVISION,
        "seed": SEED,
        "mlp_state_dict": {k: v.detach().cpu() for k, v in mlp.state_dict().items()},
        "cae_state_dict": {k: v.detach().cpu() for k, v in cae.state_dict().items()},
        "mlp_meta": mlp_meta,
        "cae_meta": cae_meta,
        "cae_dims": [71, 64, 32, 16, 8],
        "mlp_dims": [71, 30, num_classes],
        "centroids": centroids,
        "dis_medians": dis_medians,
        "mad_family": mad_family,
        "distance_lowerbounds": distance_lowerbounds,
        "closest_to_centroid_samples": closest_samples,
        "threshold": threshold_p95,
        "mad_threshold": float(args.mad_threshold),
        "known_classes": reference["known_classes"],
        "unknown_classes": reference["unknown_classes"],
        "feature_hash": reference["feature_hash"],
        "strict_split": reference["strict_split"],
        "preprocessor": reference["preprocessor"],
        "test_materialized_at_freeze": False,
    }
    write_torch(args.output_dir / "freeze_bundle.pt", frozen)

    # Free training & validation arrays before loading test split
    del x_tr_gpu, y_tr_gpu, x_va_gpu, y_tr_np, y_va_np, z_train, z_val, arrays
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Materializing Held-Out Test Splits After Freeze ===", flush=True)
    test_data = StrictTimeDataModule(config).prepare_test_from_frozen(reference)
    identity = {k: row_hash(test_data.split_row_ids[k]) for k in ("test", "unknown_test")}
    if identity != expected_test:
        raise ValueError(f"Held-out test row hashes differ from LW4: {identity} != {expected_test}")
    write_json(args.output_dir / "test_split_verification.json", {"matched": True, "test_row_ids_sha256": identity})

    xk = np.ascontiguousarray(test_data.X_known_test, dtype=np.float32)
    yk = np.asarray(test_data.y_known_test, dtype=np.int64)
    xu = np.ascontiguousarray(test_data.X_unknown_test, dtype=np.float32)
    unk_names = np.asarray(test_data.y_unknown_names).astype(str)

    mlp_pred_k, _ = predict_mlp_chunks(mlp, xk, device)
    z_kt = encode_chunks(cae, xk, device)
    z_ut = encode_chunks(cae, xu, device)
    kt_cf, kt_min_dis, known_scores, _ = score_cade_detector(z_kt, centroids, dis_medians, mad_family)
    ut_cf, ut_min_dis, unknown_scores, _ = score_cade_detector(z_ut, centroids, dis_medians, mad_family)

    labels_arr = np.arange(num_classes)
    rejected_p95 = np.where(known_scores > threshold_p95, -1, mlp_pred_k)
    rejected_mad = np.where(known_scores > args.mad_threshold, -1, mlp_pred_k)

    per_unknown_p95 = {
        name: binary_metrics(known_scores, unknown_scores[unk_names == name], threshold_p95)
        for name in reference["unknown_classes"]
    }
    per_unknown_mad = {
        name: binary_metrics(known_scores, unknown_scores[unk_names == name], args.mad_threshold)
        for name in reference["unknown_classes"]
    }
    per_known = {
        name: {
            "n": int((yk == idx).sum()),
            "rejection_rate_p95": float((known_scores[yk == idx] > threshold_p95).mean()),
            "rejection_rate_mad35": float((known_scores[yk == idx] > args.mad_threshold).mean()),
        }
        for idx, name in enumerate(reference["known_classes"])
    }

    pr_curve = compute_cade_inspection_pr_curve(kt_min_dis, known_scores, ut_min_dis, unknown_scores, args.mad_threshold)
    expl_summary = run_module4_explanation(
        cae=cae,
        x_unknown=xu,
        unk_names=unk_names,
        unk_closest=ut_cf,
        unk_scores=unknown_scores,
        centroids=centroids,
        closest_samples=closest_samples,
        distance_lowerbounds=distance_lowerbounds,
        mad_threshold=args.mad_threshold,
        output_dir=args.output_dir,
        device=device,
        max_per_class=50,
    )

    np.savez_compressed(
        args.output_dir / "test_scores.npz",
        known_scores=known_scores,
        known_labels=yk,
        known_predictions_mlp=mlp_pred_k,
        known_predictions_closest=kt_cf,
        unknown_scores=unknown_scores,
        unknown_names=unk_names,
        unknown_closest=ut_cf,
    )

    report = {
        "method": "CADE",
        "training_revision": TRAINING_REVISION,
        "split_version": reference["strict_split"]["version"],
        "mlp_meta": mlp_meta,
        "cae_meta": cae_meta,
        "known_acc_mlp_pre_rejection": float(accuracy_score(yk, mlp_pred_k)),
        "known_acc_closest_centroid": float(accuracy_score(yk, kt_cf)),
        "known_macro_f1_pre_rejection": float(f1_score(yk, mlp_pred_k, labels=labels_arr, average="macro", zero_division=0)),
        "known_macro_f1_post_rejection": float(f1_score(yk, rejected_p95, labels=labels_arr, average="macro", zero_division=0)),
        "known_macro_f1_post_rejection_mad35": float(f1_score(yk, rejected_mad, labels=labels_arr, average="macro", zero_division=0)),
        "overall": binary_metrics(known_scores, unknown_scores, threshold_p95),
        "overall_native_mad35": binary_metrics(known_scores, unknown_scores, args.mad_threshold),
        "macro_auroc_four_unknown": float(np.mean([v["auroc"] for v in per_unknown_p95.values() if v["available"]])),
        "per_unknown_class": per_unknown_p95,
        "per_unknown_class_native_mad35": per_unknown_mad,
        "per_known_class": per_known,
        "cade_inspection_effort_pr_mad35": pr_curve,
        "explanation_distance_mm1": expl_summary,
        "test_row_ids_sha256": identity,
        "checkpoint_and_threshold_frozen_before_test_read": True,
    }
    write_json(args.output_dir / "metrics.json", report)
    print("\n=== CADE LW4 Final Summary ===", flush=True)
    print(json.dumps({
        "known_acc_mlp": report["known_acc_mlp_pre_rejection"],
        "known_acc_closest": report["known_acc_closest_centroid"],
        "f1_pre": report["known_macro_f1_pre_rejection"],
        "f1_post_p95": report["known_macro_f1_post_rejection"],
        "auroc": report["overall"]["auroc"],
        "macro_auroc": report["macro_auroc_four_unknown"],
        "aupr": report["overall"]["aupr_unknown"],
        "det_p95": report["overall"]["unknown_detection_rate"],
        "frr_p95": report["overall"]["known_rejection_rate"],
        "det_mad35": report["overall_native_mad35"]["unknown_detection_rate"],
        "frr_mad35": report["overall_native_mad35"]["known_rejection_rate"],
        "expl_success": expl_summary["crossing_success_ratio"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
