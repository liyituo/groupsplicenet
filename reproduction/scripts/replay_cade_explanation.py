"""Replay CADE Module-4 with the RELEASED perturbation masks.

The Gumbel-Concrete mask search draws torch.rand from the global torch RNG, whose
state in the original run had been advanced by 30 MLP + 250 CAE training epochs.
An eval-only run cannot recover that state, so this replays the released masks
through the identical downstream distance computation to verify every reported
explanation statistic.
"""
import json, os, sys
from pathlib import Path
import numpy as np, torch

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet")); FX1 = R.parent
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "experiments/sota/cade"))
import train_cade_lw4_strict as C
from group_splice_data import StrictTimeDataModule

out = FX1 / "repro_results/sota/cade_explanation_replay"; out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")
C.set_all_seeds(C.SEED)

reference = torch.load(R / "weights/groupsplicenet/seed_42/freeze_bundle.pt", map_location="cpu", weights_only=True)
frozen = torch.load(R / "weights/sota/cade_seed42_cae250/freeze_bundle.pt", map_location="cpu", weights_only=True)
released = np.load(R / "weights/sota/cade_seed42_cae250/mask_distance_mm1_0.001.npz")
masks = released["masks"]; selected_idx = released["sample_indices"]

cae = C.CADEContrastiveAE(tuple(int(v) for v in frozen["cae_dims"])).to(device)
cae.load_state_dict(frozen["cae_state_dict"]); cae.eval()
centroids = np.asarray(frozen["centroids"], dtype=np.float64)
dis_medians = np.asarray(frozen["dis_medians"], dtype=np.float64)
mad_family = np.asarray(frozen["mad_family"], dtype=np.float64)
lowerbounds = np.asarray(frozen["distance_lowerbounds"], dtype=np.float64)
closest_samples = np.asarray(frozen["closest_to_centroid_samples"], dtype=np.float32)
mad_threshold = float(frozen["mad_threshold"])

config = C.make_lw4_config(reference, R / "data/raw", out)
td = StrictTimeDataModule(config).prepare_test_from_frozen(reference)
xu = np.ascontiguousarray(td.X_unknown_test, dtype=np.float32)
unk_names = np.asarray(td.y_unknown_names).astype(str)
z_ut = C.encode_chunks(cae, xu, device)
ut_cf, ut_min_dis, unknown_scores, _ = C.score_cade_detector(z_ut, centroids, dis_medians, mad_family)
print(f"unknown_test={len(xu)} masks={len(masks)}", flush=True)

orig_dists, pert_dists, imp_lens, flags = [], [], [], []
per_class = {}
with torch.inference_mode():
    for i, idx in enumerate(selected_idx):
        idx = int(idx); cf = int(ut_cf[idx])
        mask = masks[i]
        imp = np.flatnonzero(mask >= 0.5)
        if len(imp) == 0 and np.any(mask > 0):
            order = np.argsort(-mask)
            imp = order[: max(1, min(10, int((mask > 0).sum())))]
        x_target = xu[idx]; closest = closest_samples[cf]; centroid = centroids[cf]
        x_pert = x_target.copy(); x_pert[imp] = closest[imp]
        oz = cae.encoder(torch.as_tensor(x_target[None, :], dtype=torch.float32, device=device)).cpu().numpy()[0]
        pz = cae.encoder(torch.as_tensor(x_pert[None, :], dtype=torch.float32, device=device)).cpu().numpy()[0]
        od = float(np.linalg.norm(oz - centroid)); pd = float(np.linalg.norm(pz - centroid))
        ok = bool(pd <= float(lowerbounds[cf]))
        orig_dists.append(od); pert_dists.append(pd); imp_lens.append(int(len(imp))); flags.append(ok)
        per_class.setdefault(str(unk_names[idx]), []).append(
            {"orig_dist": od, "pert_dist": pd, "n_important_features": int(len(imp)), "crossed_to_in_dist": ok})

summary = {
    "method": "distance_mm1", "n_explained": int(len(selected_idx)),
    "original_distance_mean": float(np.mean(orig_dists)), "original_distance_std": float(np.std(orig_dists)),
    "perturbed_distance_mean": float(np.mean(pert_dists)), "perturbed_distance_std": float(np.std(pert_dists)),
    "important_features_mean": float(np.mean(imp_lens)), "important_features_std": float(np.std(imp_lens)),
    "crossing_success_count": int(sum(flags)),
    "crossing_success_ratio": float(np.mean(flags)) if flags else 0.0,
    "per_unknown_class": {c: {"n": len(rows),
                              "orig_dist_mean": float(np.mean([r["orig_dist"] for r in rows])),
                              "pert_dist_mean": float(np.mean([r["pert_dist"] for r in rows])),
                              "important_features_mean": float(np.mean([r["n_important_features"] for r in rows])),
                              "crossing_success_ratio": float(np.mean([r["crossed_to_in_dist"] for r in rows]))}
                          for c, rows in per_class.items()},
}
C.write_json(out / "explanation_replay.json", summary)
ref = json.loads((R / "results/main_seed42/cade_explanation_evaluation.json").read_text())


def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield p, float(d)


a, b = dict(leaves(ref)), dict(leaves(summary))
common = sorted(set(a) & set(b))
diffs = [(k, a[k], b[k]) for k in common if abs(a[k] - b[k]) > 1e-9]
print(f"numeric leaves compared={len(common)} mismatches={len(diffs)}")
for k, x, y in diffs:
    print(f"  {k}: released={x} replay={y}")
print("REPLAY EXACT" if not diffs else "REPLAY DIFFERS")