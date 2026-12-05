"""Protocol and numerical checks for the independent LW4 baselines."""
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from baselines.detectors import DeepKNNScorer, RawMahalanobisDetector
from group_splice_data import StrictTimeDataModule
from run_lw4_baselines import METHODS, compute_metrics, evaluate, fit, gpu_knn, gpu_mahalanobis
from test_group_splice_protocol_a import _write_protocol_fixture


def test_baseline_freeze_then_evaluate_with_same_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.set_num_threads(1)
    config = _write_protocol_fixture(tmp_path / "data")
    prepared = StrictTimeDataModule(config).prepare()
    main_dir = config.output_dir / "CICIDS2018_A_group_swap" / "seed_42"
    main_dir.mkdir(parents=True)
    torch.save({"strict_split": prepared.audit["strict_split"],
                "preprocessor": prepared.preprocessor.to_dict(),
                "thresholds": {"unknown_threshold": 1.0}, "best_epoch": 1},
               main_dir / "freeze_bundle.pt")
    out = config.output_dir / "baselines" / "seed_42"
    original = StrictTimeDataModule.prepare_test_from_frozen
    def guarded_test(self, frozen):
        assert (out / "freeze_bundle.pt").exists()
        assert set(frozen["calibration"]) == set(METHODS)
        return original(self, frozen)
    monkeypatch.setattr(StrictTimeDataModule, "prepare_test_from_frozen", guarded_test)
    frozen = fit(config, out, device=torch.device("cpu"), epochs=1, batch_size=128,
                 patience=1, max_reference=10, k=2)
    bundle = torch.load(frozen, map_location="cpu", weights_only=True)
    assert bundle["test_materialized_at_freeze"] is False
    evaluate(config, out, frozen, device=torch.device("cpu"), batch_size=128)
    for file in ("calibration.json", "metrics.json", "baseline_summary.csv", "baseline_per_unknown.csv",
                 "baseline_per_known.csv", "known_scores.npz", "unknown_scores.npz"):
        assert (out / file).is_file()
    import json
    results = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(results["methods"]) == set(METHODS)
    assert all(len(entry["per_unknown_class"]) == 4 for entry in results["methods"].values())


def test_rejected_known_remain_in_macro_f1():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.6, 0.1, 0.2, 0.3])
    known = {name: scores for name in METHODS}
    known.update({"_raw_predictions": labels, "_mlp_predictions": labels})
    unknown = {name: np.array([0.7, 0.8, 0.9, 0.95]) for name in METHODS}
    frozen = {"known_classes": ["a", "b"], "unknown_classes": ["u1", "u2", "u3", "u4"],
              "calibration": {name: {"threshold": 0.5, "val_rejection_rate": 0.05} for name in METHODS}}
    summary, _, _, _ = compute_metrics(known, unknown, labels, np.array(["u1", "u2", "u3", "u4"]), frozen)
    expected = f1_score(labels, [-1, 0, 1, 1], labels=[0, 1], average="macro")
    assert all(row["known_macro_f1_post_rejection"] == pytest.approx(expected) for row in summary)
    assert expected < 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_gpu_scores_match_original_implementations():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 8))
    y = np.arange(120) % 3
    detector = RawMahalanobisDetector.fit(x, y)
    cpu, cpu_classes = detector.min_squared_mahalanobis(x[:16])
    gpu, gpu_classes = gpu_mahalanobis(detector, x[:16], torch.device("cuda"))
    assert np.allclose(cpu, gpu, atol=1e-6, rtol=1e-8)
    assert np.array_equal(cpu_classes, gpu_classes)
    scorer = DeepKNNScorer.from_bank({"features": x}, k=5)
    assert np.allclose(scorer.score(x[:16]), gpu_knn(scorer, x[:16], torch.device("cuda")), atol=1e-9, rtol=1e-9)
