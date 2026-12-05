"""Regression tests for GroupSpliceNet geometry and strict data isolation."""

from __future__ import annotations

import copy
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score

from config import GROUP_FEATURES, GROUP_ORDER, ExperimentConfig
from dataset import DataLeakageError, FeaturePreprocessor
from group_splice import GroupSpliceLoss, GroupSpliceNet
from group_splice_data import StrictTimeDataModule
import train_group_splice as training


def _splice_loss(model: GroupSpliceNet, margin: float, features: torch.Tensor, labels: torch.Tensor):
    criterion = GroupSpliceLoss(lambda_cls=0, lambda_compact=0, lambda_sep=0,
                               lambda_surprise=1, splice_rate=1.0, residual_margin=margin)
    torch.manual_seed(192)
    return criterion(model, features, labels, mode="swap")["loss"]


def test_splice_uses_same_normalized_prototypes_as_classification() -> None:
    torch.manual_seed(4)
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0)
    scaled = copy.deepcopy(model)
    with torch.no_grad():
        scaled.prototypes.mul_(11.0)
    features = torch.randn(12, 4)
    labels = torch.tensor([0, 1] * 6)
    original_loss = _splice_loss(model, 0.5, features, labels)
    scaled_loss = _splice_loss(scaled, 0.5, features, labels)
    assert torch.allclose(original_loss, scaled_loss, atol=1e-6)
    scaled_loss.backward()
    assert scaled.prototypes.grad is None
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in scaled.encoder.parameters())


def test_splice_margin_argument_changes_loss() -> None:
    torch.manual_seed(9)
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0)
    features = torch.randn(16, 4)
    labels = torch.tensor([0, 1] * 8)
    assert _splice_loss(model, 1.0, features, labels) > _splice_loss(model, 0.0, features, labels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_splice_gradients_and_prototype_scale_invariance() -> None:
    torch.manual_seed(23)
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0).cuda()
    scaled = copy.deepcopy(model)
    with torch.no_grad():
        scaled.prototypes.mul_(11.0)
    features = torch.randn(12, 4, device="cuda")
    labels = torch.tensor([0, 1] * 6, device="cuda")
    first = _splice_loss(model, 0.5, features, labels)
    second = _splice_loss(scaled, 0.5, features, labels)
    assert torch.allclose(first, second, atol=1e-6)
    second.backward()
    assert scaled.prototypes.grad is None
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in scaled.encoder.parameters())


def test_single_class_swap_only_loss_has_safe_zero_gradient() -> None:
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0)
    loss = _splice_loss(model, 0.5, torch.randn(6, 4), torch.zeros(6, dtype=torch.long))
    loss.backward()
    assert float(loss) == 0.0
    assert model.prototypes.grad is None


def test_rejection_is_strictly_above_frozen_threshold() -> None:
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0)
    model.unknown_threshold.fill_(0.5)
    predicted = torch.tensor([0, 1, 1])
    assert torch.equal(model.reject(predicted, torch.tensor([0.49, 0.5, 0.51])),
                       torch.tensor([0, 1, -1]))


def test_conditional_probe_is_not_trained_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    def unexpected_probe(*args, **kwargs):
        raise AssertionError("the default path must not train the conditional predictor")
    monkeypatch.setattr(training, "fit_conditional_probe", unexpected_probe)
    rng = np.random.default_rng(5)
    train = rng.normal(size=(64, 4)).astype(np.float32)
    val = rng.normal(size=(32, 4)).astype(np.float32)
    result = training.fit_arrays(train, np.arange(64) % 2, val, np.arange(32) % 2, (2, 2),
                                 epochs=1, batch_size=16, embed_dim=8, device=torch.device("cpu"))
    assert result["conditional_probe_trained"] is False
    assert float(result["model"].context_weight_rms()) == 0.0


def test_post_rejection_f1_includes_all_known_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=8, dropout=0.0)
    for _, _, attr in training._SCORE_SPECS:
        getattr(model, attr).fill_(0.5)
    known_labels = np.array([0, 0, 1, 1])
    known = {"predictions": known_labels.copy(), "unknown_score": np.array([0.6, 0.1, 0.2, 0.3])}
    unknown = {"predictions": np.array([0, 1]), "unknown_score": np.array([0.7, 0.8])}
    for _, name, _ in training._SCORE_SPECS:
        known.setdefault(name, known["unknown_score"].copy())
        unknown.setdefault(name, unknown["unknown_score"].copy())
    outputs = iter((known, unknown))
    monkeypatch.setattr(training, "score_numpy", lambda *args, **kwargs: next(outputs))
    report = training.evaluate_open_set(model, np.zeros((4, 4)), known_labels, np.zeros((2, 4)),
                                        np.array(["Bot", "Bot"]), torch.device("cpu"), 16)
    expected = f1_score(known_labels, np.array([-1, 0, 1, 1]), labels=[0, 1],
                        average="macro", zero_division=0)
    assert report["known_macro_f1_post_rejection"] == pytest.approx(expected)
    assert expected < 1.0


def _write_protocol_fixture(root: Path) -> ExperimentConfig:
    root.mkdir(parents=True)
    config = ExperimentConfig(dataset="CICIDS2018", protocol="A", data_dir=root, output_dir=root.parent / "run",
                              split_strategy="group", group_key="time", group_time_bin_seconds=30)
    features = [name for group in GROUP_ORDER for name in GROUP_FEATURES[group]]
    rows = []
    start = pd.Timestamp("2018-02-14 08:00:00")
    for index in range(160):
        stamp = start + pd.Timedelta(seconds=30 * index)
        for label_index, label in enumerate((*config.known_classes, *config.unknown_classes)):
            row = {name: float(1 + index * 0.01 + label_index + column * 0.001)
                   for column, name in enumerate(features)}
            row["Timestamp"] = stamp.strftime("%d/%m/%Y %H:%M:%S")
            row["Label"] = label
            rows.append(row)
    pd.DataFrame(rows).to_csv(root / "fixture.csv", index=False)
    return config


def test_strict_split_filters_test_features_before_preprocessing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _write_protocol_fixture(tmp_path / "data")
    path = config.data_dir / "fixture.csv"
    frame = pd.read_csv(path)
    first_feature = GROUP_FEATURES[GROUP_ORDER[0]][0]
    timestamps = pd.to_datetime(frame["Timestamp"], format="%d/%m/%Y %H:%M:%S")
    bins = (timestamps.astype("datetime64[ns]").astype("int64").to_numpy() // 1_000_000_000) // 30
    planner = StrictTimeDataModule(config)
    planner.plan_known_groups()
    split = planner._split(path.name, bins)
    # Invalid values in every held-out row and every unknown row must not be
    # sent through numeric preprocessing during the first phase.
    forbidden = (split == 2) | frame["Label"].isin(config.unknown_classes).to_numpy()
    frame[first_feature] = frame[first_feature].astype(object)
    frame.loc[forbidden, first_feature] = "FORBIDDEN_TEST_VALUE"
    frame.to_csv(path, index=False)
    config = replace(config, output_dir=tmp_path / "run_after_feature_change")
    original = pd.to_numeric
    def guarded_numeric(values, *args, **kwargs):
        if isinstance(values, pd.Series) and (values.astype(str) == "FORBIDDEN_TEST_VALUE").any():
            raise AssertionError("held-out feature reached training preprocessing")
        return original(values, *args, **kwargs)
    monkeypatch.setattr(pd, "to_numeric", guarded_numeric)
    prepared = StrictTimeDataModule(config).prepare()
    assert prepared.X_known_test.shape[0] == prepared.X_unknown_test.shape[0] == 0
    assert prepared.audit["unknown_features_used_before_freeze"] is False
    assert set(prepared.manifest["split"]) == {"train", "val"}


def test_strict_test_time_bins_and_frozen_preprocessor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _write_protocol_fixture(tmp_path / "data")
    module = StrictTimeDataModule(config)
    prepared = module.prepare()
    train_groups = set(prepared.manifest.loc[prepared.manifest["split"] == "train", "group_id_code"])
    val_groups = set(prepared.manifest.loc[prepared.manifest["split"] == "val", "group_id_code"])
    bundle = {"strict_split": prepared.audit["strict_split"], "preprocessor": prepared.preprocessor.to_dict()}
    monkeypatch.setattr(FeaturePreprocessor, "fit", lambda *args, **kwargs: pytest.fail("evaluation refit preprocessing"))
    materialized = module.materialize_test_splits(prepared)
    test_groups = set(materialized.manifest.loc[materialized.manifest["split"].isin(["test", "unknown_test"]), "group_id_code"])
    assert not train_groups & val_groups
    assert not (train_groups | val_groups) & test_groups
    assert set(materialized.y_unknown_names) == set(config.unknown_classes)
    resumed = StrictTimeDataModule(config).prepare_test_from_frozen(bundle)
    assert np.array_equal(materialized.X_known_test, resumed.X_known_test)
    assert np.array_equal(materialized.X_unknown_test, resumed.X_unknown_test)
    altered = copy.deepcopy(bundle)
    altered["strict_split"]["seed"] += 1
    with pytest.raises(DataLeakageError, match="不一致"):
        StrictTimeDataModule(config).prepare_test_from_frozen(altered)


def test_known_group_plan_covers_rare_class_without_unknown_metadata(tmp_path: Path) -> None:
    config = _write_protocol_fixture(tmp_path / "data")
    path = config.data_dir / "fixture.csv"
    frame = pd.read_csv(path)
    rare = "DoS attacks-Hulk"
    rare_rows = frame[frame["Label"] == rare].iloc[:3].copy()
    frame = frame[frame["Label"] != rare].copy()
    extra = []
    feature = GROUP_FEATURES[GROUP_ORDER[0]][0]
    for _, row in rare_rows.iterrows():
        for index in range(10):
            sample = row.copy()
            sample[feature] = float(sample[feature]) + index * 0.0001
            extra.append(sample)
    frame = pd.concat([frame, pd.DataFrame(extra)], ignore_index=True)
    # Unknown timestamps are invalid on purpose: the training split planner
    # must not use unknown-class metadata when allocating known time bins.
    frame.loc[frame["Label"].isin(config.unknown_classes), "Timestamp"] = "UNKNOWN_TIMESTAMP"
    frame.to_csv(path, index=False)
    module = StrictTimeDataModule(config)
    summary = module.plan_known_groups()
    rare_index = list(config.known_classes).index(rare)
    assert summary["group_counts_per_class"]["train"][rare_index] >= 2
    assert summary["group_counts_per_class"]["val"][rare_index] >= 8
    assert summary["group_counts_per_class"]["test"][rare_index] >= 1
    prepared = module.prepare()
    assert int((prepared.y_val == rare_index).sum()) >= 8
    assert not set(prepared.manifest.loc[prepared.manifest["split"] == "train", "group_id_code"]) & set(
        prepared.manifest.loc[prepared.manifest["split"] == "val", "group_id_code"]
    )


def test_synthetic_training_freezes_before_test_and_reloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    config = _write_protocol_fixture(tmp_path / "data")
    output = tmp_path / "run"
    args = argparse.Namespace(
        device="cpu", epochs=1, batch_size=256, embed_dim=8, learning_rate=1e-3, patience=2,
        splice_mode="swap", lambda_splice=0.1, splice_margin=0.5, train_conditional_probe=False,
        threshold_quantile=0.95, data_dir=config.data_dir, output_dir=output, dataset="CICIDS2018",
        protocol="A", rotation=0, split_strategy="group", group_key="time", group_time_bin_seconds=30,
        include_destination_port=False, allow_missing_groups=False, no_log1p=False,
        eval_known_cap=0, eval_unknown_cap=0, resume=False, eval_freeze_bundle=None,
    )
    original_materialize = StrictTimeDataModule.materialize_test_splits
    calls = []
    def after_freeze(self, prepared):
        bundle_path = output / "freeze_bundle.pt"
        assert bundle_path.is_file(), "test features were requested before the freeze bundle existed"
        saved = torch.load(bundle_path, map_location="cpu", weights_only=True)
        assert np.isfinite(saved["thresholds"]["unknown_threshold"])
        assert saved["test_materialized"] is False
        calls.append(True)
        return original_materialize(self, prepared)
    monkeypatch.setattr(StrictTimeDataModule, "materialize_test_splits", after_freeze)
    # The group bootstrap is independent of the freeze/reload behavior tested here.
    monkeypatch.setattr(training, "_infiltration_bin_bootstrap", lambda *args, **kwargs: {})
    first = training.train_prepared(config, output, args)
    reloaded = training.evaluate_from_freeze_bundle(output / "freeze_bundle.pt", tmp_path / "eval", args, config.seed)
    assert len(calls) == 2
    assert first["conditional_probe_trained"] is False
    assert set(first["scores"]["standardized_prototype_distance"]["per_unknown_class"]) == set(config.unknown_classes)
    assert reloaded["known_macro_f1_pre_rejection"] == first["known_macro_f1_pre_rejection"]
    assert reloaded["scores"]["standardized_prototype_distance"]["overall"]["auroc"] == pytest.approx(
        first["scores"]["standardized_prototype_distance"]["overall"]["auroc"]
    )
    with pytest.raises(FileExistsError, match="禁止覆盖"):
        training.train_prepared(config, output, args)
