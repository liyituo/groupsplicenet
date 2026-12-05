"""GroupSpliceNet：组独立、单组替换、残差分数和损失梯度。"""

from __future__ import annotations

import torch

from group_splice import (
    GroupSpliceLoss,
    GroupSpliceNet,
    assign_and_score,
    splice_batch,
    standardized_residual_sum,
)
from train_group_splice import p95_threshold_numpy, run_smoke

GROUP_DIMS = (3, 4, 2, 2, 3, 2)


def test_changing_one_group_does_not_affect_other_tokens() -> None:
    encoder = GroupSpliceNet(GROUP_DIMS, num_classes=3, embed_dim=16, dropout=0.1).encoder
    features = torch.randn(4, sum(GROUP_DIMS), requires_grad=True)
    tokens = encoder(features)
    tokens[:, 1].sum().backward()
    assert torch.count_nonzero(features.grad[:, :3]) == 0
    assert torch.count_nonzero(features.grad[:, 7:]) == 0
    assert torch.count_nonzero(features.grad[:, 3:7]) > 0


def test_swap_replaces_exactly_one_group_from_another_class() -> None:
    features = torch.arange(24, dtype=torch.float32).view(4, 6)
    labels = torch.tensor([0, 0, 1, 1])
    generator = torch.Generator().manual_seed(7)
    spliced = splice_batch(features, labels, (2, 2, 2), mode="swap", generator=generator)
    assert bool(spliced["open_mask"].all())
    slices = (slice(0, 2), slice(2, 4), slice(4, 6))
    changed = 0
    for index in range(4):
        group = int(spliced["swapped_group"][index])
        partner = int(spliced["partner_index"][index])
        assert int(labels[partner]) != int(labels[index])
        assert torch.equal(spliced["features"][index, slices[group]], features[partner, slices[group]])
        for other, region in enumerate(slices):
            if other == group:
                continue
            assert torch.equal(spliced["features"][index, region], features[index, region])
        changed += int(not torch.equal(spliced["features"][index], features[index]))
    assert changed > 0


def test_mixup_has_no_swapped_group_and_none_is_identity() -> None:
    features = torch.randn(6, 6)
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    mixed = splice_batch(features, labels, (2, 2, 2), mode="mixup", generator=torch.Generator().manual_seed(1))
    assert bool((mixed["swapped_group"] == -1).all())
    assert bool(mixed["open_mask"].all())
    for index in range(6):
        partner = int(mixed["partner_index"][index])
        expected = 0.5 * features[index] + 0.5 * features[partner]
        assert torch.allclose(mixed["features"][index], expected)
    untouched = splice_batch(features, labels, (2, 2, 2), mode="none")
    assert torch.equal(untouched["features"], features)
    assert not bool(untouched["open_mask"].any())


def test_single_class_batch_has_no_open_samples() -> None:
    features = torch.randn(5, 6)
    labels = torch.zeros(5, dtype=torch.long)
    spliced = splice_batch(features, labels, (3, 3), mode="swap")
    assert not bool(spliced["open_mask"].any())
    assert torch.equal(spliced["features"], features)


def test_residual_can_fire_when_prototype_distance_is_zero() -> None:
    tokens = torch.tensor([1.0, 0.0]).view(1, 1, 2).expand(1, 4, 2).contiguous()
    prototypes = torch.stack(
        [
            torch.tensor([1.0, 0.0]).expand(4, 2).clone(),
            torch.tensor([0.0, 1.0]).expand(4, 2).clone(),
        ]
    )
    prediction = tokens.clone()
    prediction[0, 0] = torch.tensor([0.0, 1.0])
    valid = torch.ones(4, dtype=torch.bool)
    scored = assign_and_score(tokens, prototypes, prediction, valid)
    assert int(scored["predictions"][0]) == 0
    assert torch.allclose(scored["max_prototype_distance"], torch.zeros(1), atol=1e-5)
    assert torch.allclose(scored["unknown_score"], torch.tensor([2.0]), atol=1e-5)
    assert int(scored["surprising_group"][0]) == 0


def test_invalid_group_is_excluded_from_score_and_assignment() -> None:
    tokens = torch.tensor([1.0, 0.0]).view(1, 1, 2).expand(1, 4, 2).contiguous().clone()
    tokens[0, 3] = torch.tensor([0.0, 1.0])
    prototypes = torch.stack(
        [
            torch.tensor([1.0, 0.0]).expand(4, 2).clone(),
            torch.tensor([0.0, 1.0]).expand(4, 2).clone(),
        ]
    )
    prediction = tokens.clone()
    prediction[0, 3] = torch.tensor([1.0, 0.0])
    valid = torch.tensor([True, True, True, False])
    scored = assign_and_score(tokens, prototypes, prediction, valid)
    assert torch.allclose(scored["sum_prototype_distance"], torch.zeros(1), atol=1e-5)
    assert torch.allclose(scored["unknown_score"], torch.zeros(1), atol=1e-5)
    assert int(scored["surprising_group"][0]) != 3


def _grad_sum(module: torch.nn.Module) -> float:
    total = 0.0
    for parameter in module.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.abs().sum())
    return total


def test_surprise_updates_encoder_not_predictor() -> None:
    torch.manual_seed(0)
    model = GroupSpliceNet(GROUP_DIMS, num_classes=4, embed_dim=8, dropout=0.0)
    loss = GroupSpliceLoss(
        lambda_cls=0, lambda_compact=0, lambda_sep=0, lambda_fit=0, lambda_surprise=1, splice_rate=1.0
    )
    features = torch.randn(8, sum(GROUP_DIMS))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    loss(model, features, labels, mode="swap").get("loss").backward()
    assert _grad_sum(model.encoder) > 0
    assert _grad_sum(model.predictor) == 0
    assert model.prototypes.grad is None


def test_fit_updates_predictor_not_encoder() -> None:
    torch.manual_seed(0)
    model = GroupSpliceNet(GROUP_DIMS, num_classes=4, embed_dim=8, dropout=0.0)
    loss = GroupSpliceLoss(lambda_cls=0, lambda_compact=0, lambda_sep=0, lambda_fit=1, lambda_surprise=0)
    features = torch.randn(8, sum(GROUP_DIMS))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    loss(model, features, labels, mode="none")["loss"].backward()
    assert _grad_sum(model.predictor) > 0
    assert _grad_sum(model.encoder) == 0
    assert model.prototypes.grad is None


def test_splice_rate_keeps_a_fraction_of_cross_class_pairs() -> None:
    torch.manual_seed(0)
    features = torch.randn(400, 6)
    labels = torch.tensor([0, 1] * 200)
    spliced = splice_batch(features, labels, (2, 2, 2), mode="swap", splice_rate=0.25)
    fraction = float(spliced["open_mask"].float().mean())
    assert 0.15 < fraction < 0.35
    closed = ~spliced["open_mask"]
    assert torch.equal(spliced["features"][closed], features[closed])


def test_standardized_sum_scales_each_group_by_its_class() -> None:
    residuals = torch.tensor([[0.0, 0.0, 4.0]])
    median = torch.zeros(2, 3)
    scale = torch.ones(2, 3)
    scale[0, 2] = 2.0
    score = standardized_residual_sum(
        residuals, torch.tensor([0]), median, scale, torch.ones(3, dtype=torch.bool)
    )
    assert torch.allclose(score, torch.tensor([2.0]))


def test_p95_threshold_uses_ceil_index() -> None:
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=4, dropout=0.0)
    scores = torch.arange(1, 101, dtype=torch.float32)
    value = model.set_threshold(scores, 0.95)
    assert value == float(p95_threshold_numpy(scores.numpy(), 0.95))


def test_equal_threshold_preserves_known_predictions() -> None:
    model = GroupSpliceNet((2, 2), num_classes=2, embed_dim=4, dropout=0.0)
    predictions = torch.tensor([0, 1, 0])
    scores = torch.tensor([0.5, 0.5, 0.9])
    model.unknown_threshold.fill_(1.0)
    kept = model.reject(predictions, scores)
    assert torch.equal(kept, predictions)


def test_smoke_ranks_a_planted_group_splice() -> None:
    outcome = run_smoke(epochs=8, n_per_class=240, seed=0)
    assert outcome["val_macro_f1"] > 0.9
    assert outcome["auroc_residual"] > 0.85
