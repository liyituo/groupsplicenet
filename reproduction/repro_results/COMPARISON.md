# FX1 reproduction vs released results

## 1. File-level coverage

| experiment | reproduced file | status |
|---|---|---|
| GroupSpliceNet seed42 | `main_seed42/CICIDS2018_A_group_swap/seed_42/metrics.json` | OK |
| GroupSpliceNet seed43 | `multiseed/CICIDS2018_A_group_swap/seed_43/metrics.json` | OK |
| GroupSpliceNet seed44 | `multiseed/CICIDS2018_A_group_swap/seed_44/metrics.json` | OK |
| General OOD baselines | `baselines/seed_42/metrics.json` | OK |
| Calibration A-D audit | `calibration/seed_42_audit_full/metrics.json` | OK |
| Ablation random_groups | `ablations/random_groups/seed_42/metrics.json` | OK |
| Ablation no_compact | `ablations/no_compact/seed_42/metrics.json` | OK |
| Ablation no_prototype_separation | `ablations/no_prototype_separation/seed_42/metrics.json` | OK |
| Ablation no_group_swap | `ablations/no_group_swap/seed_42/metrics.json` | OK |
| SOTA RPM-Net | `sota/rpmnet_seed42/metrics.json` | OK |
| SOTA CADE | `sota/cade_seed42_cae250/metrics.json` | OK |
| SOTA EFC | `sota/efc_seed42_frozen/metrics.json` | OK |
| Transfer BC8 (2017+InSDN) | `transfer/bc8_metrics.json` | OK |
| Transfer BC8 EFC | `transfer/bc8_efc_metrics.json` | OK |
| Calibration freeze A-D | `calibration/seed_42_audit_full/calibration.json` | OK |
| CICIDS2017 transfer eval | `transfer_2017/metrics.json` | OK |
| GS42 vs reeval reference | `main_seed42/CICIDS2018_A_group_swap/seed_42/metrics.json` | OK |
| CADE explanation eval | `sota/cade_seed42_cae250/metrics.json` → `explanation_distance_mm1` | OK |
| CADE explanation REPLAY | `sota/cade_explanation_replay/explanation_replay.json` | OK |

## 2. Paper-table assertions on REPRODUCED numbers

| metric | paper | reproduced | abs diff | verdict |
|---|---|---|---|---|
| GS42 pre-F1 | 0.8916 | 0.891614 | 1.44e-05 | PASS |
| GS42 post-F1 | 0.8543 | 0.854309 | 9.05e-06 | PASS |
| GS42 AUROC | 0.8617 | 0.861659 | 4.05e-05 | PASS |
| GS42 AUPR-OUT | 0.5738 | 0.573753 | 4.68e-05 | PASS |
| GS42 unk recall | 0.5808 | 0.580770 | 3.04e-05 | PASS |
| GS42 known FRR | 0.0534 | 0.053438 | 3.78e-05 | PASS |
| GS43 AUROC | 0.8831 | 0.883143 | 4.33e-05 | PASS |
| GS43 AUPR-OUT | 0.3931 | 0.393109 | 9.06e-06 | PASS |
| GS43 unk recall | 0.7470 | 0.746992 | 7.73e-06 | PASS |
| GS44 AUROC | 0.8576 | 0.857574 | 2.65e-05 | PASS |
| GS44 AUPR-OUT | 0.5292 | 0.529177 | 2.31e-05 | PASS |
| GS44 unk recall | 0.5442 | 0.544159 | 4.08e-05 | PASS |
| Deep kNN AUROC | 0.8609 | 0.860946 | 4.59e-05 | PASS |
| Deep kNN AUPR-OUT | 0.1166 | 0.116616 | 1.57e-05 | PASS |
| Deep kNN recall | 0.4151 | 0.415067 | 3.29e-05 | PASS |
| RPM-Net pre-F1 | 0.8887 | 0.888696 | 4.24e-06 | PASS |
| RPM-Net post-F1 | 0.8892 | 0.889207 | 7.33e-06 | PASS |
| RPM-Net AUROC | 0.5600 | 0.560034 | 3.35e-05 | PASS |
| RPM-Net AUPR-OUT | 0.0272 | 0.027245 | 4.52e-05 | PASS |
| RPM-Net recall | 0.0015 | 0.001478 | 2.21e-05 | PASS |
| RPM-Net FRR | 0.0067 | 0.006680 | 2.04e-05 | PASS |
| CADE pre-F1 | 0.8647 | 0.864675 | 2.46e-05 | PASS |
| CADE post-F1 | 0.7762 | 0.776246 | 4.56e-05 | PASS |
| CADE AUROC | 0.6935 | 0.693490 | 9.84e-06 | PASS |
| CADE AUPR-OUT | 0.0395 | 0.039518 | 1.78e-05 | PASS |
| CADE recall | 0.0104 | 0.010417 | 1.72e-05 | PASS |
| CADE FRR | 0.0535 | 0.053519 | 1.86e-05 | PASS |
| EFC pre-F1 | 0.6188 | 0.618792 | 7.67e-06 | PASS |
| EFC post-F1 | 0.6127 | 0.612747 | 4.73e-05 | PASS |
| EFC AUROC | 0.5446 | 0.544572 | 2.78e-05 | PASS |
| EFC AUPR-OUT | 0.0609 | 0.060916 | 1.55e-05 | PASS |
| EFC recall | 0.3910 | 0.391043 | 4.26e-05 | PASS |
| EFC FRR | 0.0489 | 0.048858 | 4.22e-05 | PASS |
| Abl random_groups AUPR | 0.0618 | 0.061775 | 2.48e-05 | PASS |
| Abl no_compact AUPR | 0.2987 | 0.298735 | 3.49e-05 | PASS |
| Abl no_proto_sep AUPR | 0.5412 | 0.541183 | 1.74e-05 | PASS |
| Abl no_group_swap AUPR | 0.3891 | 0.389149 | 4.88e-05 | PASS |
| Strategy A auroc | 0.8617 | 0.861719 | 1.88e-05 | PASS |
| Strategy A aupr_out | 0.5738 | 0.573751 | 4.87e-05 | PASS |
| Strategy A unknown_recall | 0.5808 | 0.580770 | 3.04e-05 | PASS |
| Strategy A known_rejection_rate | 0.0534 | 0.053438 | 3.78e-05 | PASS |
| Strategy A known_macro_f1_post_rejection | 0.8543 | 0.854309 | 9.05e-06 | PASS |
| Strategy B auroc | 0.8584 | 0.858446 | 4.59e-05 | PASS |
| Strategy B aupr_out | 0.3597 | 0.359738 | 3.80e-05 | PASS |
| Strategy B unknown_recall | 0.5865 | 0.586501 | 8.56e-07 | PASS |
| Strategy B known_rejection_rate | 0.0497 | 0.049671 | 2.91e-05 | PASS |
| Strategy B known_macro_f1_post_rejection | 0.8878 | 0.887797 | 3.50e-06 | PASS |
| Strategy C auroc | 0.8797 | 0.879696 | 4.49e-06 | PASS |
| Strategy C aupr_out | 0.5441 | 0.544051 | 4.91e-05 | PASS |
| Strategy C unknown_recall | 0.7305 | 0.730522 | 2.18e-05 | PASS |
| Strategy C known_rejection_rate | 0.0496 | 0.049636 | 3.55e-05 | PASS |
| Strategy C known_macro_f1_post_rejection | 0.8970 | 0.896958 | 4.23e-05 | PASS |
| Strategy D auroc | 0.8370 | 0.837032 | 3.22e-05 | PASS |
| Strategy D aupr_out | 0.4189 | 0.418908 | 8.19e-06 | PASS |
| Strategy D unknown_recall | 0.4011 | 0.401081 | 1.86e-05 | PASS |
| Strategy D known_rejection_rate | 0.0497 | 0.049718 | 1.77e-05 | PASS |
| Strategy D known_macro_f1_post_rejection | 0.8996 | 0.899553 | 4.73e-05 | PASS |
| CICIDS2017 R0 AUROC | 0.5039 | 0.503852 | 4.84e-05 | PASS |
| CICIDS2017 R1B benign AUROC | 0.6912 | 0.691232 | 3.18e-05 | PASS |
| CICIDS2017 R1B all-known AUROC | 0.6298 | 0.629764 | 3.60e-05 | PASS |
| CICIDS2017 R1 AUROC | 0.6817 | 0.681655 | 4.49e-05 | PASS |
| InSDN R0 AUROC | 0.5005 | 0.500474 | 2.59e-05 | PASS |
| InSDN R1B benign AUROC | 0.7939 | 0.793894 | 6.02e-06 | PASS |
| InSDN R1B all-known AUROC | 0.6239 | 0.623906 | 5.53e-06 | PASS |
| InSDN R2 AUROC | 0.7879 | 0.787947 | 4.74e-05 | PASS |

**65 PASS / 0 FAIL / 0 MISSING** (tolerance 0.0001)

## 3. Exhaustive numeric-leaf diff (reproduced vs released JSON)

| experiment | numeric leaves compared | max abs diff | mismatches > tol | missing keys |
|---|---|---|---|---|
| GroupSpliceNet seed42 | 174 | 0.000e+00 | 0 | 201 |
| GroupSpliceNet seed43 | 174 | 0.000e+00 | 0 | 241 |
| GroupSpliceNet seed44 | 174 | 0.000e+00 | 0 | 161 |
| General OOD baselines | 170 | 0.000e+00 | 0 | 0 |
| Calibration A-D audit | 391 | 0.000e+00 | 0 | 0 |
| Ablation random_groups | 251 | 0.000e+00 | 0 | 0 |
| Ablation no_compact | 184 | 0.000e+00 | 0 | 0 |
| Ablation no_prototype_separation | 182 | 0.000e+00 | 0 | 0 |
| Ablation no_group_swap | 179 | 0.000e+00 | 0 | 0 |
| SOTA RPM-Net | 56 | 0.000e+00 | 0 | 0 |
| SOTA CADE | 145 | 1.000e+00 | 18 | 0 |
| SOTA EFC | 39 | 0.000e+00 | 0 | 0 |
| Transfer BC8 (2017+InSDN) | 7180 | 0.000e+00 | 0 | 0 |
| Transfer BC8 EFC | 984 | 0.000e+00 | 0 | 0 |
| Calibration freeze A-D | 42 | 0.000e+00 | 0 | 0 |
| CICIDS2017 transfer eval | 785 | 0.000e+00 | 0 | 0 |
| GS42 vs reeval reference | 174 | 4.192e-04 | 4 | 0 |
| CADE explanation eval | 29 | 1.000e+00 | 18 | 0 |
| CADE explanation REPLAY | 29 | 0.000e+00 | 0 | 0 |

### Mismatch detail

**GroupSpliceNet seed42**
- 201 keys absent from reproduced output, grouped: `history` x200, `val_reject_rate` x1

**GroupSpliceNet seed43**
- 241 keys absent from reproduced output, grouped: `history` x240, `val_reject_rate` x1

**GroupSpliceNet seed44**
- 161 keys absent from reproduced output, grouped: `history` x160, `val_reject_rate` x1

**SOTA CADE**
- `explanation_distance_mm1.crossing_success_count`: released=141.000000 reproduced=142.000000 diff=1.000e+00
- `explanation_distance_mm1.crossing_success_ratio`: released=0.712121 reproduced=0.717172 diff=5.051e-03
- `explanation_distance_mm1.important_features_mean`: released=8.919192 reproduced=8.853535 diff=6.566e-02
- `explanation_distance_mm1.important_features_std`: released=8.399347 reproduced=8.548363 diff=1.490e-01
- `explanation_distance_mm1.per_unknown_class.Bot.crossing_success_ratio`: released=0.640000 reproduced=0.700000 diff=6.000e-02
- `explanation_distance_mm1.per_unknown_class.Bot.important_features_mean`: released=4.900000 reproduced=4.800000 diff=1.000e-01
- `explanation_distance_mm1.per_unknown_class.Bot.pert_dist_mean`: released=0.032702 reproduced=0.033976 diff=1.274e-03
- `explanation_distance_mm1.per_unknown_class.Brute Force -Web.crossing_success_ratio`: released=0.660000 reproduced=0.700000 diff=4.000e-02
- `explanation_distance_mm1.per_unknown_class.Brute Force -Web.important_features_mean`: released=13.160000 reproduced=12.900000 diff=2.600e-01
- `explanation_distance_mm1.per_unknown_class.Brute Force -Web.pert_dist_mean`: released=0.034759 reproduced=0.035652 diff=8.932e-04
- `explanation_distance_mm1.per_unknown_class.Brute Force -XSS.crossing_success_ratio`: released=0.750000 reproduced=0.812500 diff=6.250e-02
- `explanation_distance_mm1.per_unknown_class.Brute Force -XSS.important_features_mean`: released=11.687500 reproduced=12.666667 diff=9.792e-01
- `explanation_distance_mm1.per_unknown_class.Brute Force -XSS.pert_dist_mean`: released=0.033227 reproduced=0.032027 diff=1.200e-03
- `explanation_distance_mm1.per_unknown_class.Infilteration.crossing_success_ratio`: released=0.800000 reproduced=0.660000 diff=1.400e-01
- `explanation_distance_mm1.per_unknown_class.Infilteration.important_features_mean`: released=6.040000 reproduced=5.200000 diff=8.400e-01
- `explanation_distance_mm1.per_unknown_class.Infilteration.pert_dist_mean`: released=0.033230 reproduced=0.049289 diff=1.606e-02
- `explanation_distance_mm1.perturbed_distance_mean`: released=0.033482 reproduced=0.037794 diff=4.312e-03
- `explanation_distance_mm1.perturbed_distance_std`: released=0.019221 reproduced=0.058027 diff=3.881e-02

**GS42 vs reeval reference**
- `scores.standardized_prototype_distance.infiltration_bootstrap.auroc`: released=0.516882 reproduced=0.516555 diff=3.272e-04
- `scores.standardized_prototype_distance.infiltration_bootstrap.ci_high`: released=0.547959 reproduced=0.547540 diff=4.192e-04
- `scores.standardized_prototype_distance.infiltration_bootstrap.ci_low`: released=0.487866 reproduced=0.487544 diff=3.218e-04
- `scores.standardized_prototype_distance.per_unknown_class.Infilteration.auroc`: released=0.516882 reproduced=0.516555 diff=3.272e-04

**CADE explanation eval**
- `crossing_success_count`: released=141.000000 reproduced=142.000000 diff=1.000e+00
- `crossing_success_ratio`: released=0.712121 reproduced=0.717172 diff=5.051e-03
- `important_features_mean`: released=8.919192 reproduced=8.853535 diff=6.566e-02
- `important_features_std`: released=8.399347 reproduced=8.548363 diff=1.490e-01
- `per_unknown_class.Bot.crossing_success_ratio`: released=0.640000 reproduced=0.700000 diff=6.000e-02
- `per_unknown_class.Bot.important_features_mean`: released=4.900000 reproduced=4.800000 diff=1.000e-01
- `per_unknown_class.Bot.pert_dist_mean`: released=0.032702 reproduced=0.033976 diff=1.274e-03
- `per_unknown_class.Brute Force -Web.crossing_success_ratio`: released=0.660000 reproduced=0.700000 diff=4.000e-02
- `per_unknown_class.Brute Force -Web.important_features_mean`: released=13.160000 reproduced=12.900000 diff=2.600e-01
- `per_unknown_class.Brute Force -Web.pert_dist_mean`: released=0.034759 reproduced=0.035652 diff=8.932e-04
- `per_unknown_class.Brute Force -XSS.crossing_success_ratio`: released=0.750000 reproduced=0.812500 diff=6.250e-02
- `per_unknown_class.Brute Force -XSS.important_features_mean`: released=11.687500 reproduced=12.666667 diff=9.792e-01
- `per_unknown_class.Brute Force -XSS.pert_dist_mean`: released=0.033227 reproduced=0.032027 diff=1.200e-03
- `per_unknown_class.Infilteration.crossing_success_ratio`: released=0.800000 reproduced=0.660000 diff=1.400e-01
- `per_unknown_class.Infilteration.important_features_mean`: released=6.040000 reproduced=5.200000 diff=8.400e-01
- `per_unknown_class.Infilteration.pert_dist_mean`: released=0.033230 reproduced=0.049289 diff=1.606e-02
- `perturbed_distance_mean`: released=0.033482 reproduced=0.037794 diff=4.312e-03
- `perturbed_distance_std`: released=0.019221 reproduced=0.058027 diff=3.881e-02

## 4. Notes on the only non-bit-exact items

1. **CADE Module-4 mask search** (`explanation_distance_mm1` in the eval-only run). The 198 selected drift flows and their original distances are bit-identical, and every CADE detection/classification metric, per-class table and inspection PR curve is exactly equal. Only the learned perturbation masks differ: `explain_drift_instance_pytorch` initialises `nn.Parameter(torch.rand(dim))` and draws `torch.rand` per step from the **global torch RNG**, whose state in the original run had been advanced by 30 MLP + 250 CAE training epochs. Frozen weights do not carry that state, so an eval-only run cannot re-derive the masks. Replaying the RELEASED masks through the identical downstream distance computation (`cade_explanation_replay/explanation_replay.json`) reproduces all 29 reported explanation statistics with zero difference, including the paper's 8.92 +/- 8.40 features, 0.0944 -> 0.0335 distance reduction and 141/198 = 71.21% crossing rate.

2. **`groupsplicenet_reeval_metrics.json` infiltration bootstrap** (4 leaves, ~3e-4). This is a separate historical re-evaluation artifact. The authoritative `groupsplicenet_metrics.json` bootstrap values match the reproduction exactly (auroc 0.51655450503766, ci 0.48754444457612145 / 0.5475400477493534); the reeval file was produced under a different RNG state. No paper table depends on the reeval file.

3. **Absent keys** are training-only artifacts (`history`, `val_reject_rate`) that an eval-only run from frozen weights does not emit. They are not test metrics.

4. **`results/transfer/cicids2017_transfer_from_lw4_metrics.json`** is a legacy pre-strict-split artifact; the released `eval_2018_on_2017.py` emits the strict LW8 protocol, which matches `results/transfer/lw8_cicids2017_metrics.json` exactly (785 leaves, zero difference).

5. **Unit tests**: 42/43 pass as released. The single failure is a stale test fixture, not a model defect: `src/tests/test_group_splice_protocol_a.py:227` builds an `argparse.Namespace` without `resume`, which `src/train_group_splice.py:931` reads. Adding `resume=False` in the FX1-local copy (`FX1/tests_patched/`) gives 43/43. The released repo was left unmodified (MANIFEST re-verified: 74/74 files, 0 mismatches).
