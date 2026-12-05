# Part B Stage 3 — Neural-network challenger (PyTorch)

**Status (5 Dec 2026):** tasks 17–21 complete and verified by `scripts/partB_cancel_stage3.py` (run from the repository root with `set PYTHONPATH=.`; PyTorch 2.15.0+cpu, Python 3.12.10, CPU only). Every number below is printed by that script. The test split is touched once, at the end, for the single comparison table; the network is fit, early-stopped and thresholded on the training split only.

## Protocol and inputs

- The inputs are the **fitted** Stage 2 preprocessing applied to the raw order frames: `models/cancel_pipeline.joblib[:-1]` (build_features → median/mode imputation → standard scaling → full one-hot), used for `transform` only, never refit. Output: 9,568 × 38 float32 for training and 2,392 × 38 for test, with no missing values (asserted).
- Stratified 20% hold-out from the training split (seed 42): **fit 7,654 rows** (501 cancelled, 0.065456), **validation 1,914 rows** (125 cancelled, 0.065308). The two index sets are asserted disjoint.
- The test split is not used for the architecture, the epoch count, the learning rate, the early-stopping point or the threshold.

One caveat to state plainly: because the brief requires the Stage 2 preprocessing to be reused as fitted, its imputer/scaler/one-hot statistics were estimated on all 9,568 training rows, including the 1,914 validation rows. No labels are involved, and the effect on standardisation is negligible, but it is a (tiny) information leak into validation and is recorded here rather than hidden.

## 17. Model and parameter count

`CancellationMLP`: `Linear(38→64)` → `BatchNorm1d(64)` → `ReLU` → `Linear(64→32)` → `BatchNorm1d(32)` → `ReLU` → `Linear(32→1)`. The output layer is a plain linear layer — no BatchNorm and no ReLU after it. Initialisation is He/Kaiming (`kaiming_normal_(mode="fan_in", nonlinearity="relu")`) for every linear weight, zero biases, BatchNorm scale 1 and shift 0.

| component | formula | parameters |
|---|---|---|
| Linear 38 → 64 | 38·64 + 64 | 2,496 |
| Linear 64 → 32 | 64·32 + 32 | 2,080 |
| Linear 32 → 1 | 32·1 + 1 | 33 |
| BatchNorm1d 64 | 2·64 (scale + shift) | 128 |
| BatchNorm1d 32 | 2·32 (scale + shift) | 64 |
| **formula total** | 4,609 linear + 192 BN | **4,801** |
| `sum(p.numel() for p in model.parameters())` | — | **4,801** |

The script asserts the two totals are equal (4,801), and the ReLU layers contribute no parameters.

## 18. Loss and optimiser

`BCEWithLogitsLoss(pos_weight = n_neg/n_pos = 7,153/501 = 14.277445)` — note this is the **fit-part** ratio, not the full-train 14.284345 used by Stage 2, because the positive weight must come from the rows the network actually sees. Optimiser: `Adam(lr=1e-3)`, default betas.

## 19. Training loop

`DataLoader(batch_size=256, shuffle=True, generator seeded 42)` over 7,654 rows gives 30 mini-batches per epoch (last batch 230). Each batch runs the five steps in this order: `optimizer.zero_grad()` → forward → loss → `loss.backward()` → `optimizer.step()`. Evaluation calls `model.eval()` and runs under `torch.no_grad()`, so BatchNorm uses its running statistics and no graph is built.

## 20. Scheduler, early stopping and the epoch table

Schedule: `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on validation PR-AUC; early stopping on the same metric with **patience 8**; cap 60 epochs. Training ran **21 epochs**, best epoch **13** with validation PR-AUC **0.298638**. The scheduler fired twice: LR 1.000e-03 → 5.000e-04 at epoch 11 and 5.000e-04 → 2.500e-04 at epoch 18. The LR column below is the value used during that epoch, read from `optimizer.param_groups[0]["lr"]`.

| epoch | train loss | val PR-AUC | learning rate | best |
|---|---|---|---|---|
| 1 | 1.266349 | 0.221060 | 1.000e-03 | yes |
| 2 | 1.122406 | 0.249898 | 1.000e-03 | yes |
| 3 | 1.070988 | 0.263480 | 1.000e-03 | yes |
| 4 | 1.039258 | 0.275870 | 1.000e-03 | yes |
| 5 | 1.010629 | 0.280785 | 1.000e-03 | yes |
| 6 | 0.990831 | 0.292237 | 1.000e-03 | yes |
| 7 | 0.968443 | 0.291437 | 1.000e-03 |  |
| 8 | 0.949535 | 0.290135 | 1.000e-03 |  |
| 9 | 0.928949 | 0.286355 | 1.000e-03 |  |
| 10 | 0.920767 | 0.290651 | 1.000e-03 |  |
| 11 | 0.906410 | 0.295910 | 5.000e-04 | yes |
| 12 | 0.893743 | 0.290865 | 5.000e-04 |  |
| 13 | 0.882524 | **0.298638** | 5.000e-04 | yes |
| 14 | 0.874903 | 0.288063 | 5.000e-04 |  |
| 15 | 0.868661 | 0.289965 | 5.000e-04 |  |
| 16 | 0.864247 | 0.288515 | 5.000e-04 |  |
| 17 | 0.856489 | 0.290049 | 5.000e-04 |  |
| 18 | 0.842533 | 0.285016 | 2.500e-04 |  |
| 19 | 0.842667 | 0.292820 | 2.500e-04 |  |
| 20 | 0.837497 | 0.293001 | 2.500e-04 |  |
| 21 | 0.836335 | 0.286002 | 2.500e-04 |  |

Training loss falls monotonically from 1.266349 to 0.836335, while validation PR-AUC peaks at epoch 13 and then drifts down — the usual overfitting signal, and the reason early stopping exists. The two LR drops are visible in the table, and the first one (epoch 11) is what allowed the final improvement at epoch 13; the second drop did not produce a new best. The full log is saved in `experiments/cancel_mlp_epochs.csv`.

**Checkpoint.** The best state (epoch 13) is saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")` (25,845 bytes), loaded into a freshly constructed `CancellationMLP`, and compared on the validation logits: maximum absolute difference **0.00e+00** (asserted ≤ 1e-6). The reloaded model is what the threshold and test sections use.

## 21. Threshold and test comparison

The threshold uses the same cost rule as Stage 2 — minimise `(120·FN + 15·FP)/n` — but on the **validation** probabilities (`n = 1,914`, 125 positives). The sweep runs 0.05–0.95 in steps of 0.01; the minimum is unique.

| threshold | TP | FP | FN | TN | precision | recall | cost (INR/1,000) |
|---|---|---|---|---|---|---|---|
| **0.75 (chosen)** | **53** | **88** | **72** | **1,701** | **0.375887** | **0.424000** | **5,203.76** |
| 0.69 | 61 | 155 | 64 | 1,634 | 0.282407 | 0.488000 | 5,227.27 |
| 0.68 | 62 | 165 | 63 | 1,624 | 0.273128 | 0.496000 | 5,242.95 |
| 0.72 | 56 | 119 | 69 | 1,670 | 0.320000 | 0.448000 | 5,258.62 |
| 0.70 | 59 | 144 | 66 | 1,645 | 0.290640 | 0.472000 | 5,266.46 |

Applying 0.75 unchanged to the test split, and comparing with the Stage 2 pipeline at its own frozen threshold (whose test cells the script reproduces exactly from `models/cancel_threshold.json`: TP 89, FP 339, FN 68, TN 1,896):

| model | threshold | PR-AUC | ROC-AUC | TP | FP | FN | TN | precision | recall | cost (INR/1,000) |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 0.75 | 0.270213 | 0.786837 | 59 | 159 | 98 | 2,076 | 0.270642 | 0.375796 | 5,913.46 |
| XGBoost (Stage 2) | 0.59 | **0.326859** | **0.793841** | 89 | 339 | 68 | 1,896 | 0.207944 | **0.566879** | **5,537.21** |

For reference the MLP at the Stage 2 threshold 0.59: TP 91, FP 362, FN 66, TN 1,873, cost 5,581.10 INR/1,000. That is **better than the MLP's own validation-chosen 0.75**, which is worth stating honestly: the validation set has only 125 positives, so a handful of orders move the cost curve and the tuned threshold does not transfer perfectly. The ranking metric (PR-AUC), which does not depend on a threshold, is the more reliable comparison, and there the network is clearly behind (0.270 versus 0.327).

## Recommendation (≤150 words)

Serve XGBoost. On the same 2,392 test orders it reaches PR-AUC 0.326859 against the network's 0.270213, and at each model's own cost-chosen threshold it costs INR 5,537 versus 5,913 per 1,000 orders while catching 89 cancellations instead of 59. The network's higher precision (0.271 versus 0.208) comes from operating at a much shallower point, not from better ranking. XGBoost is also explainable — the pruned tree and SHAP values justify any individual decision, which the MLP cannot do without extra machinery — and its artefact is simpler to serve. One fairness caveat: the network trained on 7,654 rows versus XGBoost's 9,568. Even so, the gap in ranking quality, interpretability and operating cost is large enough that the challenger should remain a documented comparison, not the served model.
