"""Part B, Stage 3: PyTorch neural-network challenger for cancellation risk.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partB_cancel_stage3.py

Protocol: the test split is untouched until the single comparison table at the
end. The network is fit on 80% of the training split, early-stopped and
thresholded on the remaining stratified 20% (seed 42). The Stage 2 preprocessing
is reused exactly as saved -- it is fitted once in ``models/cancel_pipeline.joblib``
and only *transformed* here, which is what task 17 requires ("same fitted
preprocessing from Stage 2, convert to dense arrays").
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import CANCEL_TARGET, SEED

FN_COST = 120  # INR per missed cancellation.
FP_COST = 15  # INR per false alarm.
THRESHOLDS = np.round(np.arange(5, 96) / 100.0, 2)
PATIENCE = 8
MAX_EPOCHS = 60


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            cells.append(
                floatfmt.format(float(value))
                if isinstance(value, (float, np.floating))
                else str(value)
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def confusion_at(y_true, prob, threshold: float) -> dict:
    """Confusion cells, precision/recall/F1 and INR cost per 1,000 orders."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    hand_precision = tp / (tp + fp) if (tp + fp) else 0.0
    hand_recall = tp / (tp + fn) if (tp + fn) else 0.0
    denom = hand_precision + hand_recall
    hand_f1 = 2 * hand_precision * hand_recall / denom if denom else 0.0
    assert abs(precision - hand_precision) < 1e-12
    assert abs(recall - hand_recall) < 1e-12
    assert abs(float(f1_score(y_true, y_pred, zero_division=0)) - hand_f1) < 1e-12
    cost_per_1000 = float((FN_COST * fn + FP_COST * fp) / len(y_true) * 1000.0)
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision,
        "recall": recall,
        "f1": hand_f1,
        "cost_per_1000_inr": cost_per_1000,
    }


# --------------------------------------------------------------------------- #
# 17. Inputs: reuse the fitted Stage 2 preprocessing, split a stratified 20%.
# --------------------------------------------------------------------------- #
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train[CANCEL_TARGET].astype(int)
y_test = test[CANCEL_TARGET].astype(int)

stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
featurizer = stage2_pipe[:-1]  # build_features -> imputer/scaler/one-hot, already fitted
X_all = featurizer.transform(train).astype(np.float32)
X_test = featurizer.transform(test).astype(np.float32)
feature_names = list(stage2_pipe.named_steps["prep"].get_feature_names_out())

assert X_all.shape == (len(train), len(feature_names))
assert X_test.shape == (len(test), len(feature_names))
assert not np.isnan(X_all).any() and not np.isnan(X_test).any()
print(f"train matrix {X_all.shape}, test matrix {X_test.shape} "
      f"(float32, from the fitted Stage 2 pipeline)")

idx_fit, idx_val = train_test_split(
    np.arange(len(train)), test_size=0.2, stratify=y_train, random_state=SEED
)
assert np.intersect1d(idx_fit, idx_val).size == 0
X_fit, y_fit = X_all[idx_fit], y_train.to_numpy()[idx_fit]
X_val, y_val = X_all[idx_val], y_train.to_numpy()[idx_val]
print(f"fit part {len(idx_fit)} rows: cancelled {int(y_fit.sum())} "
      f"({y_fit.mean():.6f}); validation part {len(idx_val)} rows: "
      f"cancelled {int(y_val.sum())} ({y_val.mean():.6f})")

n_pos, n_neg = int(y_fit.sum()), int((y_fit == 0).sum())
pos_weight_value = n_neg / n_pos


# --------------------------------------------------------------------------- #
# 17. Architecture: 38 -> 64 (BN, ReLU) -> 32 (BN, ReLU) -> 1 (no BN/ReLU).
# --------------------------------------------------------------------------- #
class CancellationMLP(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for units in hidden:
            layers += [nn.Linear(width, units), nn.BatchNorm1d(units), nn.ReLU()]
            width = units
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(width, 1)
        self.apply(self._init_parameters)

    @staticmethod
    def _init_parameters(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Hidden stack then one raw logit per row; shape (batch, 1)."""
        return self.output(self.hidden(features))


torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

heading("17. MODEL, INITIALISATION AND PARAMETER COUNT")
model = CancellationMLP(n_features=len(feature_names))
print(model)
print(f"input features: {len(feature_names)}; hidden widths: 64, 32; output: 1 "
      f"(linear, no BatchNorm/ReLU after it)")

linear_terms = []
bn_terms = []
for module in model.modules():
    if isinstance(module, nn.Linear):
        linear_terms.append((module.in_features, module.out_features,
                             module.in_features * module.out_features + module.out_features))
    elif isinstance(module, nn.BatchNorm1d):
        bn_terms.append((module.num_features, 2 * module.num_features))
linear_total = sum(term[2] for term in linear_terms)
bn_total = sum(term[1] for term in bn_terms)
formula_total = linear_total + bn_total
parameter_total = sum(p.numel() for p in model.parameters())
assert formula_total == parameter_total, (formula_total, parameter_total)

print("\nparameter count by formula (Linear: in*out + bias; BatchNorm: 2*features):")
for in_f, out_f, count in linear_terms:
    print(f"  Linear {in_f:>3} -> {out_f:<3} : {in_f}*{out_f} + {out_f} = {count}")
for features, count in bn_terms:
    print(f"  BatchNorm1d {features:>3}   : 2*{features} = {count}")
print(f"  formula total = {linear_total} (linear) + {bn_total} (BN) = {formula_total}")
print(f"  sum(p.numel() for p in model.parameters()) = {parameter_total}")
assert abs(parameter_total - 4801) < 1e-9, parameter_total
print("assertion passed: the two counts are equal")

# --------------------------------------------------------------------------- #
# 18. Loss and optimiser.
# --------------------------------------------------------------------------- #
heading("18. LOSS AND OPTIMISER")
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)
print(f"BCEWithLogitsLoss(pos_weight = n_neg/n_pos = {n_neg}/{n_pos} = "
      f"{pos_weight_value:.6f}); Adam(lr=1e-3)")
print("ReduceLROnPlateau(mode='max', factor=0.5, patience=3) on validation PR-AUC")

# --------------------------------------------------------------------------- #
# 19. Training loop: batch 256, five ordered steps, eval without gradients.
# --------------------------------------------------------------------------- #
heading("19-20. TRAINING LOOP, SCHEDULER AND EARLY STOPPING")
train_ds = TensorDataset(
    torch.from_numpy(X_fit),
    torch.from_numpy(y_fit.astype(np.float32)).unsqueeze(1),
)
train_loader = DataLoader(
    train_ds,
    batch_size=256,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
)
print(f"{len(train_ds)} fit rows -> {len(train_loader)} mini-batches of 256 "
      f"(last batch {len(train_ds) % 256})")


@torch.no_grad()
def predict_logits(net: nn.Module, features: np.ndarray) -> torch.Tensor:
    """Evaluate with gradient tracking disabled and BatchNorm in eval mode."""
    net.eval()
    return net(torch.from_numpy(features)).squeeze(1)


epoch_rows: list[dict] = []
best_ap = -1.0
best_epoch = 0
best_state: dict | None = None
epochs_without_improvement = 0

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    learning_rate = optimizer.param_groups[0]["lr"]
    running_loss = 0.0
    seen = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()          # 1. clear previous gradients
        logits = model(xb)             # 2. forward pass
        loss = criterion(logits, yb)   # 3. loss on logits
        loss.backward()                # 4. backpropagate
        optimizer.step()               # 5. update parameters
        running_loss += float(loss.item()) * len(xb)
        seen += len(xb)
    train_loss = running_loss / seen

    val_logits = predict_logits(model, X_val)
    val_prob = torch.sigmoid(val_logits).numpy()
    val_ap = float(average_precision_score(y_val, val_prob))

    improved = val_ap > best_ap
    if improved:
        best_ap, best_epoch = val_ap, epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
    epoch_rows.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pr_auc": val_ap,
            "learning_rate": learning_rate,
            "best": "yes" if improved else "",
        }
    )
    print(f"epoch {epoch:2d} | loss {train_loss:.6f} | val PR-AUC {val_ap:.6f} | "
          f"lr {learning_rate:.3e} | "
          + ("best" if improved else f"no gain {epochs_without_improvement}/{PATIENCE}"))
    scheduler.step(val_ap)
    if epochs_without_improvement >= PATIENCE:
        print(f"early stop: {PATIENCE} epochs without improvement "
              f"(best epoch {best_epoch}, val PR-AUC {best_ap:.6f})")
        break

epochs_run = len(epoch_rows)
assert best_state is not None
distinct_lrs = sorted({round(r["learning_rate"], 12) for r in epoch_rows}, reverse=True)
print(f"\nepochs run {epochs_run}/{MAX_EPOCHS}; best epoch {best_epoch}; "
      f"best val PR-AUC {best_ap:.6f}")
print(f"learning rates observed: {[f'{lr:.3e}' for lr in distinct_lrs]} "
      f"-> scheduler fired {len(distinct_lrs) - 1} time(s)")

Path("experiments").mkdir(exist_ok=True)
pd.DataFrame(epoch_rows).to_csv(
    "experiments/cancel_mlp_epochs.csv", index=False, float_format="%.6f"
)
print("epoch log saved: experiments/cancel_mlp_epochs.csv")

# --------------------------------------------------------------------------- #
# Checkpoint: save the best weights, reload into a fresh model, compare logits.
# --------------------------------------------------------------------------- #
heading("CHECKPOINT SAVE AND RELOAD CHECK")
model.load_state_dict(best_state)
Path("models").mkdir(exist_ok=True)
checkpoint = Path("models/cancel_mlp.pt")
torch.save(model.state_dict(), checkpoint)
model.eval()
val_logits_in_memory = predict_logits(model, X_val)

reloaded = CancellationMLP(n_features=len(feature_names))
reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
reloaded.eval()
val_logits_reloaded = predict_logits(reloaded, X_val)
reload_diff = float((val_logits_in_memory - val_logits_reloaded).abs().max())
assert reload_diff <= 1e-6, reload_diff
print(f"saved {checkpoint} ({checkpoint.stat().st_size} bytes); fresh model logits "
      f"max |difference| = {reload_diff:.2e} (<= 1e-6)")

# --------------------------------------------------------------------------- #
# 21. Threshold on validation only, then the single test comparison.
# --------------------------------------------------------------------------- #
heading("21. THRESHOLD ON VALIDATION, THEN TEST COMPARISON")
val_prob = torch.sigmoid(predict_logits(reloaded, X_val)).numpy()
val_sweep = pd.DataFrame([confusion_at(y_val, val_prob, t) for t in THRESHOLDS])
best_cost = val_sweep["cost_per_1000_inr"].min()
minima = val_sweep[np.isclose(val_sweep["cost_per_1000_inr"], best_cost, atol=1e-9)]
best_val = minima.sort_values("threshold").iloc[0]
mlp_threshold = float(best_val["threshold"])
print(f"validation rows {len(y_val)}; cost minimum {best_cost:.6f} INR/1,000 at "
      f"{len(minima)} threshold(s); chosen {mlp_threshold:.2f} (tie-break: lowest)")
best5 = val_sweep.sort_values("cost_per_1000_inr").head(5)
print(md(best5[["threshold", "tp", "fp", "fn", "tn", "precision", "recall",
                "cost_per_1000_inr"]]))

test_prob = torch.sigmoid(predict_logits(reloaded, X_test)).numpy()
mlp_test = confusion_at(y_test, test_prob, mlp_threshold)
mlp_test_at_059 = confusion_at(y_test, test_prob, 0.59)
mlp_roc = float(roc_auc_score(y_test, test_prob))
mlp_ap = float(average_precision_score(y_test, test_prob))

xgb_pipe = joblib.load("models/cancel_pipeline.joblib")
xgb_config = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
xgb_threshold = float(xgb_config["chosen_threshold"])
xgb_prob = xgb_pipe.predict_proba(test)[:, 1]
xgb_test = confusion_at(y_test, xgb_prob, xgb_threshold)
# Stage 3 must reproduce Stage 2's frozen-threshold cells exactly.
for key, expected in xgb_config["test_at_chosen"].items():
    if key in ("tn", "fp", "fn", "tp"):
        assert xgb_test[key] == expected, (key, xgb_test[key], expected)
print(f"Stage 2 pipeline reproduced exactly at threshold {xgb_threshold:.2f} "
      f"(TP {xgb_test['tp']}, FP {xgb_test['fp']}, FN {xgb_test['fn']}, "
      f"TN {xgb_test['tn']})")

comparison = pd.DataFrame(
    [
        {"model": "mlp", "threshold": mlp_threshold, "pr_auc": mlp_ap,
         "roc_auc": mlp_roc, "tp": mlp_test["tp"], "fp": mlp_test["fp"],
         "fn": mlp_test["fn"], "precision": mlp_test["precision"],
         "recall": mlp_test["recall"],
         "cost_per_1000_inr": mlp_test["cost_per_1000_inr"]},
        {"model": "xgboost_stage2", "threshold": xgb_threshold,
         "pr_auc": float(xgb_config["test_pr_auc"]),
         "roc_auc": float(xgb_config["test_roc_auc"]),
         "tp": xgb_test["tp"], "fp": xgb_test["fp"], "fn": xgb_test["fn"],
         "precision": xgb_test["precision"], "recall": xgb_test["recall"],
         "cost_per_1000_inr": xgb_test["cost_per_1000_inr"]},
    ]
)
print("\nsame test split, each model at its own cost-chosen threshold:")
print(md(comparison))

print(f"\nMLP at the Stage 2 threshold 0.59 for reference: TP "
      f"{mlp_test_at_059['tp']}, FP {mlp_test_at_059['fp']}, "
      f"FN {mlp_test_at_059['fn']}, TN {mlp_test_at_059['tn']}, "
      f"cost {mlp_test_at_059['cost_per_1000_inr']:.6f} INR/1,000")

cheaper = comparison.loc[comparison["cost_per_1000_inr"].idxmin(), "model"]
higher_ap = comparison.loc[comparison["pr_auc"].idxmax(), "model"]
print(f"decision inputs: lower test cost -> {cheaper}; higher test PR-AUC -> {higher_ap}")

print("\nDone. Part B Stage 3 complete (tasks 17-21). "
      "Write reports/partB_neural_challenger.md from these numbers.")
