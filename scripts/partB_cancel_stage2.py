"""Part B, Stage 2b: interpretable decision tree with pruning, cost-sensitive
threshold sweep on out-of-fold probabilities, SHAP explanations and the saved
cancellation artefacts.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partB_cancel_stage2.py

Protocol: every choice is made on the training split only.
  * the tree's pruning is selected by the same shared stratified 5-fold CV;
  * the cost threshold is chosen on out-of-fold probabilities produced by that
    same 5-fold split, never on a model fitted and scored on the same rows;
  * the test split is used once, at the end, to report the fixed threshold and
    the SHAP examples. No test number feeds back into a choice.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text
import xgboost as xgb
from xgboost import XGBClassifier

from src.features import CANCEL_TARGET, SEED, make_pipeline

FN_COST = 120  # INR: a missed cancellation wastes a rider dispatch.
FP_COST = 15  # INR: a false alarm costs one proactive confirmation call.
THRESHOLDS = np.round(np.arange(5, 96) / 100.0, 2)  # 0.05 ... 0.95 step 0.01
PRUNE_GRID = [(d, leaf) for d in (2, 3, 4, 5, 6, None) for leaf in (1, 10, 25)]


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion_at(y_true, prob, threshold: float) -> dict:
    """Confusion cells plus precision/recall/F1, cross-checked by hand."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    library = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    hand_precision = tp / (tp + fp) if (tp + fp) else 0.0
    hand_recall = tp / (tp + fn) if (tp + fn) else 0.0
    denom = hand_precision + hand_recall
    hand = {
        "precision": hand_precision,
        "recall": hand_recall,
        "f1": 2 * hand_precision * hand_recall / denom if denom else 0.0,
    }
    for key in library:
        assert abs(library[key] - hand[key]) < 1e-12, (key, library[key], hand[key])
    # Independent cost path: per-order costs summed row by row.
    per_order = np.where(
        y_true == 1,
        FN_COST * (y_pred == 0),
        FP_COST * (y_pred == 1),
    )
    cost_per_1000 = float(per_order.mean() * 1000.0)
    formula_per_1000 = float((FN_COST * fn + FP_COST * fp) / len(y_true) * 1000.0)
    assert abs(cost_per_1000 - formula_per_1000) < 1e-9, (
        cost_per_1000,
        formula_per_1000,
    )
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        **library,
        "cost_per_1000_inr": cost_per_1000,
    }


# --------------------------------------------------------------------------- #
# Shared setup — identical to Stage 2a so both scripts fit the same rows.
# --------------------------------------------------------------------------- #
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train[CANCEL_TARGET].astype(int)
y_test = test[CANCEL_TARGET].astype(int)
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train, X_test = train, test

n_pos, n_neg = int(y_train.sum()), int((y_train == 0).sum())
ratio = n_neg / n_pos
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(X_train, y_train))
data_version = sha256_file(Path("data/train.csv"))

print(f"train {len(train)} rows | test {len(test)} rows")
print(f"data_version (SHA-256 of data/train.csv): {data_version}")
print(f"costs: FN = INR {FN_COST}, FP = INR {FP_COST} (ratio {FN_COST / FP_COST:.0f}x)")
print(f"one shared StratifiedKFold(n_splits=5, shuffle=True, random_state={SEED}); "
      f"folds fit on {[len(i) for i, _ in cv_splits]} rows")

# --------------------------------------------------------------------------- #
heading("13. INTERPRETABLE DECISION TREE (GINI): UNPRUNED VS PRUNED")

full_tree_pipe = make_pipeline(
    DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts
).fit(X_train, y_train)
full_clf = full_tree_pipe.named_steps["model"]


def tree_stats(pipe) -> dict:
    clf = pipe.named_steps["model"]
    train_prob = pipe.predict_proba(X_train)[:, 1]
    test_prob = pipe.predict_proba(X_test)[:, 1]
    train_ap = float(average_precision_score(y_train, train_prob))
    test_ap = float(average_precision_score(y_test, test_prob))
    return {
        "depth": int(clf.get_depth()),
        "leaves": int(clf.get_n_leaves()),
        "nodes": int(clf.tree_.node_count),
        "train_pr_auc": train_ap,
        "test_pr_auc": test_ap,
        "gap": train_ap - test_ap,
        "train_roc_auc": float(roc_auc_score(y_train, train_prob)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
    }


# Root Gini hand check: the root holds every training row, so the impurity is
# 1 - sum(p_k^2) over the two class proportions — no library call needed.
p1 = n_pos / len(y_train)
p0 = n_neg / len(y_train)
root_gini_hand = 1.0 - (p0**2 + p1**2)
root_gini_tree = float(full_clf.tree_.impurity[0])
root_rows = float(full_clf.tree_.weighted_n_node_samples[0])
assert abs(root_rows - len(y_train)) < 1e-9, (root_rows, len(y_train))
assert abs(root_gini_hand - root_gini_tree) < 1e-9, (root_gini_hand, root_gini_tree)
print(f"root node: {int(root_rows)} rows, p(cancelled) = {n_pos}/{len(y_train)} = {p1:.6f}")
print(f"root Gini by hand = 1 - (p0^2 + p1^2) = 1 - ({p0**2:.9f} + {p1**2:.9f}) "
      f"= {root_gini_hand:.9f}")
print(f"root Gini from sklearn tree_.impurity[0] = {root_gini_tree:.9f} "
      f"-> difference {abs(root_gini_hand - root_gini_tree):.2e} (< 1e-9)")

unpruned = tree_stats(full_tree_pipe)
print(f"\nunpruned tree: depth {unpruned['depth']}, leaves {unpruned['leaves']}, "
      f"nodes {unpruned['nodes']}")
print(f"  train PR-AUC {unpruned['train_pr_auc']:.6f} | test PR-AUC "
      f"{unpruned['test_pr_auc']:.6f} | gap {unpruned['gap']:.6f}")

# Pre-pruning: grid on max_depth / min_samples_leaf, scored by the shared CV.
heading("13a. PRE-PRUNING (max_depth / min_samples_leaf) — CV ON TRAINING SPLIT")
pre_rows = []
for depth, leaf in PRUNE_GRID:
    pipe = make_pipeline(
        DecisionTreeClassifier(
            criterion="gini", max_depth=depth, min_samples_leaf=leaf, random_state=SEED
        ),
        freq_counts,
    )
    scores = cross_val_score(
        pipe, X_train, y_train, cv=cv_splits, scoring="average_precision", n_jobs=-1
    )
    pre_rows.append(
        {
            "max_depth": "none" if depth is None else depth,
            "min_samples_leaf": leaf,
            "cv_pr_auc_mean": float(np.mean(scores)),
            "cv_pr_auc_std": float(np.std(scores)),
        }
    )
pre_table = pd.DataFrame(pre_rows).sort_values("cv_pr_auc_mean", ascending=False)
print(md(pre_table))
best_pre = pre_table.iloc[0]
best_depth = None if best_pre["max_depth"] == "none" else int(best_pre["max_depth"])
best_leaf = int(best_pre["min_samples_leaf"])
pre_pipe = make_pipeline(
    DecisionTreeClassifier(
        criterion="gini", max_depth=best_depth, min_samples_leaf=best_leaf, random_state=SEED
    ),
    freq_counts,
).fit(X_train, y_train)
pre_stats = tree_stats(pre_pipe)
print(f"chosen pre-pruned tree: max_depth={best_depth}, min_samples_leaf={best_leaf}, "
      f"CV PR-AUC {best_pre['cv_pr_auc_mean']:.6f} +/- {best_pre['cv_pr_auc_std']:.6f}")

# Post-pruning: cost-complexity path over the full tree, alpha chosen by the
# same CV. The path is only a list of candidate penalties; selection is CV.
heading("13b. POST-PRUNING (cost-complexity, ccp_alpha) — CV ON TRAINING SPLIT")
X_train_prep = full_tree_pipe[:-1].transform(X_train)
path = full_clf.cost_complexity_pruning_path(X_train_prep, y_train)
alphas = np.unique(path.ccp_alphas)
alphas = alphas[alphas > 0]
pick = np.unique(np.linspace(0, len(alphas) - 1, num=min(12, len(alphas))).astype(int))
ccp_rows = []
for alpha in alphas[pick]:
    pipe = make_pipeline(
        DecisionTreeClassifier(criterion="gini", ccp_alpha=float(alpha), random_state=SEED),
        freq_counts,
    )
    scores = cross_val_score(
        pipe, X_train, y_train, cv=cv_splits, scoring="average_precision", n_jobs=-1
    )
    ccp_rows.append(
        {
            "ccp_alpha": float(alpha),
            "cv_pr_auc_mean": float(np.mean(scores)),
            "cv_pr_auc_std": float(np.std(scores)),
        }
    )
ccp_table = pd.DataFrame(ccp_rows).sort_values("cv_pr_auc_mean", ascending=False)
print(f"pruning path has {len(alphas)} positive alphas; {len(ccp_rows)} evaluated by CV:")
print(md(ccp_table))
best_ccp = ccp_table.iloc[0]
ccp_pipe = make_pipeline(
    DecisionTreeClassifier(
        criterion="gini", ccp_alpha=float(best_ccp["ccp_alpha"]), random_state=SEED
    ),
    freq_counts,
).fit(X_train, y_train)
ccp_stats = tree_stats(ccp_pipe)

# The pruned tree reported is the better of the two pruning strategies by mean
# CV PR-AUC (the same rule used to choose the model in Stage 2a).
if best_pre["cv_pr_auc_mean"] >= best_ccp["cv_pr_auc_mean"]:
    pruned_label = f"pre-pruned (max_depth={best_depth}, min_samples_leaf={best_leaf})"
    pruned_pipe, pruned_stats = pre_pipe, pre_stats
    pruned_params = f"max_depth={best_depth}, min_samples_leaf={best_leaf}"
else:
    pruned_label = f"ccp-pruned (ccp_alpha={best_ccp['ccp_alpha']:.9g})"
    pruned_pipe, pruned_stats = ccp_pipe, ccp_stats
    pruned_params = f"ccp_alpha={best_ccp['ccp_alpha']:.9g}"
print(f"\npruning choice rule: highest mean CV PR-AUC -> {pruned_label}")

rows = [
    {"tree": "unpruned", "params": "criterion=gini, no limit", **{
        k: unpruned[k] for k in ("depth", "leaves", "train_pr_auc", "test_pr_auc", "gap")
    }},
    {"tree": "pre-pruned", "params": f"max_depth={best_depth}, min_samples_leaf={best_leaf}", **{
        k: pre_stats[k] for k in ("depth", "leaves", "train_pr_auc", "test_pr_auc", "gap")
    }},
    {"tree": "ccp-pruned", "params": f"ccp_alpha={best_ccp['ccp_alpha']:.9g}", **{
        k: ccp_stats[k] for k in ("depth", "leaves", "train_pr_auc", "test_pr_auc", "gap")
    }},
]
gap_table = pd.DataFrame(rows)
gap_table["gap_change_vs_unpruned"] = gap_table["gap"] - unpruned["gap"]
print("\ntree comparison (train and test PR-AUC; gap = train - test):")
print(md(gap_table[["tree", "params", "depth", "leaves", "train_pr_auc",
                    "test_pr_auc", "gap", "gap_change_vs_unpruned"]]))
print(f"the unpruned tree memorises the training split (train PR-AUC "
      f"{unpruned['train_pr_auc']:.6f}) while test PR-AUC stays at "
      f"{unpruned['test_pr_auc']:.6f}: a gap of {unpruned['gap']:.6f}. "
      f"Pruning cuts that gap to {pruned_stats['gap']:.6f} "
      f"(change {pruned_stats['gap'] - unpruned['gap']:+.6f}).")

feature_names = list(full_tree_pipe.named_steps["prep"].get_feature_names_out())
rules = export_text(
    pruned_pipe.named_steps["model"], feature_names=feature_names, max_depth=4, decimals=4
)
print(f"\npruned rules (depth <= 4) for {pruned_label}:")
print(rules)
print(f"full pruned tree depth {pruned_stats['depth']}, leaves {pruned_stats['leaves']}; "
      "the text is truncated at depth 4 by request.")

# --------------------------------------------------------------------------- #
heading("14. COST THRESHOLD SWEEP ON TRAINING OUT-OF-FOLD PROBABILITIES")

xgb_params = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    scale_pos_weight=ratio,
    random_state=SEED,
    n_jobs=-1,
)
chosen_pipe = make_pipeline(XGBClassifier(**xgb_params), freq_counts)

# Out-of-fold probabilities: every training row is scored by a model that never
# saw it. This is the only honest input for threshold tuning.
oof_prob = cross_val_predict(
    chosen_pipe, X_train, y_train, cv=cv_splits, method="predict_proba", n_jobs=1
)[:, 1]
assert oof_prob.shape == (len(X_train),)
assert np.all((oof_prob > 0) & (oof_prob < 1))
print(f"chosen model: xgboost_scale_pos_weight (scale_pos_weight = "
      f"{n_neg}/{n_pos} = {ratio:.6f})")
print(f"OOF probabilities: {len(oof_prob)} rows, "
      f"{len(np.unique(oof_prob))} distinct values, mean {oof_prob.mean():.6f}")
print(f"pooled OOF PR-AUC {average_precision_score(y_train, oof_prob):.6f} "
      f"(Stage 2a per-fold mean was 0.263302; pooled and per-fold means differ "
      f"by construction)")

sweep_rows = []
for threshold in THRESHOLDS:
    metrics = confusion_at(y_train, oof_prob, threshold)
    sweep_rows.append(metrics)
sweep = pd.DataFrame(sweep_rows)
best_cost = sweep["cost_per_1000_inr"].min()
minima = sweep[np.isclose(sweep["cost_per_1000_inr"], best_cost, atol=1e-9)]
best = minima.sort_values("threshold").iloc[0]  # tie-break: lowest threshold
chosen_threshold = float(best["threshold"])
print(f"\ncost = (FN*{FN_COST} + FP*{FP_COST}) / n, scaled to INR per 1,000 orders")
print(f"lowest OOF cost {best_cost:.6f} INR per 1,000 at {len(minima)} "
      f"threshold(s); tie-break = lowest threshold")
print(md(sweep.sort_values("cost_per_1000_inr").head(8)[
    ["threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "cost_per_1000_inr"]
]))
print(f"\nchosen threshold {chosen_threshold:.2f}: cost {best['cost_per_1000_inr']:.6f} "
      f"INR/1,000, recall {best['recall']:.6f}, precision {best['precision']:.6f}, "
      f"flags {int(best['tp'] + best['fp'])} of {len(y_train)} training rows")
at_half = sweep[np.isclose(sweep["threshold"], 0.5)].iloc[0]
print(f"for comparison at 0.50: cost {at_half['cost_per_1000_inr']:.6f} INR/1,000, "
      f"recall {at_half['recall']:.6f}, precision {at_half['precision']:.6f}")

# Fixed threshold, then one evaluation on test with a model refit on all train.
chosen_pipe = chosen_pipe.fit(X_train, y_train)
test_prob = chosen_pipe.predict_proba(X_test)[:, 1]
test_at_chosen = confusion_at(y_test, test_prob, chosen_threshold)
test_at_half = confusion_at(y_test, test_prob, 0.5)
test_auc = float(roc_auc_score(y_test, test_prob))
test_ap = float(average_precision_score(y_test, test_prob))
print(f"\ntest split with the frozen threshold {chosen_threshold:.2f} "
      f"(model refit on all {len(X_train)} training rows):")
print(f"  TP {test_at_chosen['tp']}, FP {test_at_chosen['fp']}, "
      f"FN {test_at_chosen['fn']}, TN {test_at_chosen['tn']}")
print(f"  precision {test_at_chosen['precision']:.6f}, recall "
      f"{test_at_chosen['recall']:.6f}, F1 {test_at_chosen['f1']:.6f}")
print(f"  cost {test_at_chosen['cost_per_1000_inr']:.6f} INR/1,000")
print(f"at 0.50 on test: TP {test_at_half['tp']}, FP {test_at_half['fp']}, "
      f"FN {test_at_half['fn']}, TN {test_at_half['tn']}, cost "
      f"{test_at_half['cost_per_1000_inr']:.6f} INR/1,000")
print(f"test ROC-AUC {test_auc:.6f}, PR-AUC {test_ap:.6f} (reporting only)")

Path("experiments").mkdir(exist_ok=True)
sweep.to_csv("experiments/cancel_threshold_sweep.csv", index=False, float_format="%.6f")
print(f"\nsweep saved: experiments/cancel_threshold_sweep.csv ({len(sweep)} rows)")

# --------------------------------------------------------------------------- #
heading("15. SHAP (TREE EXPLAINER) FOR THE CHOSEN XGBOOST MODEL")

X_test_prep = chosen_pipe[:-1].transform(X_test)
model = chosen_pipe.named_steps["model"]
explainer = shap.TreeExplainer(model)
shap_values = np.asarray(explainer.shap_values(X_test_prep))
base_margin = float(np.ravel(explainer.expected_value)[0])
assert shap_values.shape == X_test_prep.shape, (shap_values.shape, X_test_prep.shape)
print(f"SHAP values shape {shap_values.shape}; base margin (expected value) "
      f"{base_margin:.9f}")

# Cross-check the explainer against XGBoost's own contribution API: the native
# bias term must equal SHAP's expected value, and the leaves must sum to the
# raw margin. Only the margin space is additive; probabilities are not.
native = model.get_booster().predict(
    xgb.DMatrix(X_test_prep, feature_names=feature_names), pred_contribs=True
)
native_bias = float(native[0, -1])
assert np.allclose(native[:, -1], native_bias, atol=1e-9)
assert abs(native_bias - base_margin) < 1e-6, (native_bias, base_margin)
native_margin = model.predict(X_test_prep, output_margin=True)
native_gap = float(np.max(np.abs(native.sum(axis=1) - native_margin)))
print(f"XGBoost native pred_contribs bias {native_bias:.9f} == SHAP expected "
      f"value (difference {abs(native_bias - base_margin):.2e})")
print(f"native leaf contributions vs predict(output_margin=True): max difference "
      f"{native_gap:.2e}")

global_importance = pd.DataFrame(
    {
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }
).sort_values("mean_abs_shap", ascending=False)
print("\nglobal top-5 features by mean |SHAP| on the test split:")
print(md(global_importance.head(5), floatfmt="{:.6f}"))

order = np.argsort(test_prob)
picks = {
    "highest risk": int(order[-1]),
    "median risk": int(order[len(order) // 2]),
    "lowest risk": int(order[0]),
}
checks = []
for label, row_index in picks.items():
    order_id = int(test["order_id"].iloc[row_index])
    contributions = pd.Series(shap_values[row_index], index=feature_names)
    raw_margin = float(model.predict(
        X_test_prep[row_index: row_index + 1], output_margin=True
    )[0])
    reconstructed = base_margin + float(contributions.sum())
    difference = abs(reconstructed - raw_margin)
    assert difference < 1e-4, (label, difference)
    checks.append(
        {
            "label": label,
            "order_id": order_id,
            "p_cancelled": float(test_prob[row_index]),
            "base_margin": base_margin,
            "sum_shap": float(contributions.sum()),
            "raw_margin": raw_margin,
            "difference": difference,
        }
    )
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    table = pd.DataFrame(
        {
            "feature": top.index[:5],
            "shap": top.to_numpy()[:5],
            "value": X_test_prep[row_index][
                [feature_names.index(name) for name in top.index[:5]]
            ],
        }
    )
    print(f"\n{label}: order {order_id}, p(cancelled) = {test_prob[row_index]:.6f}")
    print(md(table, floatfmt="{:.6f}"))
    print(f"  base {base_margin:.9f} + sum(SHAP) {contributions.sum():+.9f} "
          f"= {reconstructed:.9f} | raw margin {raw_margin:.9f} | "
          f"difference {difference:.2e} (< 1e-4)")
    up = [f"`{n}` ({v:+.3f})" for n, v in top.items() if v > 0][:2]
    down = [f"`{n}` ({v:+.3f})" for n, v in top.items() if v < 0][:2]
    parts = []
    if up:
        parts.append("raised by " + " and ".join(up))
    if down:
        parts.append("lowered by " + " and ".join(down))
    print(f"  plain language: order {order_id} scores {test_prob[row_index]:.3f}; "
          f"its raw risk margin is {'; '.join(parts)}.")

print("\nadditivity check for all three orders (base + sum(SHAP) = raw margin):")
print(md(pd.DataFrame(checks), floatfmt="{:.9f}"))

# --------------------------------------------------------------------------- #
heading("16. SAVED ARTEFACTS")

Path("models").mkdir(exist_ok=True)
model_path = Path("models/cancel_pipeline.joblib")
joblib.dump(chosen_pipe, model_path)
model_bytes = model_path.stat().st_size
assert model_bytes < 25 * 1024 * 1024, model_bytes
model_sha = sha256_file(model_path)
print(f"pipeline: {model_path} ({model_bytes} bytes = {model_bytes / 1024:.1f} KiB, "
      f"< 25 MB)")
print(f"SHA-256: {model_sha}")

reloaded = joblib.load(model_path)
reload_max_diff = float(np.max(np.abs(reloaded.predict_proba(X_test)[:, 1] - test_prob)))
assert reload_max_diff < 1e-12, reload_max_diff
print(f"reload check: max |p_reloaded - p_original| = {reload_max_diff:.2e} (< 1e-12)")

threshold_path = Path("models/cancel_threshold.json")
oof_payload = best.to_dict()
for key in ("tn", "fp", "fn", "tp"):
    oof_payload[key] = int(oof_payload[key])
oof_payload["threshold"] = float(oof_payload["threshold"])
payload = {
    "model": "xgboost_scale_pos_weight",
    "data_version": data_version,
    "costs_inr": {"fn": FN_COST, "fp": FP_COST},
    "criterion": "minimum (FN*120 + FP*15)/n on training OOF probabilities, "
                 "scaled to INR per 1000 orders",
    "threshold_grid": {"start": 0.05, "stop": 0.95, "step": 0.01},
    "chosen_threshold": chosen_threshold,
    "tie_break": "lowest threshold when several thresholds share the minimum cost",
    "oof_at_chosen": oof_payload,
    "test_at_chosen": test_at_chosen,
    "test_at_0_5": test_at_half,
    "test_roc_auc": test_auc,
    "test_pr_auc": test_ap,
    "xgboost_params": xgb_params,
    "pipeline_sha256": model_sha,
}
threshold_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"thresholds: {threshold_path} ({threshold_path.stat().st_size} bytes)")
print(f"chosen threshold stored: {chosen_threshold:.2f}")

print("\nDone. Part B Stage 2b complete (tasks 13-16).")
