"""
SHAP for the final SCAFFOLD global models (alpha=0.01, 38 features, 100% participation).

Explains two sets of saved models:
  results/explainability_scaffold/           trained WITHOUT the 829 accounts that lack ERC20
                                             data (from run_missing_data_check.py) - use this
  results/explainability_scaffold/with_leak/ trained with mean imputation (run_fl_benchmark.py);
                                             kept as evidence that those models read missingness

Values are in log-odds of fraud. Every figure averages over all 5 seeds; the
per-account example comes from seed 0.

Why no per-client comparison: the Dirichlet split only skews LABELS, and at alpha=0.01 almost
every client holds one class. Differences between clients would just restate "normal vs
fraud", so that comparison is made directly on test accounts instead.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

import fl_core as fl
from run_fl_benchmark import OUT as BENCH
from run_missing_data_check import OUT as CHECK

OUT = os.path.join(fl.HERE, "results", "explainability_scaffold")
SEEDS, N_EXPLAIN, N_BACKGROUND, TOP = range(5), 300, 100, 12
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, MUTED = "#191919", "#666666"


def load_weights(seed, missing):
    z = np.load(os.path.join(CHECK, "weights", f"drop_all_{seed}.npz") if missing == "drop" else
                os.path.join(BENCH, "weights", f"all_scaffold_0.0_0.01_1.0_{seed}.npz"))
    return [z[f"arr_{i}"] for i in range(6)], float(z["threshold"])


def explain_seed(df, seed, missing):
    d = fl.make_splits(df, "all", seed, missing)
    w, th = load_weights(seed, missing)
    rng = np.random.RandomState(seed)
    predict = lambda X: fl.predict_logits(w, np.asarray(X, dtype=np.float32))

    bg = d["X_train"][rng.choice(len(d["X_train"]), N_BACKGROUND, replace=False)]
    idx = rng.choice(len(d["X_test"]), N_EXPLAIN, replace=False)
    X = d["X_test"][idx]
    explainer = shap.KernelExplainer(predict, bg)
    values = explainer.shap_values(X, nsamples=1000, silent=True)
    gap = np.abs(values.sum(1) + explainer.expected_value - predict(X)).max()

    # independent check: drop in PR-AUC when one feature is shuffled on the test set
    base = average_precision_score(d["y_test"], predict(d["X_test"]))
    drop = []
    for j in range(X.shape[1]):
        Xp = d["X_test"].copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        drop.append(base - average_precision_score(d["y_test"], predict(Xp)))
    return dict(d=d, w=w, th=th, predict=predict, idx=idx, X=X, y=d["y_test"][idx], values=values,
                base=float(explainer.expected_value), gap=float(gap), drop=np.array(drop))


def finish(out_dir, fig, ax_list, name, title, note):
    for ax in ax_list:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, note, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(out_dir, name), dpi=200, facecolor="white")
    plt.close(fig)


def run(missing, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = fl.load_raw()
    names = np.array([" ".join(c.split()) for c in fl.feature_columns(df, "all")])
    runs = []
    for s in SEEDS:
        runs.append(explain_seed(df, s, missing))
        print(f"seed {s}: SHAP additivity gap {runs[-1]['gap']:.1e}", flush=True)

    imp = np.array([np.abs(r["values"]).mean(0) for r in runs])           # seeds x features
    order = imp.mean(0).argsort()[::-1]
    top = order[:TOP]
    by_class = {c: np.array([np.abs(r["values"][r["y"] == c]).mean(0) for r in runs]) for c in (0, 1)}
    # sign of the link between feature value and its contribution
    direction = np.array([[spearmanr(r["X"][:, j], r["values"][:, j]).statistic for j in range(len(names))]
                          for r in runs])
    stability = [spearmanr(imp[a], imp[b]).statistic for a in SEEDS for b in SEEDS if a < b]
    drop = np.array([r["drop"] for r in runs]).mean(0)

    pos = np.arange(TOP)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(pos, imp.mean(0)[top], 0.62, color=BLUE)
    ax.errorbar(imp.mean(0)[top], pos, xerr=imp.std(0, ddof=1)[top], fmt="none", ecolor=INK, lw=1.2)
    ax.set_yticks(pos, names[top])
    ax.set_xlabel("Mean |SHAP value| (log-odds of fraud)", color=MUTED)
    finish(out_dir, fig, [ax], "shap_global_importance.png", "What the SCAFFOLD model relies on",
           f"Mean ± SD over 5 seeds, {N_EXPLAIN} test accounts each. α = 0.01, 38 features, "
           + ("accounts without ERC20 data removed." if missing == "drop" else "mean imputation (leaky)."))

    fig, ax = plt.subplots(figsize=(9, 6))
    rng = np.random.RandomState(0)
    V, X = np.vstack([r["values"] for r in runs]), np.vstack([r["X"] for r in runs])
    for p, j in zip(pos, top):
        rank = X[:, j].argsort().argsort() / len(X)
        sc = ax.scatter(V[:, j], p + rng.uniform(-0.3, 0.3, len(V)), c=rank, s=5, alpha=0.7, lw=0,
                        cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0e3d7e"]))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(pos, names[top])
    ax.set_xlabel("SHAP value (log-odds; right = towards fraud)", color=MUTED)
    cb = fig.colorbar(sc, ax=ax, ticks=[0.02, 0.98], pad=0.02, aspect=30)
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value (rank)", color=MUTED)
    cb.outline.set_visible(False)
    finish(out_dir, fig, [ax], "shap_beeswarm.png", "How feature values push predictions",
           f"{len(V)} test accounts pooled over 5 seeds.")

    fig, ax = plt.subplots(figsize=(9, 6.4))
    for c, off, col, lab in ((0, 0.2, BLUE, "Normal accounts"), (1, -0.2, ORANGE, "Fraud accounts")):
        ax.barh(pos + off, by_class[c].mean(0)[top], 0.36, color=col, label=lab)
        ax.errorbar(by_class[c].mean(0)[top], pos + off, xerr=by_class[c].std(0, ddof=1)[top],
                    fmt="none", ecolor=INK, lw=1)
    ax.set_yticks(pos, names[top])
    ax.set_xlabel("Mean |SHAP value| (log-odds of fraud)", color=MUTED)
    ax.legend(frameon=False, loc="lower right")
    finish(out_dir, fig, [ax], "shap_normal_vs_fraud.png", "Feature reliance: normal vs fraud accounts",
           "Mean ± SD over 5 seeds. Test accounts, grouped by true label.")

    # one correctly flagged fraud account: SHAP next to LIME
    r = runs[0]
    k = int(np.where((r["y"] == 1) & (r["predict"](r["X"]) >= r["th"]))[0][0])
    logit = float(r["predict"](r["X"][k:k + 1])[0])
    prob = lambda X: (lambda p: np.column_stack([1 - p, p]))(1 / (1 + np.exp(-r["predict"](X))))
    lime = LimeTabularExplainer(r["d"]["X_train"], feature_names=list(names), mode="classification",
                                random_state=0).explain_instance(r["X"][k], prob, num_features=8)
    local = np.abs(r["values"][k]).argsort()[::-1][:8]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panels = [("SHAP (log-odds)", names[local], r["values"][k][local]),
              ("LIME (probability weight)", *zip(*lime.as_list()))]
    for ax, (title, lab, val) in zip(axes, panels):
        p, val = np.arange(len(val))[::-1], np.array(val)
        ax.barh(p, val, 0.62, color=np.where(val > 0, RED, BLUE))
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(p, lab, fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    finish(out_dir, fig, axes, "local_explanation.png", "Why one fraud account was flagged",
           f"Seed 0, test row {int(r['idx'][k])}, fraud probability {1 / (1 + np.exp(-logit)):.1%}. "
           "Red pushes towards fraud, blue towards normal. LIME ranges are scaled feature values.")

    out = {
        "model": "SCAFFOLD, alpha=0.01, 38 features, 100% participation, 5 seeds",
        "missing_erc20_accounts": "removed" if missing == "drop" else "mean-imputed (leaky)",
        "units": "mean |SHAP| in log-odds",
        "max_additivity_gap": max(r["gap"] for r in runs),
        "rank_correlation_between_seeds": {"mean": float(np.mean(stability)), "min": float(np.min(stability))},
        "rank_correlation_with_permutation_importance": float(spearmanr(imp.mean(0), drop).statistic),
        "features": [{"feature": str(names[j]), "rank": i + 1, "mean_abs_shap": float(imp.mean(0)[j]),
                      "sd": float(imp.std(0, ddof=1)[j]),
                      "rank_per_seed": [int((row > row[j]).sum()) + 1 for row in imp],
                      "normal_accounts": float(by_class[0].mean(0)[j]),
                      "fraud_accounts": float(by_class[1].mean(0)[j]),
                      "value_vs_shap_spearman_per_seed": [round(float(v), 2) for v in direction[:, j]],
                      "pr_auc_drop_when_shuffled": float(drop[j])} for i, j in enumerate(order)]}
    with open(os.path.join(out_dir, "shap_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print({k: v for k, v in out.items() if k != "features"})
    for f in out["features"][:TOP]:
        print(f)


if __name__ == "__main__":
    run("drop", OUT)
    run("mean", os.path.join(OUT, "with_leak"))
