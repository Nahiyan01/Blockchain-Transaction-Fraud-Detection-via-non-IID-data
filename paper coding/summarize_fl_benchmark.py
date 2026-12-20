"""Turn results/fl_benchmark/runs.jsonl into summary.csv, summary.md and two figures."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_fl_benchmark import OUT, RUNS

SETTING = ["features", "alpha", "participation"]
LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD"}
COLOR = {"fedavg": "#257de0", "fedprox": "#f47230", "scaffold": "#00b894"}
FEATURES = {"core20": "20 features", "all": "38 features"}
# 2NN-SGD accuracy (%) from Hasan et al. (2026), Tables 2-4
PAPER = {(1.0, 1.0): 98.37, (0.1, 1.0): 97.87, (0.01, 1.0): 97.11,
         (1.0, 0.5): 98.58, (0.1, 0.5): 98.42, (0.01, 0.5): 96.24}
INK, MUTED = "#191919", "#666666"


def load():
    with open(RUNS) as f:
        runs = [json.loads(line) for line in f]
    df = pd.DataFrame([{**{k: r[k] for k in SETTING + ["method", "mu", "seed", "val_pr_auc"]},
                        **r["test"], "fraud_f1_nodup": r["test_no_duplicates"]["fraud_f1"],
                        "accuracy_nodup": r["test_no_duplicates"]["accuracy"],
                        "fraud_f1_default_threshold": r["test_default_threshold"]["fraud_f1"],
                        "curve": r["fraud_f1_by_round"]} for r in runs])
    # choose FedProx mu per setting by mean VALIDATION PR-AUC
    val = df[df.method == "fedprox"].groupby(SETTING + ["mu"]).val_pr_auc.mean().reset_index()
    best = val.loc[val.groupby(SETTING).val_pr_auc.idxmax(), SETTING + ["mu"]]
    prox = df[df.method == "fedprox"].merge(best, on=SETTING + ["mu"])
    return pd.concat([df[df.method != "fedprox"], prox], ignore_index=True)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name, title, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, note, fontsize=8.5, color=MUTED)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(OUT, name), dpi=300)
    plt.close(fig)


def plot_summary(df):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
    for ax, (feat, part) in zip(axes.flat, [(f, p) for f in FEATURES for p in (1.0, 0.5)]):
        for i, m in enumerate(LABEL):
            g = df[(df.features == feat) & (df.participation == part) & (df.method == m)]
            s = g.groupby("alpha").fraud_f1.agg(["mean", "std"]).loc[[1.0, 0.1, 0.01]] * 100
            ax.errorbar(np.arange(3) + (i - 1) * 0.2, s["mean"], s["std"], fmt="o", ms=8, lw=2,
                        color=COLOR[m], label=LABEL[m])
        ax.set_xticks(range(3), ["α = 1.0", "α = 0.1", "α = 0.01"])
        ax.set_title(f"{FEATURES[feat]}, {part:.0%} participation", loc="left", fontsize=10, color=INK)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraud-class F1 (%)", color=MUTED)
    save(fig, "fraud_f1_by_skew.png", "Fraud F1 by label skew",
         "Mean ± SD, 5 seeds, 500 rounds. Lower α = stronger label skew.")


def plot_convergence(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, part in zip(axes, (1.0, 0.5)):
        for m in LABEL:
            g = df[(df.features == "all") & (df.alpha == 0.01) & (df.participation == part) & (df.method == m)]
            c = np.array(g.curve.tolist())
            x, v = c[0, :, 0], c[:, :, 1] * 100
            ax.plot(x, v.mean(0), color=COLOR[m], lw=2, label=LABEL[m],
                    ls=(0, (3, 3)) if m == "fedprox" else "-")  # dashed: overlaps FedAvg
            ax.fill_between(x, v.min(0), v.max(0), color=COLOR[m], alpha=0.12, lw=0)
        ax.set_title(f"{part:.0%} participation", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Communication round", color=MUTED)
        style(ax)
    axes[0].set_ylabel("Fraud-class F1 (%)", color=MUTED)
    save(fig, "convergence_alpha_0.01.png", "Convergence at α = 0.01 (38 features)",
         "Mean and min–max range over 5 seeds, default 0.5 threshold, test set.")


def main():
    df = load()
    metrics = ["fraud_f1", "fraud_f1_default_threshold", "fraud_precision", "fraud_recall", "weighted_f1",
               "accuracy", "roc_auc", "pr_auc", "fraud_f1_nodup", "accuracy_nodup"]
    agg = df.groupby(SETTING + ["method", "mu"])[metrics].agg(["mean", "std"])
    n_seeds = df.groupby(SETTING + ["method"]).seed.nunique()
    assert n_seeds.nunique() == 1, "incomplete grid: some settings have missing seeds"
    flat = agg.copy()
    flat.columns = ["_".join(c) for c in flat.columns]
    flat.reset_index().to_csv(os.path.join(OUT, "summary.csv"), index=False)

    def pm(row, k):
        return f"{row[(k, 'mean')] * 100:.1f} ± {row[(k, 'std')] * 100:.1f}"

    lines = ["# Federated benchmark: FedAvg vs FedProx vs SCAFFOLD", "",
             f"Mean ± SD over {n_seeds.iloc[0]} seeds (split, partition and initialisation all vary). "
             "20 clients, 500 rounds, lr 0.01, batch 64, 2 local epochs. Thresholds and the FedProx μ "
             "are selected on validation data. 'No-dup' drops test rows that also occur in training.", "",
             "The paper column is its reported 2NN-SGD accuracy; its data split and code were not "
             "available, so that comparison is indirect.", "",
             "**Data leak:** these runs fill missing values with the mean, as the paper does. All 829 accounts "
             "without ERC20 data are fraud, so the scores are inflated. See ../missing_data_check/summary.md.", ""]
    for feat in ("core20", "all"):
        for part in (1.0, 0.5):
            lines += [f"## {FEATURES[feat]}, {part:.0%} participation", "",
                      "| α | Method | Fraud F1 | Fraud F1 (no-dup) | Weighted F1 | Accuracy | Paper accuracy | ROC-AUC | PR-AUC |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for a in (1.0, 0.1, 0.01):
                for (m, mu), row in agg.loc[(feat, a, part)].iterrows():
                    name = LABEL[m] + (f" (μ={mu})" if m == "fedprox" else "")
                    lines.append(f"| {a} | {name} | " + " | ".join(
                        [pm(row, k) for k in ("fraud_f1", "fraud_f1_nodup", "weighted_f1", "accuracy")]
                        + [f"{PAPER[(a, part)]:.1f}"] + [pm(row, k) for k in ("roc_auc", "pr_auc")]) + " |")
            lines.append("")
    lines += ["## SCAFFOLD minus FedAvg, paired by seed (fraud F1 points)", "",
              "| Features | α | Participation | Mean difference | Seeds where SCAFFOLD wins |", "|---|---|---|---|---|"]
    wide = df.pivot_table(index=SETTING + ["seed"], columns="method", values="fraud_f1") * 100
    for (f, a, p), g in (wide.scaffold - wide.fedavg).groupby(level=SETTING):
        lines.append(f"| {FEATURES[f]} | {a} | {p:.0%} | {g.mean():+.1f} | {(g > 0).sum()} of {len(g)} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    plot_summary(df)
    plot_convergence(df)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
