"""
How much do scores depend on the 829 accounts with missing ERC20 data (all fraud)?

Repeats FedAvg and SCAFFOLD (100% participation) with leak-free handling of those
accounts. The mean-imputation results come from run_fl_benchmark.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import fl_core as fl
from run_fl_benchmark import RUNS

OUT = os.path.join(fl.HERE, "results", "missing_data_check")


def run_one(cfg):
    missing, feats, method, alpha, seed = cfg
    d = fl.make_splits(fl.load_raw(), feats, seed, missing)
    if method == "xgboost_centralized":
        m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9,
                          colsample_bytree=0.8, random_state=seed, n_jobs=1).fit(d["X_train"], d["y_train"])
        val, test = (m.predict_proba(d[k])[:, 1] for k in ("X_val", "X_test"))
    else:
        clients = fl.dirichlet_partition(d["y_train"], alpha, seed)
        w = fl.train_federated(d["X_train"], d["y_train"], clients, seed, method)
        val, test = fl.predict_logits(w, d["X_val"]), fl.predict_logits(w, d["X_test"])
    th = fl.best_threshold(d["y_val"], val)
    if method == "scaffold" and alpha == 0.01:
        np.savez_compressed(os.path.join(OUT, "weights", f"{missing}_{feats}_{seed}.npz"), *w, threshold=th)
    return dict(missing=missing, features=feats, method=method, alpha=alpha, seed=seed,
                **fl.evaluate(d["y_test"], test, th))


def main():
    os.makedirs(os.path.join(OUT, "weights"), exist_ok=True)
    df = fl.load_raw()
    gap = df[df["ERC20 total Ether sent contract"].isna()]
    print(f"accounts with missing ERC20 data: {len(gap)}, of which fraud: {int(gap.FLAG.sum())} "
          f"({gap.FLAG.sum() / df.FLAG.sum():.1%} of all fraud)")
    jobs = list(itertools.product(("zero", "drop"), ("core20", "all"), ("fedavg", "scaffold"),
                                  (1.0, 0.1, 0.01), range(5)))
    jobs += list(itertools.product(("mean", "zero", "drop"), ("core20", "all"), ("xgboost_centralized",),
                                   (0.0,), range(5)))
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(run_one, jobs))
    with open(RUNS) as f:
        rows += [dict(missing="mean", **{k: r[k] for k in ("features", "method", "alpha", "seed")}, **r["test"])
                 for r in map(json.loads, f) if r["participation"] == 1.0 and r["method"] != "fedprox"]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "runs.csv"), index=False)
    cols = ["fraud_f1", "fraud_precision", "fraud_recall", "weighted_f1", "accuracy", "roc_auc", "pr_auc"]
    agg = res.groupby(["features", "method", "alpha", "missing"])[cols].agg(["mean", "std"]) * 100
    lines = ["# Effect of missing ERC20 data", "",
             f"{len(gap)} accounts have no ERC20 data, and all of them are fraud "
             f"({gap.FLAG.sum() / df.FLAG.sum():.0%} of all fraud). Mean ± SD over 5 seeds, 100% participation.", "",
             "| Features | Method | α | Missing data | " + " | ".join(
                 ["Fraud F1", "Fraud precision", "Fraud recall", "Weighted F1", "Accuracy", "ROC-AUC", "PR-AUC"]) + " |",
             "|" + "---|" * 11]
    for key, row in agg.iterrows():
        f, m, a, miss = key
        lines.append(f"| {38 if f == 'all' else 20} | {m} | {a or '–'} | {miss} | " +
                     " | ".join(f"{row[(c, 'mean')]:.1f} ± {row[(c, 'std')]:.1f}" for c in cols) + " |")
    w = res[res.method.isin(["fedavg", "scaffold"])].pivot_table(
        index=["features", "alpha", "missing", "seed"], columns="method", values="fraud_f1") * 100
    lines += ["", "## SCAFFOLD minus FedAvg, paired by seed (fraud F1 points)", "",
              "| Features | α | Missing data | Mean difference | SCAFFOLD wins |", "|---|---|---|---|---|"]
    for (f, a, miss), g in (w.scaffold - w.fedavg).groupby(level=[0, 1, 2]):
        lines.append(f"| {38 if f == 'all' else 20} | {a} | {miss} | {g.mean():+.1f} | {(g > 0).sum()} of {len(g)} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
