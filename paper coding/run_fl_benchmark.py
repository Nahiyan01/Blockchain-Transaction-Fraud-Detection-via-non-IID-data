"""
FedAvg vs FedProx vs SCAFFOLD across label skew, participation and feature sets.

    python run_fl_benchmark.py              # full grid (resumes if interrupted)
    python run_fl_benchmark.py --workers 4

Writes results/fl_benchmark/runs.jsonl (one line per run) and final weights per run.
Then run summarize_fl_benchmark.py for tables and plots.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is across runs

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import fl_core as fl

OUT = os.path.join(fl.HERE, "results", "fl_benchmark")
RUNS = os.path.join(OUT, "runs.jsonl")
METHODS = [("fedavg", 0.0), ("fedprox", 0.01), ("fedprox", 0.1), ("scaffold", 0.0)]
EVAL_EVERY = 10


def run_one(cfg):
    start = time.time()
    d = fl.make_splits(fl.load_raw(), cfg["features"], cfg["seed"])
    clients = fl.dirichlet_partition(d["y_train"], cfg["alpha"], cfg["seed"])
    history = []

    def track(rnd, w):
        if rnd % EVAL_EVERY == 0:
            s = fl.predict_logits(w, d["X_test"])
            history.append([rnd, fl.evaluate(d["y_test"], s, 0.0)["fraud_f1"]])

    w = fl.train_federated(d["X_train"], d["y_train"], clients, cfg["seed"], cfg["method"],
                           cfg["mu"], cfg["participation"], cfg["rounds"], callback=track)
    val, test = fl.predict_logits(w, d["X_val"]), fl.predict_logits(w, d["X_test"])
    th, uniq = fl.best_threshold(d["y_val"], val), d["unique_test"]
    name = "_".join(str(cfg[k]) for k in ("features", "method", "mu", "alpha", "participation", "seed"))
    np.savez_compressed(os.path.join(OUT, "weights", name + ".npz"), *w, threshold=th)
    return {**cfg,
            "client_class_counts": [[int((d["y_train"][c] == v).sum()) for v in (0, 1)]
                                    for c in clients if len(c)],
            "threshold_logit": th,
            "val_pr_auc": fl.evaluate(d["y_val"], val, th)["pr_auc"],
            "test_default_threshold": fl.evaluate(d["y_test"], test, 0.0),
            "test": fl.evaluate(d["y_test"], test, th),
            "test_no_duplicates": fl.evaluate(d["y_test"][uniq], test[uniq], th),
            "fraud_f1_by_round": history, "seconds": round(time.time() - start, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "weights"), exist_ok=True)

    keys = ("features", "method", "mu", "alpha", "participation", "seed", "rounds")
    grid = [dict(zip(keys, (f, m, mu, a, p, s, args.rounds)))
            for f, (m, mu), a, p, s in itertools.product(
                ("core20", "all"), METHODS, (1.0, 0.1, 0.01), (1.0, 0.5), range(args.seeds))]
    done = set()
    if os.path.exists(RUNS):
        with open(RUNS) as f:
            done = {tuple(r[k] for k in keys) for r in map(json.loads, f)}
    todo = [c for c in grid if tuple(c[k] for k in keys) not in done]
    print(f"{len(todo)} of {len(grid)} runs to do, {args.workers} workers", flush=True)

    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool, open(RUNS, "a") as out:
        for n, fut in enumerate(as_completed([pool.submit(run_one, c) for c in todo]), 1):
            out.write(json.dumps(fut.result()) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} done, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
