"""
Shared core for the federated benchmarks: data, partitioning, 2NN, training, metrics.

Methods: FedAvg, FedProx (proximal term mu) and SCAFFOLD (control variates,
Karimireddy et al., 2020, option II).

Evaluation protocol
- 20% stratified test split; 10% of the remainder is a server-side validation set.
- Thresholds and hyperparameters are chosen on validation data only.
- Imputation means and scaling are fitted on the pooled training split. A real
  deployment would need federated versions of these statistics.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(HERE, "..", "transaction_dataset.csv", "transaction_dataset.csv")
SUMMARY_JSON = os.path.join(HERE, "processed_data", "dataset_summary.json")
L2 = 1e-4


# ---------------------------------------------------------------- data
def load_raw():
    df = pd.read_csv(RAW_CSV)
    df.columns = df.columns.str.strip()
    return df


def feature_columns(df, feature_set):
    """'core20' = the project's 20 features; 'all' = every numeric column that varies."""
    if feature_set == "core20":
        with open(SUMMARY_JSON) as f:
            return json.load(f)["features"]
    if feature_set == "all":
        skip = {"FLAG", "Index", "Unnamed: 0"}
        return [c for c in df.select_dtypes("number").columns
                if c not in skip and df[c].var() > 0]
    raise ValueError(f"Unknown feature set: {feature_set}")


def make_splits(df, feature_set, seed, missing="mean"):
    """
    Return scaled train/val/test arrays plus a mask of test rows not seen in train/val.

    `missing` matters: 829 accounts have no ERC20 data and ALL of them are fraud.
      "mean" - the paper's choice; gives those accounts a recognisable fingerprint (leaky)
      "zero" - they look like any other account without ERC20 activity
      "drop" - they are removed from the data entirely
    """
    cols = feature_columns(df, feature_set)
    if missing == "drop":
        df = df.dropna(subset=df.select_dtypes("number").columns)
    X, y = df[cols].values.astype(float), df["FLAG"].values
    rest, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
    tr, va = train_test_split(rest, test_size=0.1, random_state=seed, stratify=y[rest])

    if missing not in ("mean", "zero", "drop"):
        raise ValueError(f"Unknown missing-data strategy: {missing}")
    X = np.where(np.isnan(X), 0.0 if missing == "zero" else np.nanmean(X[tr], axis=0), X)
    X = np.sign(X) * np.log1p(np.abs(X))  # signed log also handles negative balances
    X = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)

    seen = {row.tobytes() for row in X[rest]}
    unique_test = np.array([row.tobytes() not in seen for row in X[te]])
    return {"features": cols, "X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va],
            "X_test": X[te], "y_test": y[te], "unique_test": unique_test}


def dirichlet_partition(y, alpha, seed, num_clients=20):
    """Class-wise Dirichlet label skew. Clients may be empty at very small alpha."""
    rng = np.random.RandomState(seed)
    clients = [[] for _ in range(num_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        cuts = (np.cumsum(rng.dirichlet([alpha] * num_clients)) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            clients[k].extend(part.tolist())
    return [np.array(c, dtype=int) for c in clients]


# ---------------------------------------------------------------- model
def init_weights(in_dim, seed, h1=64, h2=32):
    rng = np.random.RandomState(seed)
    w = []
    for a, b in ((in_dim, h1), (h1, h2), (h2, 1)):
        w += [(rng.randn(a, b) * np.sqrt(2.0 / a)).astype(np.float32), np.zeros(b, np.float32)]
    return w


def forward(w, X):
    a1 = np.maximum(0, X @ w[0] + w[1])
    a2 = np.maximum(0, a1 @ w[2] + w[3])
    return a1, a2, (a2 @ w[4] + w[5]).ravel()


def predict_logits(w, X):
    return forward(w, X)[2]


def gradients(w, X, y, class_weights, clip=1.0):
    """Gradient of class-weighted BCE + L2, with per-matrix norm clipping."""
    a1, a2, z = forward(w, X)
    p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    sw = np.where(y == 1, class_weights[1], class_weights[0])
    d3 = (sw * (p - y) / len(y)).astype(w[0].dtype)[:, None]
    d2 = (d3 @ w[4].T) * (a2 > 0)
    d1 = (d2 @ w[2].T) * (a1 > 0)
    g = [X.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ d3, d3.sum(0)]
    for j in (0, 2, 4):
        g[j] = g[j] + L2 * w[j]
        norm = np.linalg.norm(g[j])
        if clip and norm > clip:
            g[j] = g[j] / norm * clip
    return g


# ---------------------------------------------------------------- federated training
def train_federated(X, y, clients, seed, method="fedavg", mu=0.0, participation=1.0,
                    rounds=500, lr=0.01, batch_size=64, local_epochs=2, callback=None):
    """
    Returns the final global weights. `callback(round, weights)` runs after each round.

    Participation is drawn from all clients, including empty ones, which send nothing.
    """
    if method not in ("fedavg", "fedprox", "scaffold"):
        raise ValueError(f"Unknown method: {method}")
    rng = np.random.RandomState(seed)
    select_rng = np.random.RandomState(seed + 10_000)
    K, N = len(clients), sum(len(c) for c in clients)
    w = init_weights(X.shape[1], seed)
    class_weights = (N / 2 / (y == 0).sum(), N / 2 / (y == 1).sum())
    c_global = [np.zeros_like(v) for v in w]
    c_local = [[np.zeros_like(v) for v in w] for _ in clients]

    for rnd in range(1, rounds + 1):
        if participation >= 1:
            chosen = range(K)
        else:
            chosen = np.sort(select_rng.choice(K, max(1, round(participation * K)), replace=False))
        chosen = [k for k in chosen if len(clients[k])]
        n_round = sum(len(clients[k]) for k in chosen)

        if chosen:
            w_new = [np.zeros_like(v) for v in w]
            c_delta = [np.zeros_like(v) for v in w]
            for k in chosen:
                idx, local, steps = clients[k], [v.copy() for v in w], 0
                for _ in range(local_epochs):
                    order = rng.permutation(idx)
                    for s in range(0, len(order), batch_size):
                        b = order[s:s + batch_size]
                        g = gradients(local, X[b], y[b], class_weights)
                        steps += 1
                        for j in range(len(w)):
                            if method == "fedprox":
                                g[j] = g[j] + mu * (local[j] - w[j])
                            elif method == "scaffold":
                                g[j] = g[j] - c_local[k][j] + c_global[j]
                            local[j] -= lr * g[j]
                for j in range(len(w)):
                    w_new[j] += len(idx) / n_round * local[j]
                    if method == "scaffold":
                        c_new = c_local[k][j] - c_global[j] + (w[j] - local[j]) / (steps * lr)
                        # weight by share of ALL data, so c_global stays the mean of c_local
                        c_delta[j] += len(idx) / N * (c_new - c_local[k][j])
                        c_local[k][j] = c_new
            w = w_new
            if method == "scaffold":
                c_global = [a + b for a, b in zip(c_global, c_delta)]
        if callback:
            callback(rnd, w)
    return w


# ---------------------------------------------------------------- metrics
def best_threshold(y, scores):
    """Threshold maximising fraud-class F1. Call on validation data only."""
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[min(int(f1.argmax()), len(t) - 1)])


def evaluate(y, scores, threshold):
    """Fraud-class AND weighted metrics; the published paper appears to use weighted ones."""
    pred = scores >= threshold
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "fraud_precision": float(precision_score(y, pred, zero_division=0)),
        "fraud_recall": float(recall_score(y, pred, zero_division=0)),
        "fraud_f1": float(f1_score(y, pred, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
    }
