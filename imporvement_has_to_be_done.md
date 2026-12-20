# Research Progress Report: Blockchain Fraud Detection via Interpretable Federated Learning

*Corrected December 2026. Earlier versions quoted the wrong paper baseline and several claims that the saved results do not support; see "What was corrected".*

## Summary

1. **The dataset has a leak.** 829 accounts have no ERC20 data, and all 829 are fraud (38% of all fraud). Filling the gaps with the column mean, as the paper does, gives those accounts a recognisable fingerprint and inflates every model's score.
2. **SCAFFOLD beats FedAvg under moderate and extreme label skew, with conditions.** With those accounts removed and 38 features, fraud F1 rises from 86.1 to 91.0 at α = 0.01 (better on 5 of 5 seeds). The gain mostly disappears with the original 20 features, or when the gaps are filled with zeros.
3. **FedProx gave no measurable benefit** over FedAvg (μ = 0.01 and 0.1 tested).

## Main results: fraud-class F1 (%)

38 features, 20 clients, 100% participation, 500 rounds, mean ± SD over 5 seeds.

| α | Missing ERC20 accounts | FedAvg | SCAFFOLD | SCAFFOLD wins |
| :--- | :--- | :--- | :--- | :--- |
| 0.01 | **removed** | 86.1 ± 1.3 | **91.0 ± 1.6** | 5 of 5 |
| 0.01 | filled with zero | 73.7 ± 10.5 | 74.3 ± 8.7 | 3 of 5 |
| 0.01 | filled with mean (leaky) | 93.2 ± 1.5 | 95.5 ± 0.3 | 5 of 5 |
| 0.1 | **removed** | 87.7 ± 2.8 | **91.4 ± 1.4** | 5 of 5 |
| 0.1 | filled with zero | 81.4 ± 8.6 | 82.4 ± 10.3 | 4 of 5 |
| 0.1 | filled with mean (leaky) | 93.7 ± 1.4 | 94.8 ± 0.8 | 5 of 5 |
| 1.0 | **removed** | 91.7 ± 1.0 | 91.8 ± 0.6 | 2 of 5 |
| 1.0 | filled with zero | 88.3 ± 1.0 | 88.2 ± 0.8 | 2 of 5 |
| 1.0 | filled with mean (leaky) | 94.2 ± 0.8 | 94.3 ± 0.7 | 3 of 5 |

With the original 20 features, SCAFFOLD's advantage at α = 0.01 is +0.4 points with the accounts removed (3 of 5 seeds) and −2.5 with zero filling (0 of 5).

## Comparison with the published paper (accuracy, %)

Only the mean-filled runs follow the paper's preprocessing, so only those are compared. Both sides probably benefit from the leak, and the paper's code and data split were not available.

| α | Paper, 2NN + SGD | SCAFFOLD, 38 features |
| :--- | :--- | :--- |
| 0.01 | 97.1 ± 0.6 | **98.0 ± 0.1** |
| 0.1 | **97.9** | 97.7 ± 0.4 |
| 1.0 | **98.4** | 97.5 ± 0.3 |

The paper's precision, recall and F1 appear to be class-weighted averages (its recall nearly always equals its accuracy). Do not compare them with fraud-class F1.

## What the model relies on (SHAP)

Computed on the final SCAFFOLD models trained without the 829 accounts:

1. **Unique Received From Addresses**: more distinct senders pushes towards fraud.
2. **Time Diff between first and last (Mins)**: a longer account history pushes towards normal.
3. **Avg min between received tnx**: longer gaps push towards normal.

These three rank in the top 6 for every seed. Lower ranks move a lot between seeds (mean rank correlation 0.67), so do not over-interpret them. The paper's top indicator, `ERC20 uniq rec token name`, ranks 11th here.

In the leaky models, `ERC20 total Ether sent contract` ranks 3rd although only 28 accounts have a nonzero value. Without the leak it ranks last of 38.

## Earlier single-seed runs

| Metric | Initial run | log1p + no BatchNorm |
| :--- | :--- | :--- |
| Centralized accuracy / fraud F1 | 83.85% / 70.39% | 94.41% / 88.22% |
| Federated accuracy / fraud F1 (α = 0.01) | 81.21% / 46.06% | 87.96% / 62.91% |
| Federated ROC-AUC (α = 0.01) | 0.7349 | 0.9779 |

These use mean filling and one seed. In this setup fraud F1 varies by about ±22 points between seeds. log1p and BatchNorm removal were changed together, so their separate effects are unknown.

## What was corrected

- The paper's α = 0.01 accuracy is **97.11%** (full participation) or 96.24% (partial), not 98.25%.
- "Client archetypes" (retail wallet, exchange, phishing cluster) were invented labels. The "mixed" exchange client was 100% fraud, and the SHAP values came from a centralized model. The finding is withdrawn.
- FedPer's 66.67% local F1 is an artifact: clients hold a single class, so local F1 is either 0 or 1. Its global model flags every account as fraud.
- "Attention + FedProx" has a ROC-AUC of 0.51, close to random. It was not stabilised in any useful sense.
- The 24%–77% attention oscillation was seen in this project's runs, not reported by the paper.

## Sources

- `paper coding/results/missing_data_check/summary.md`: leak analysis
- `paper coding/results/fl_benchmark/summary.md`: full FedAvg / FedProx / SCAFFOLD grid (mean-filled)
- `paper coding/results/explainability_scaffold/`: SHAP figures and values
