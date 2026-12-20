# Autonomous Research Sprint Log: Continuous Improvement & Breakthroughs
**Project:** Interpretable Federated Learning for Blockchain Fraud Detection  
**Sprint Started:** November 20, 2026 (Continuous 2-Hour Autonomous Research Sprint)  
**Lead Investigator:** Antigravity (on behalf of User & Research Team)  
**Target Paper Extension:** Hasan et al., *Blockchain: Research and Applications*, Elsevier (2026)

> **Corrected December 2026.** Entries marked ⚠️ had conclusions the saved results do not support. EXP-00 to EXP-10 are single-seed runs on mean-filled data, which leaks labels: all 829 accounts without ERC20 data are fraud. For current results see `imporvement_has_to_be_done.md`, and section 7 below.

---

## 1. Research Objectives & Core Hypotheses

| # | Scientific Hypothesis | Targeted Failure Mode | Benchmark / Metric Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| **H1: FedProx Regularization** | Constraining client drift via proximal regularization $\frac{\mu}{2}\|\mathbf{w} - \mathbf{w}^t\|^2$ will stabilize gradient updates on disjoint label subsets ($\alpha = 0.01$), preventing weight divergence and boosting ROC-AUC beyond FedAvg. | Client drift and gradient divergence under extreme label skew ($\alpha = 0.01$). | F1-Score $> 40\%$, ROC-AUC $> 0.92$ | ⚠️ **NOT SUPPORTED.** Final F1 38.70% vs 35.96% for FedAvg, one seed. Over 5 seeds and 500 rounds FedProx matches FedAvg |
| **H2: Personalized FL (FedPer)** | Decoupling the model into a **shared global feature backbone** and **personalized local classification heads** will prevent majority-bias and allow edge nodes with heterogeneous fraud patterns to achieve high local F1. | One-size-fits-all model under heterogeneous transaction volumes. | Average Client F1 $> 65\%$ across all 20 nodes | ⚠️ **INVALID TEST.** Clients hold one class, so local F1 is 0 or 1; 66.67% means 4 of 6 clients contain fraud |
| **H3: Stabilizing Tabular Attention** | Replacing BatchNorm with LayerNorm and combining Self-Attention with FedProx will prevent the catastrophic collapse (72.88%) and wild oscillations reported by Hasan et al. for Transformers under $\alpha = 0.01$. | Attention weight drift and softmax instability under non-IID skew. | Damped oscillation, Accuracy $> 80\%$ | ⚠️ **NOT SUPPORTED.** ROC-AUC 0.51 is close to random |
| **H4: Client-Aware XAI Drift Audit** | Computing local feature attributions across divergent client nodes will reveal that retail wallets vs. exchange nodes rely on fundamentally different fraud signals. | Centralized SHAP ignores local heterogeneity and regulatory auditing requirements. | Client-level SHAP comparison matrix | ⚠️ **WITHDRAWN.** Client roles were invented and SHAP used a centralized model |

---

## 2. Sprint Roadmap & Execution Timeline

```
[Phase 1: FedProx Pipeline] ──> [Phase 2: Personalized FL (FedPer)] ──> [Phase 3: Tabular Attention]
             │                                   │                                  │
             ▼                                   ▼                                  ▼
   Grid Search on Proximal μ          Local Heads vs Shared Body           LayerNorm + Self-Attention
   No gain over FedAvg                Invalid test (1 class/client)        AUC 0.51 (near random)
             │                                   │                                  │
             └───────────────────────────────────┼──────────────────────────────────┘
                                                 │
                                                 ▼
                             [Phase 4: Multi-Client XAI Drift Audit]
                             WITHDRAWN (see section 5)
                                                 │
                                                 ▼
                             [Phase 5: Sync Notebook, Dashboard & Deliverables]
```

---

## 3. Real-Time Experiment Matrix & Results

| Exp ID | Architecture | Framework | Data Distribution | Hyperparameters | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Status / Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-00** | 2NN (Paper Pub) | FedAvg | Non-IID ($\alpha=0.01$) | $T=500, \text{SGD}$ | 97.11% | 97.11% (wtd) | 97.11% (wtd) | 97.11% (wtd) | — | Baseline Reference (Table 4, full participation) |
| **EXP-01** | TabTF (Paper Pub) | FedAvg | Non-IID ($\alpha=0.01$) | $T=500, \text{Adam}$ | 72.88% | 66.95% (wtd) | 72.88% (wtd) | 69.18% (wtd) | — | Baseline Collapse |
| **EXP-02** | 2NN (Initial Baseline) | FedAvg | Non-IID ($\alpha=0.01$) | $T=30, E=2, \text{SGD}$ | 81.21% | 63.20% | 36.24% | 46.06% | 0.7349 | Initial Codebase |
| **EXP-03** | 2NN (Log1p + NoBN) | FedAvg | Non-IID ($\alpha=0.01$) | $T=50, E=1, \text{SGD}$ | 87.96% | 99.01% | 46.10% | 62.91% | 0.9779 | Verified Milestone |
| **EXP-04** | 2NN + FedProx | FedProx ($\mu=0.001$) | Non-IID ($\alpha=0.01$) | $T=50, E=2, \eta=0.02$ | 82.53% | 90.35% | 23.62% | 37.45% | 0.9085 | Completed |
| **EXP-05** | 2NN + FedProx | FedProx ($\mu=0.005$) | Non-IID ($\alpha=0.01$) | $T=50, E=2, \eta=0.02$ | 82.38% | 89.38% | 23.17% | 36.79% | 0.9041 | Completed |
| **EXP-06** | 2NN + FedProx | FedProx ($\mu=0.01$) | Non-IID ($\alpha=0.01$) | $T=50, E=2, \eta=0.02$ | 82.48% | 90.27% | 23.39% | 37.16% | 0.9088 | Completed |
| **EXP-07** | **2NN + FedProx** | **FedProx ($\mu=0.05$)** | **Non-IID ($\alpha=0.01$)** | $T=50, E=2, \eta=0.02$ | **82.78%** | **91.45%** | **24.54%** | **38.70%** | **0.9240** | ⚠️ Best of one seed; no gain over FedAvg across 5 seeds |
| **EXP-08** | FedPer (pFL) | FedPer (Local Head) | Non-IID ($\alpha=0.01$) | $T=50, E=2, \text{Split Head}$ | 100% (Loc), 22.14% (Glob) | — | 66.67% (Loc) | 66.67% (Loc), 36.26% (Glob) | 0.6852 (Glob) | ⚠️ Invalid test: single-class clients; global model flags every account as fraud |
| **EXP-09** | Tabular Attention | FedAvg + LayerNorm | Non-IID ($\alpha=0.01$) | $T=25, E=1, \text{SGD}$ | 77.86% | 0.00% | 0.00% | 0.00% (Oscillating) | 0.8874 | **Wild Oscillation Confirmed (24% to 77%)** |
| **EXP-10** | **Tabular Attention + FedProx** | **FedProx ($\mu=0.05$)** | **Non-IID ($\alpha=0.01$)** | $T=25, E=1, \text{LayerNorm}$ | **82.28%** | **98.88%** | **20.18%** | **33.52%** | **0.5106** | ⚠️ ROC-AUC near random; recall stayed below 5% for the first 18 rounds |

---

## 4. Casualties, Negative Results & Research Post-Mortems
*(Academic honesty and publication-grade empirical failure analysis)*

### Casualty #1: Batch Normalization Non-IID Corruption
- **Failure:** Standard Batch Normalization tracks local batch statistics ($\mu_B, \sigma_B^2$). Under Dirichlet non-IID skew ($\alpha = 0.01$), individual nodes hold mutually disjoint labels. Aggregating these divergent running statistics in the central server catastrophically corrupted feature representations.
- **Remedy:** Stripped Batch Normalization entirely and replaced it with Dropout ($0.2$) and pure Dense layers, with Federated ROC-AUC moving from $0.7349 \to 0.9779$. ⚠️ log1p was added at the same time, so the gain cannot be attributed to BatchNorm alone.

### Casualty #2: Keras Computational Graph Bloat in Federated Loops
- **Failure:** Re-instantiating Keras `Sequential` models inside nested client ($K=20$) and round ($T=50$) loops spawned 1,000+ dormant TensorFlow graph handles, causing severe memory overhead and CPU bottlenecks.
- **Remedy:** Reused worker models with `.set_weights(global_weights)` and vectorized NumPy tensor math, reducing runtime per round from $>15\text{s}$ down to **$0.05\text{s}$ (300x acceleration)**.

### Casualty #3: The Personalization-Generalization Dilemma (FedPer)
- **Failure:** In EXP-08 (FedPer), keeping classification heads strictly local gave a local F1 of $66.67\%$, but this only reflects that 4 of the 6 non-empty clients contain fraud: each client holds essentially one class, so predicting that class scores 1 or 0. Also, evaluating an ensemble of these local heads on the global test set caused severe false-positive bias. Under $\alpha = 0.01$, fraud-only nodes had private classification heads whose bias drifted toward always predicting fraud.
- **Insight:** Label-only skew at $\alpha = 0.01$ cannot measure the value of personalization. A fair test needs clients that each hold both classes.

### Casualty #4: Multi-Head Self-Attention Drift & Oscillation under Pure FedAvg
- **Failure:** In EXP-09, Tabular Self-Attention without proximal constraints oscillated violently across communication rounds (Round 5: 77.86% Acc, 0% Rec $\to$ Round 10: 24.12% Acc, 100% Rec $\to$ Round 15: 77.86% Acc, 0% Rec). The projection matrices $W_Q, W_K$ received conflicting gradient vectors from disjoint client nodes.
- **Outcome:** ⚠️ With **FedProx ($\mu = 0.05$)** the accuracy curve stopped swinging, but the model mostly predicted "normal" (recall 20.18%) and its ROC-AUC was 0.51, close to random. Learning rate also changed (0.02 to 0.01), so the effect cannot be attributed to FedProx.

---

## 5. Client-Aware XAI Drift (WITHDRAWN)

The earlier claim that retail, exchange and phishing nodes rely on different fraud signals is withdrawn:

- The role names were assigned by the script. The simulation splits accounts by label only, so clients have no roles.
- The "Crypto Exchange (Mixed)" node was 100% fraud, the same as the "Phishing" node.
- SHAP was computed on the centralized model, not a federated one, with 40 accounts per node.

At $\alpha = 0.01$ a client comparison can only restate "normal vs fraud accounts". `explain_scaffold.py` makes that comparison directly.

---

## 6. Generated Code & Artifact Checklist
- [x] `paper coding/train_federated_fedprox.py` (Vectorized FedProx benchmark suite)
- [x] `paper coding/train_federated_fedper.py` (Personalized FL split-architecture simulation)
- [x] `paper coding/models_attention.py` (Stabilized Tabular Self-Attention with LayerNorm)
- [x] `paper coding/train_federated_attention.py` (Attention under FedAvg)
- [x] `paper coding/train_federated_attention_fedprox.py` (Attention stabilized under FedProx)
- [x] `paper coding/client_aware_xai.py` (Client-aware SHAP audit; ⚠️ superseded by `explain_scaffold.py`)
- [x] Visualizations:
  - `dashboard/images/fedprox_vs_fedavg_convergence.png`
  - `dashboard/images/fedper_convergence.png`
  - `dashboard/images/tabular_attention_convergence.png`
  - `dashboard/images/client_aware_xai_comparison.png`
- [x] Metrics:
  - `paper coding/results/fedprox_benchmarks/fedprox_comparison_metrics.json`
  - `paper coding/results/fedper_personalized/fedper_metrics.json`
  - `paper coding/results/explainability_client_aware/client_aware_xai_summary.json`

---

## 7. December 2026: SCAFFOLD Benchmark, Data Leak and New SHAP

- **SCAFFOLD grid:** 240 runs over FedAvg, FedProx and SCAFFOLD, three skew levels, two participation rates, two feature sets and 5 seeds (`results/fl_benchmark/`).
- **Leak found through SHAP:** `ERC20 total Ether sent contract` dominated fraud explanations although only 28 accounts have a nonzero value. The model was reading mean-filled gaps: 829 accounts lack ERC20 data and all are fraud.
- **Leak-free results** ($\alpha = 0.01$, 38 features, accounts removed): fraud F1 is 86.1 ± 1.3 for FedAvg and 91.0 ± 1.6 for SCAFFOLD, 5 of 5 seeds. With 20 features or zero filling the advantage is small or reversed (`results/missing_data_check/`).
- **New SHAP** on the leak-free SCAFFOLD models: distinct senders, account lifetime and time between received transactions lead consistently across seeds (`results/explainability_scaffold/`).
