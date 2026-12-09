# Representation Learning for Tabular Data

A reproducible research benchmark comparing **Classical Machine Learning**, **Modern Tabular Deep Learning**, and **Tabular Foundation Models** across regression and classification tasks from `inria-soda/tabular-benchmark`.

---

## 1. Benchmarks & Protocol

| Task | Dataset (`inria-soda/tabular-benchmark`) | Target | Split (`random_state=42`) | Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Regression** | `reg_num_house_sales` | `price` (log USD) | 70% / 15% / 15% | RMSE (log & USD), MAE, $R^2$ |
| **Classification** | `clf_cat_default-of-credit-card-clients` | `y` (50/50 balanced) | 70% / 15% / 15% (stratified) | ROC-AUC, PR-AUC, F1, Brier, ECE |

**Methodological Guarantees:**
- **Zero Data Leakage:** All preprocessing pipelines (`linear`, `tree`, `scarf`, `neural_quantile`, `tabicl`) are fit exclusively on `train`; early stopping, Optuna HPO, and classification threshold tuning use `val` only; `test` is evaluated once on frozen configurations.
- **Feature Configurations:** `F0` (original features, primary benchmark) and `F1` (domain-engineered features, ablation).
- **Statistical Rigor:** 95% non-parametric bootstrap CIs (1,000 resamples), paired bootstrap & Wilcoxon signed-rank tests with Holm–Bonferroni correction, Cohen's $d$ effect sizes, multi-seed stability, and controlled robustness studies (label efficiency, missingness, numerical noise, spatial OOD holdout).

---

## 2. Models Evaluated

- **Classical & Supervised Baselines:** Ridge / Logistic Regression, Random Forest, XGBoost, CatBoost, Supervised Tabular MLP.
- **Modern Tabular Deep Learning:**
  - **TabR (ICLR 2024):** Periodic numerical embeddings + exact negative squared-$L_2$ nearest-neighbor retrieval over a training-only candidate bank (self-masked during training).
  - **TabM (ICLR 2025):** Parameter-efficient BatchEnsemble ($k=32$) with `PiecewiseLinearEmbeddings` (bins fit on `train`) and independent per-member training losses.
- **Tabular Foundation Model:**
  - **TabICLv2 (2026):** Pretrained in-context learning transformer (`tabicl` v2 checkpoints), evaluated zero-shot without gradient retraining.

---

## 3. Key Final Test Results (`F0`)

### Regression (`reg_num_house_sales`)

| Model | RMSE (log) [95% CI] | $R^2$ | Price MAE ($) | Fit (s) |
| :--- | :---: | :---: | :---: | :---: |
| **TabM** | **0.1674** `[0.1603, 0.1743]` | **0.9027** | 68,811 | 36.10 |
| **TabICLv2** | 0.1680 `[0.1602, 0.1758]` | 0.9021 | **68,174** | 0.73 |
| **CatBoost** | 0.1692 `[0.1618, 0.1760]` | 0.9006 | 69,580 | 7.89 |
| **TabR** | 0.1702 `[0.1626, 0.1775]` | 0.8995 | 70,363 | 29.90 |
| **XGBoost** | 0.1719 `[0.1647, 0.1791]` | 0.8974 | 71,351 | 1.94 |
| **Random Forest** | 0.1855 `[0.1777, 0.1932]` | 0.8805 | 77,443 | 28.26 |
| **MLP** | 0.2046 `[0.1977, 0.2117]` | 0.8546 | 90,328 | 29.84 |
| **Ridge** | 0.2787 `[0.2699, 0.2876]` | 0.7303 | 125,813 | 0.004 |

### Classification (`clf_cat_default-of-credit-card-clients`)

| Model | ROC-AUC [95% CI] | PR-AUC | F1 | Brier | Fit (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TabICLv2** | **0.7801** `[0.7591, 0.7995]` | 0.7849 | 0.7261 | 0.1945 | 0.71 |
| **TabM** | 0.7789 `[0.7589, 0.7994]` | 0.7819 | **0.7263** | **0.1909** | 10.19 |
| **TabR** | 0.7787 `[0.7575, 0.7993]` | 0.7839 | 0.7217 | 0.1916 | 30.83 |
| **XGBoost** | 0.7780 `[0.7579, 0.7975]` | 0.7792 | 0.7193 | **0.1909** | 0.53 |
| **CatBoost** | 0.7754 `[0.7543, 0.7949]` | **0.7855** | 0.7087 | 0.1920 | 1.95 |
| **MLP** | 0.7722 `[0.7518, 0.7924]` | 0.7637 | 0.7122 | 0.1935 | 2.69 |
| **Logistic Reg.** | 0.7645 `[0.7431, 0.7855]` | 0.7777 | 0.7056 | 0.1954 | 1.14 |
| **Random Forest** | 0.7632 `[0.7422, 0.7841]` | 0.7522 | 0.7092 | 0.1980 | 4.68 |

**Summary:** Modern tabular models (**TabM**, **TabICLv2**, **TabR**) match or slightly outperform GBDTs (**CatBoost**, **XGBoost**) on both tasks, with no statistically significant gap among the top four models under Holm–Bonferroni paired bootstrap tests. All top models significantly outperform linear baselines, Random Forest, and standard MLP.

---

## 4. Repository Structure

```text
├── configs/                  # Dataset YAML configs & exported optimized HPO YAMLs
├── src/
│   ├── data_loader.py        # Dataset loading, Parquet caching, reproducible splits
│   ├── data_quality.py       # Phase 1 data integrity & leakage checks
│   ├── eda.py                # Phase 2 exploratory analysis utilities
│   ├── preprocessing.py      # Leakage-free F0/F1 & model-specific pipelines
│   ├── evaluate.py           # Regression (log & USD) & classification (incl. Brier/ECE)
│   ├── stats.py              # Bootstrap CIs, Wilcoxon, Cohen's d, Holm-Bonferroni
│   ├── models/               # baselines.py, tabr.py, tabm.py, tabicl.py
│   ├── train.py              # Phase 4 classical baseline suite
│   ├── train_modern.py       # Phase 5 TabR / TabM / TabICLv2 suite
│   ├── hpo.py                # Phase 6 persistent Optuna TPE HPO & seed stability
│   ├── robustness.py         # Phase 7 label-efficiency, noise, missingness, spatial OOD & ablations
│   └── final_eval.py         # Phase 7 frozen-config final test evaluation
├── experiments/              # CLI scripts (run_regression, run_classification, run_modern_models, run_hpo, run_phase7)
├── notebooks/                # End-to-end analysis notebooks (01 through 07, Colab GPU ready)
├── tests/                    # Automated pytest suite (67 unit tests)
└── pyproject.toml            # uv dependencies & Ruff configuration
```

---

## 5. Quick Start

### Environment Setup (`uv`)
```bash
uv sync
```

### Run Tests & Code Quality Checks
```bash
uv run pytest -q
uv run ruff check src/ experiments/ tests/ notebooks/
```

### Run Experiments via CLI
```bash
# Phase 4 — Classical baselines
uv run python experiments/run_regression.py
uv run python experiments/run_classification.py

# Phase 5 — Modern tabular DL & foundation models
uv run python experiments/run_modern_models.py --task all

# Phase 6 — Optuna HPO (local CPU for classical; Colab CUDA for neural/FM)
uv run python experiments/run_hpo.py --task all --group classical --cpu-only

# Phase 7 — Final frozen-config test evaluation, robustness & ablations
uv run python experiments/run_phase7.py --stage all --task all
```

> **Google Colab Pro (CUDA):** Notebooks `04`–`07` automatically clone/pull the repository, install missing packages, detect CUDA GPUs, and persist artifacts under `results/`.

---

## 6. References

- **TabR:** Gorishniy et al., *TabR: Tabular Deep Learning Meets Nearest Neighbors*, ICLR 2024 ([arXiv:2307.14338](https://arxiv.org/abs/2307.14338)).
- **TabM:** Gorishniy et al., *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*, ICLR 2025 ([arXiv:2410.24210](https://arxiv.org/abs/2410.24210)).
- **TabICLv2:** INRIA SODA, *TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model*, 2026 ([arXiv:2602.11139](https://arxiv.org/abs/2602.11139)).
- **Benchmarks:** Grinsztajn et al., *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022 (`inria-soda/tabular-benchmark`).
