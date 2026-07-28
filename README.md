# GenAI Data Center Power Consumption Forecasting

## Project Overview

A **production-grade ML pipeline using MLflow** to predict AI data center power consumption (mean and peak watts) from GPU workload configuration parameters.

**Dataset**: [NREL Generative AI Workload Power Profiles (2025)](https://data.openei.org/submissions/8651)

**ML Problem**: Regression — predict `mean_power[W]` from workload configuration parameters.

## Project Structure

```
├── dataset/                          # NREL GenAI Power Profiles dataset
│   ├── 00_raw_datasets/              # Raw per-GPU/CPU sensor logs
│   ├── 01_aggregated_datasets/       #  Aggregated parquet power traces + metadata CSVs
│   ├── 02_analysis_scripts/          # Reference notebooks from the original paper
│   └── 03_whole-facility_profiles/   # Simulated facility-scale data
├── src/                              # Shared Python utility modules
│   ├── config.py                     # Central configuration (paths, MLflow, hyperparams)
│   ├── data_loader.py                # Data loading, parquet stats extraction, caching
│   └── feature_engineering.py        # V1/V2 feature pipelines, sklearn preprocessing
├── notebooks/                        # 📓 Main project notebooks (run in order)
│   ├── 01_eda.ipynb                  # EDA: descriptive stats, ANOVA, VIF, correlations
│   ├── 02_feature_engineering.ipynb  # Feature sets, preprocessing pipeline, scaling
│   ├── 03_model_training.ipynb       # Multi-model training: Ridge, Lasso, RF, XGBoost
│   ├── 04_evaluation.ipynb           # Residual analysis, SHAP explainability
│   ├── 05_model_registry_and_improvement.ipynb  # MLflow registry, champion/challenger
│   └── 06_inference.ipynb            # Model serving and inference demo
├── results/                          # Generated plots, cached datasets, metrics
├── screenshots/                      # MLflow UI screenshots for submission
├── mlruns/                           # (auto-generated) MLflow tracking data
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run notebooks in order (01 → 06)
jupyter notebook notebooks/

# 3. View MLflow experiments
mlflow ui --port 5000 --backend-store-uri sqlite:///mlruns.db
```

## ML Pipeline Phases

| Phase | Notebook | Key Activities |
|---|---|---|
| 1 | `01_eda.ipynb` | Descriptive statistics, ANOVA hypothesis testing, correlation heatmap, VIF analysis, power trace visualization |
| 2 | `02_feature_engineering.ipynb` | V1/V2 feature sets, StandardScaler + OneHotEncoder pipeline, encoding/scaling discussion |
| 3 | `03_model_training.ipynb` | Train Ridge, Lasso, Random Forest, XGBoost with 5-fold CV. Learning curves for overfitting analysis. All logged to MLflow |
| 4 | `04_evaluation.ipynb` | Predicted vs actual plots, residual distribution, Q-Q plot, SHAP (beeswarm, importance, dependence) |
| 5 | `05_model_registry_and_improvement.ipynb` | Register V1 → Production. Train V2 (enhanced features). Auto-promote if V2 beats V1 |
| 6 | `06_inference.ipynb` | Load Production model, predict on new configs, serving instructions |

## Models Compared

| Model | Type | Regularization |
|---|---|---|
| Ridge Regression | Linear | L2 (alpha) |
| Lasso Regression | Linear | L1 (alpha) |
| Random Forest | Ensemble (Bagging) | max_depth, min_samples_split |
| XGBoost | Ensemble (Boosting) | learning_rate, max_depth, subsample |

## Feature Sets

- **V1 (Baseline)**: Workload config metadata only — batch_size, max_output_tokens, request_rate, num_prompts, execution_time, num_nodes, workload_type
- **V2 (Improved)**: V1 + statistical features from power traces — power_std, power_skew, power_kurtosis, power_ramp_rate, power_cv, power_iqr, run_duration, token counts, throughput

## Tech Stack

Python, scikit-learn, XGBoost, MLflow, SHAP, pandas, pyarrow, matplotlib, seaborn, statsmodels

## MLflow Model Registry

The project uses MLflow's Model Registry for model lifecycle management:
1. **V1 model** → Registered as Version 1 → Transitioned to **Production**
2. **V2 model** → Registered as Version 2 → Automatically compared against V1
3. If V2 RMSE < V1 RMSE → V2 promoted to **Production**, V1 **Archived**

## Screenshots

All MLflow UI screenshots are saved in the `screenshots/` directory for submission.
