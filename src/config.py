"""
Central configuration for the GenAI Power Consumption Forecasting project.
All paths, MLflow settings, and hyperparameter defaults are defined here.
"""

import os

# ============================================================================
# Project Paths
# ============================================================================
# Root directory of the project
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset directory
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
AGGREGATED_DIR = os.path.join(DATASET_DIR, "01_aggregated_datasets")
RAW_DIR = os.path.join(DATASET_DIR, "00_raw_datasets")
FACILITY_DIR = os.path.join(DATASET_DIR, "03_whole-facility_profiles")

# Workload category paths
WORKLOAD_PATHS = {
    "inference_offline": os.path.join(AGGREGATED_DIR, "inference_offline_llama3_70b"),
    "inference_online_finite": os.path.join(AGGREGATED_DIR, "inference_online_finite_llama3_70b"),
    "inference_online_rate": os.path.join(AGGREGATED_DIR, "inference_online_rate_llama3_70b"),
    "training": os.path.join(AGGREGATED_DIR, "training"),
}

# Output directories
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SCREENSHOTS_DIR = os.path.join(PROJECT_ROOT, "screenshots")

# Create output directories if they don't exist
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ============================================================================
# MLflow Configuration
# ============================================================================
MLFLOW_TRACKING_URI = "sqlite:///" + os.path.join(PROJECT_ROOT, "mlruns.db").replace("\\", "/")
MLFLOW_EXPERIMENT_NAME = "genai-power-prediction"
MLFLOW_MODEL_NAME = "genai-power-model"

# ============================================================================
# ML Configuration
# ============================================================================
RANDOM_SEED = 42
TEST_SPLIT_RATIO = 0.2
CV_FOLDS = 5

# Target columns
TARGET_MEAN_POWER = "mean_power[W]"
TARGET_PEAK_POWER = "peak_power[W]"
PRIMARY_TARGET = TARGET_MEAN_POWER  # Main prediction target

# ============================================================================
# Feature Sets
# ============================================================================
# V1: Metadata-only features (used for baseline model)
V1_NUMERICAL_FEATURES = [
    "batch_size",
    "max_output_tokens",
    "request_rate",
    "num_prompts",
    "execution_time_seconds",
    "num_nodes",
]

V1_CATEGORICAL_FEATURES = [
    "workload_type",
]

# V2: V1 + power trace statistical features (used for improved model)
V2_EXTRA_NUMERICAL_FEATURES = [
    "power_std",
    "power_skew",
    "power_kurtosis",
    "power_ramp_rate",
    "power_cv",
    "power_iqr",
    "run_duration_seconds",
    "total_input_tokens",
    "total_output_tokens",
    "output_throughput",
    "mean_ttft_ms",
    "mean_tpot_ms",
]

# ============================================================================
# Hyperparameter Grids for Model Comparison
# ============================================================================
RIDGE_PARAMS = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
}

LASSO_PARAMS = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": [100, 300],
    "max_depth": [6, 10, None],
    "min_samples_split": [2, 5],
}

XGBOOST_PARAMS = {
    "n_estimators": [100, 300, 500],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
