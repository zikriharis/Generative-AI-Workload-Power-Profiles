"""
Data loading and preprocessing module.

Loads metadata CSVs and parquet power traces from the NREL GenAI Power Profiles
dataset, extracts statistical features from power time-series, and builds a
unified DataFrame for ML training.
"""

import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats as scipy_stats

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    WORKLOAD_PATHS, AGGREGATED_DIR, PRIMARY_TARGET,
    TARGET_MEAN_POWER, TARGET_PEAK_POWER
)


def load_metadata(category: str) -> pd.DataFrame:
    """
    Load metadata CSV for a given workload category.

    Parameters
    ----------
    category : str
        One of: 'inference_offline', 'inference_online_finite',
                'inference_online_rate', 'training'

    Returns
    -------
    pd.DataFrame
        Metadata with normalized column names and a 'workload_type' column.
    """
    category_path = WORKLOAD_PATHS[category]
    csv_path = os.path.join(category_path, "metadata.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Add workload type label
    df["workload_type"] = category

    # Normalize path column name across categories
    if "path_run" in df.columns:
        df = df.rename(columns={"path_run": "parquet_path"})
    elif "path_save" in df.columns:
        df = df.rename(columns={"path_save": "parquet_path"})

    # Resolve parquet paths to local filesystem
    df["parquet_path_local"] = df["parquet_path"].apply(
        lambda p: _resolve_parquet_path(p, category)
    )

    return df


def _resolve_parquet_path(original_path: str, category: str) -> str:
    """
    Convert the original HPC absolute path in metadata to a local path.
    The parquet files are in dataset/01_aggregated_datasets/<category>/results/
    """
    # Extract just the filename (e.g., '000000.parquet')
    filename = os.path.basename(original_path)
    category_dir = WORKLOAD_PATHS[category]
    local_path = os.path.join(category_dir, "results", filename)
    return local_path


def load_parquet_run(path: str) -> pd.DataFrame:
    """
    Load a single parquet power trace file.

    Parameters
    ----------
    path : str
        Path to the parquet file.

    Returns
    -------
    pd.DataFrame
        DataFrame with index='timestep[s]' and column='power[W]'.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)


def extract_power_stats(parquet_path: str) -> dict:
    """
    Extract statistical features from a power time-series trace.

    Parameters
    ----------
    parquet_path : str
        Path to the parquet file.

    Returns
    -------
    dict
        Dictionary of statistical features extracted from the power trace.
    """
    try:
        df = load_parquet_run(parquet_path)
    except (FileNotFoundError, Exception):
        return _empty_power_stats()

    power = df["power[W]"].values
    timesteps = df.index.values

    if len(power) < 2:
        return _empty_power_stats()

    # Basic statistics
    result = {
        "power_mean": np.mean(power),
        "power_std": np.std(power),
        "power_min": np.min(power),
        "power_max": np.max(power),
        "power_median": np.median(power),
        "power_q25": np.percentile(power, 25),
        "power_q75": np.percentile(power, 75),
    }

    # Derived statistics
    result["power_iqr"] = result["power_q75"] - result["power_q25"]
    result["power_cv"] = result["power_std"] / result["power_mean"] if result["power_mean"] > 0 else 0
    result["power_skew"] = float(scipy_stats.skew(power))
    result["power_kurtosis"] = float(scipy_stats.kurtosis(power))

    # Power ramp rate: maximum absolute change in power per unit time
    if len(timesteps) > 1:
        dt = np.diff(timesteps)
        dp = np.diff(power)
        # Avoid division by zero
        valid = dt > 0
        if valid.any():
            ramp_rates = np.abs(dp[valid] / dt[valid])
            result["power_ramp_rate"] = float(np.max(ramp_rates))
        else:
            result["power_ramp_rate"] = 0.0
    else:
        result["power_ramp_rate"] = 0.0

    # Duration
    result["run_duration_seconds"] = float(timesteps[-1] - timesteps[0])

    return result


def _empty_power_stats() -> dict:
    """Return a dict of NaN values for all power stat features."""
    keys = [
        "power_mean", "power_std", "power_min", "power_max", "power_median",
        "power_q25", "power_q75", "power_iqr", "power_cv", "power_skew",
        "power_kurtosis", "power_ramp_rate", "run_duration_seconds"
    ]
    return {k: np.nan for k in keys}


def _normalize_metadata(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """
    Normalize metadata columns across different workload categories into
    a common schema with consistent column names.
    """
    result = pd.DataFrame()
    result["workload_type"] = df["workload_type"]
    result["parquet_path_local"] = df["parquet_path_local"]

    # === Common features (fill 0 for missing across categories) ===

    # batch_size: only in offline
    result["batch_size"] = df.get("batch_size", pd.Series(0, index=df.index)).fillna(0).astype(float)

    # max_output_tokens: only in offline
    result["max_output_tokens"] = df.get("max_output_tokens", pd.Series(0, index=df.index)).fillna(0).astype(float)

    # request_rate: in online_finite and online_rate
    if "request_rate" in df.columns:
        result["request_rate"] = df["request_rate"].fillna(0).astype(float)
    elif "request_rate_x" in df.columns:
        result["request_rate"] = df["request_rate_x"].fillna(0).astype(float)
    else:
        result["request_rate"] = 0.0

    # num_prompts: in online_finite and online_rate
    if "num-prompts" in df.columns:
        result["num_prompts"] = df["num-prompts"].fillna(0).astype(float)
    elif "num_prompts" in df.columns:
        result["num_prompts"] = df["num_prompts"].fillna(0).astype(float)
    else:
        result["num_prompts"] = 0.0

    # execution_time_seconds: in online_finite and online_rate
    result["execution_time_seconds"] = df.get(
        "execution_time_seconds",
        df.get("elapsed", pd.Series(0, index=df.index))
    ).fillna(0).astype(float)

    # num_nodes: only in training
    result["num_nodes"] = df.get("nodes", pd.Series(1, index=df.index)).fillna(1).astype(float)

    # === V2 extra features (from online_finite metadata) ===
    for col in ["total_input_tokens", "total_output_tokens", "output_throughput",
                "mean_ttft_ms", "mean_tpot_ms"]:
        result[col] = df.get(col, pd.Series(0, index=df.index)).fillna(0).astype(float)

    # === Targets ===
    if TARGET_MEAN_POWER in df.columns:
        result[TARGET_MEAN_POWER] = df[TARGET_MEAN_POWER].astype(float)
    else:
        result[TARGET_MEAN_POWER] = np.nan  # Will be derived from parquet

    if TARGET_PEAK_POWER in df.columns:
        result[TARGET_PEAK_POWER] = df[TARGET_PEAK_POWER].astype(float)
    else:
        result[TARGET_PEAK_POWER] = np.nan  # Will be derived from parquet

    return result


def build_unified_dataset(extract_trace_stats: bool = True, verbose: bool = True) -> pd.DataFrame:
    """
    Build a unified dataset by merging all workload categories.

    Parameters
    ----------
    extract_trace_stats : bool
        If True, also extract statistical features from each parquet power trace.
        This takes longer but provides V2 features.
    verbose : bool
        If True, show progress bars.

    Returns
    -------
    pd.DataFrame
        Unified dataset with metadata features, optional trace stats, and targets.
    """
    all_dfs = []

    for category in WORKLOAD_PATHS:
        if verbose:
            print(f"\n[LOAD] Loading {category}...")

        try:
            raw_df = load_metadata(category)
        except FileNotFoundError as e:
            print(f"  [WARN] Skipping {category}: {e}")
            continue

        normalized = _normalize_metadata(raw_df, category)

        if verbose:
            print(f"  [OK] {len(normalized)} runs loaded")

        all_dfs.append(normalized)

    if not all_dfs:
        raise RuntimeError("No data loaded from any workload category!")

    unified = pd.concat(all_dfs, ignore_index=True)

    # For training runs that lack mean_power/peak_power in metadata,
    # derive them from the parquet traces
    mask_missing_target = unified[TARGET_MEAN_POWER].isna()
    if mask_missing_target.any() and verbose:
        print(f"\n[FIX] Deriving targets for {mask_missing_target.sum()} training runs from parquet...")

    for idx in unified[mask_missing_target].index:
        path = unified.at[idx, "parquet_path_local"]
        try:
            trace = load_parquet_run(path)
            power = trace["power[W]"].values
            unified.at[idx, TARGET_MEAN_POWER] = np.mean(power)
            unified.at[idx, TARGET_PEAK_POWER] = np.max(power)
        except Exception as e:
            if verbose:
                print(f"  [WARN] Could not load {path}: {e}")

    # Extract power trace statistics (V2 features)
    if extract_trace_stats:
        if verbose:
            print(f"\n[STATS] Extracting power trace statistics for {len(unified)} runs...")

        stats_list = []
        iterator = tqdm(unified["parquet_path_local"], desc="Extracting stats") if verbose else unified["parquet_path_local"]

        for path in iterator:
            stats_list.append(extract_power_stats(path))

        stats_df = pd.DataFrame(stats_list)
        unified = pd.concat([unified.reset_index(drop=True), stats_df.reset_index(drop=True)], axis=1)

    # Drop rows where target is still NaN
    before = len(unified)
    unified = unified.dropna(subset=[TARGET_MEAN_POWER])
    after = len(unified)
    if before != after and verbose:
        print(f"  [WARN] Dropped {before - after} rows with missing targets")

    # Drop the path column (not needed for ML)
    unified = unified.drop(columns=["parquet_path_local"], errors="ignore")

    if verbose:
        print(f"\n[DONE] Unified dataset: {unified.shape[0]} rows x {unified.shape[1]} columns")
        print(f"   Workload types: {unified['workload_type'].value_counts().to_dict()}")

    return unified


# Cache the unified dataset to avoid reloading every time
_CACHE_PATH = None


def get_or_build_dataset(cache_path: str = None, force_rebuild: bool = False,
                          extract_trace_stats: bool = True) -> pd.DataFrame:
    """
    Get the unified dataset, loading from cache if available.

    Parameters
    ----------
    cache_path : str, optional
        Path to save/load cached dataset. Defaults to results/unified_dataset.csv.
    force_rebuild : bool
        If True, rebuild even if cache exists.
    extract_trace_stats : bool
        If True, extract V2 features from parquet traces.

    Returns
    -------
    pd.DataFrame
        The unified dataset.
    """
    from src.config import RESULTS_DIR

    if cache_path is None:
        cache_path = os.path.join(RESULTS_DIR, "unified_dataset.csv")

    if not force_rebuild and os.path.exists(cache_path):
        print(f"[CACHE] Loading cached dataset from {cache_path}")
        return pd.read_csv(cache_path)

    df = build_unified_dataset(extract_trace_stats=extract_trace_stats)
    df.to_csv(cache_path, index=False)
    print(f"[SAVE] Cached dataset saved to {cache_path}")
    return df


if __name__ == "__main__":
    # Quick test
    df = get_or_build_dataset(force_rebuild=True)
    print("\n" + "=" * 60)
    print("Dataset Summary:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\nTarget statistics:")
    print(df[[TARGET_MEAN_POWER, TARGET_PEAK_POWER]].describe().to_string())
