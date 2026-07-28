# NREL GenAI Power Profiles Dataset — Structure & Relevance Analysis

## Dataset Overview

The dataset contains **high-resolution (5–10 Hz) power consumption profiles** for GenAI workloads run on NREL's Kestrel HPC platform. It covers:

| Workload Type | Model | Details |
|---|---|---|
| Training / Fine-Tuning | LLaMA-2 70B (LoRA) | 2, 4, 8, 16 node configurations |
| Training / Fine-Tuning | Stable Diffusion | Image generation model |
| Inference (Offline) | LLaMA-3 70B | Batch inference |
| Inference (Online Finite) | LLaMA-3 70B | Finite request streams |
| Inference (Online Rate) | LLaMA-3 70B | Rate-controlled serving |

---

## Repository Structure & Folder Breakdown

### 📁 `00_raw_datasets/` — Raw Sensor Logs
> [!NOTE]
> This is the **lowest-level data**, collected directly by the **WattAMeter** measurement software at ~10 Hz per individual GPU socket and CPU core.

| Subfolder | Contents |
|---|---|
| [inference_offline_llama3_70b](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/00_raw_datasets/inference_offline_llama3_70b) | 1 experiment, 4 files |
| [inference_online_finite_llama3_70b](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/00_raw_datasets/inference_online_finite_llama3_70b) | Multiple experiments |
| [inference_online_rate_llama3_70b](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/00_raw_datasets/inference_online_rate_llama3_70b) | Rate-controlled inference |
| [training_llama2_70b_lora](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/00_raw_datasets/training_llama2_70b_lora) | 2, 4, 8, 16 node subfolders |
| [training_stable_diffusion](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/00_raw_datasets/training_stable_diffusion) | Image generation training |

**File types in this folder:**

| Extension | Name Tag | What It Contains |
|---|---|---|
| `.log` (nvml) | `nvml_wattameter_*.log` | **GPU power (mW) + GPU temperature (°C)** per socket, sampled at ~10 Hz. Columns: `timestamp`, `reading-time[ns]`, `gpu-0[mW]`, `gpu-1[mW]`, `gpu-2[mW]`, `gpu-3[mW]`, `gpu-0[C]`, `gpu-1[C]`, `gpu-2[C]`, `gpu-3[C]` |
| `.log` (rapl) | `rapl_wattameter_*.log` | **CPU power (W) + CPU energy (µJ)** per socket/core, sampled at ~10 Hz. Columns: `timestamp`, `reading-time[ns]`, `cpu-0[uJ]`, `cpu-0-core[uJ]`, `cpu-1[uJ]`, `cpu-1-core[uJ]`, `cpu-0[W]`, `cpu-0-core[W]`, `cpu-1[W]`, `cpu-1-core[W]` |
| `.json` | `config.json` | SLURM job config (CPUs, GPUs, node list, model path) |
| `.json` | `log.json` | Job execution logs / events |
| `.log` | `vllm_bench.log` | vLLM benchmark output (inference scenarios) |
| `.log` | `vllm_server.log` | vLLM server logs (inference scenarios) |

---

### 📁 `01_aggregated_datasets/` — Pre-Processed Parquet Files  **PRIMARY DATA FOR YOUR PROJECT**
> [!IMPORTANT]
> This is your **main data source**. Raw per-GPU/per-CPU readings have been aggregated (summed across GPUs/CPUs) and resampled to 0.1s or 0.2s intervals, stored as efficient Parquet files.

| Subfolder | # Parquet Files | Description |
|---|---|---|
| [training/results/](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/01_aggregated_datasets/training/results) | 41 files | LLaMA-2 LoRA + Stable Diffusion training runs |
| [inference_offline_llama3_70b/results/](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/01_aggregated_datasets/inference_offline_llama3_70b/results) | 1000+ files | Offline batch inference with varied batch sizes & token limits |
| inference_online_finite_llama3_70b/results/ | Many files | Finite online inference |
| inference_online_rate_llama3_70b/results/ | Many files | Rate-controlled online inference |

**File types in this folder:**

| Extension | What It Contains | Relevance |
|---|---|---|
| **`.parquet`** | **Aggregated time-series power data** (total GPU power, total CPU power, timestamps). Each file = one experiment run. |  **Core ML input data** |
| **`.csv`** (metadata) | **Experiment metadata** — model name, node count, batch size, max output tokens, repeat ID, elapsed time, start/end timestamps, peak/mean power, path to parquet file, SLURM job ID |  **Feature engineering source** |
| `.py` (postprocess) | Aggregation scripts that transform raw → parquet | Reference only |
| `.py` (utilities) | Shared utility functions | Reference only |

**Metadata CSV columns (inference_offline example):**
```
batch_size, elapsed, end_time, max_output_tokens, repeat, seed, 
start_time, path_run, peak_power[W], mean_power[W]
```

**Metadata CSV columns (training example):**
```
model, nodes, repeat, path_save, slurmid
```

---

### 📁 `02_analysis_scripts/` — Paper's Analysis & Plots
> [!NOTE]
> Contains the Jupyter notebooks and plotting scripts used in the accompanying paper. Useful as **reference** for understanding data patterns but not directly used in your ML pipeline.

| File | What It Is |
|---|---|
| [01_training_and_fine_tuning.ipynb](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/02_analysis_scripts/01_training_and_fine_tuning.ipynb) | Analysis of training power profiles |
| [02_inference_offline.ipynb](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/02_analysis_scripts/02_inference_offline.ipynb) | Analysis of offline inference |
| [03_inference_online_finite.ipynb](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/02_analysis_scripts/03_inference_online_finite.ipynb) | Analysis of finite online inference |
| [04_inference_online_rate.ipynb](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/02_analysis_scripts/04_inference_online_rate.ipynb) | Analysis of rate-controlled inference |
| [utilities.py](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/02_analysis_scripts/utilities.py) | Shared helper functions |
| `plots/` | Pre-generated plot images |

**File types:** `.ipynb`, `.py`, `.png`/`.pdf` (plots)

---

### 📁 `03_whole-facility_profiles/` — Simulated Facility-Scale Data
> [!TIP]
> Contains **synthetic whole-facility power profiles** at 1-minute resolution generated by NREL's DIPLOEE modeling tool. Useful for **facility-level forecasting** and as supplementary training data.

| Subfolder | Contents |
|---|---|
| [inference/simulated_data/](file:///c:/Users/rajin/Desktop/Generative%20AI%20Workload%20Power%20Profiles/dataset/03_whole-facility_profiles/inference/simulated_data) | 4 CSV files (283 nodes × 20/40/60/80% utilization) |
| colocation/ | Co-located workload profiles |

**Simulated data CSV columns:**
```
timestamp, power_W, utilization
```
- 1-minute resolution over an entire year (525,600 rows each)
- ~30 MB per file

**File types:** `.csv`, `.ipynb`, `.py`, `metadata.csv`

---

## File Extensions Summary

| Extension | Count | Where Found | Role in Your Project |
|---|---|---|---|
| **`.parquet`** | ~1,200+ | `01_aggregated_datasets/*/results/` |  **Primary ML data** — aggregated power time series |
| **`.csv`** | ~10 | `01_aggregated_datasets/`, `03_whole-facility_profiles/` |  **Metadata + facility profiles** |
| `.log` | ~50+ | `00_raw_datasets/` |  Optional — raw per-GPU/CPU sensor data |
| `.json` | ~10 | `00_raw_datasets/` |  Optional — job configs |
| `.ipynb` | 5 | `02_analysis_scripts/`, `03_whole-facility_profiles/` |  Reference only |
| `.py` | 5 | `01_aggregated_datasets/`, `02_analysis_scripts/`, `03_whole-facility_profiles/` | 📖 Reference only |
| `.txt` | 1 | Root | `requirements.txt` |
| `.md` | 1 | Root | `README.md` |

---

## What You Need for Your ML Pipeline

### Essential Files (Must Use)

| Source | Files | Purpose in Pipeline |
|---|---|---|
| `01_aggregated_datasets/*/results/*.parquet` | ~1,200+ parquet files | **Target variable**: time-series GPU+CPU power (W). **Input features**: temporal patterns, power dynamics |
| `01_aggregated_datasets/*/metadata.csv` | 4 metadata CSVs | **Workload features**: batch_size, max_output_tokens, model, nodes, elapsed time, peak/mean power |

###  Valuable Supplementary Files

| Source | Files | Purpose in Pipeline |
|---|---|---|
| `00_raw_datasets/*/config.json` | Job configs | **Hardware features**: GPU count, CPU count, node topology |
| `03_whole-facility_profiles/inference/simulated_data/*.csv` | 4 CSVs | **Facility-level forecasting** training data, utilization labels |
| `00_raw_datasets/*/*.log` (nvml) | GPU logs | **Per-GPU granularity** if you want individual GPU features or temperature as input |

### 📖 Reference Only

| Source | Purpose |
|---|---|
| `02_analysis_scripts/*.ipynb` | Understand data patterns, baseline visualizations |
| `01_aggregated_datasets/*.py` | Understand aggregation logic |

---

## Recommended Pipeline Architecture

```mermaid
graph TD
    A["01_aggregated_datasets<br/>*.parquet files"] -->|Load & merge| B["Data Preprocessing"]
    C["01_aggregated_datasets<br/>metadata.csv"] -->|Join workload features| B
    D["00_raw_datasets<br/>config.json"] -->|Hardware context| B
    E["03_whole-facility<br/>*.csv"] -->|Optional: facility scale| B
    B --> F["Feature Engineering"]
    F --> G["Train/Val/Test Split<br/>(temporal split)"]
    G --> H["Model Training<br/>(LSTM/XGBoost/Transformer)"]
    H --> I["Evaluation & SHAP"]
    I --> J["Deployment"]
```

> [!IMPORTANT]
> **Key file types you need to handle in code:**
> 1. **`.parquet`** — Use `pandas.read_parquet()` (requires `pyarrow`, already in requirements.txt)
> 2. **`.csv`** — Use `pandas.read_csv()` for metadata and facility profiles
> 3. **`.json`** — Use `json.load()` for hardware config extraction
> 4. **`.log`** — Only if you need raw per-GPU data; parse with custom space-delimited reader
