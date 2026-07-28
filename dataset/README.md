# GenAI Power Profiles Dataset

This repository contains datasets and analysis scripts related to power consumption profiles of generative AI (GenAI) workloads, including both training and inference workloads.

The first version of the dataset includes the following genAI workloads:

- Training or Fine-Tuning:
    - Llamma2 (LLM)
    - Stable Diffusion (Image Generation)
- Inference (Offline and Online)
    - Llamma3 (LLM)

The goal of this dataset is to support data center research in:

- Infrastructure planning  
- Power modeling  
- Energy-aware job scheduling  
- Load forecasting  
- Grid integration studies  

<!-- -------------- -->

## Citation

If you use this dataset, please cite the associated publication: 

> Vercellino et al., “Measurement of Generative AI Workload Power Profiles for Whole-Facility Data Center Infrastructure Planning,” [arXiv:2604.07345](https://arxiv.org/abs/2604.07345) (2026).
 
The original dataset is available via the NLR Data Catalog: https://data.nlr.gov/submissions/312

<!-- -------------- -->

## Repository Structure and Description

*   `00_raw_datasets/`: Contains the original, unmodified datasets as collected using the **WattAMeter** measurement software. Data is provided per individual GPU socket and CPU core. File names with the tag "nvml" refer to GPU, while names with the tag "rapl" refer to CPU. Files may also contain temperature measurements.

*   `01_aggregated_datasets/`: Contains aggregation scripts and aggregated versions of the raw datasets. Typical transformations include summing over GPUs and CPUs, and time resampling to 0.1 or 0.2 seconds. Aggregated datasets are included by default.

*   `02_analysis_scripts/`: Contains analysis and plotting scripts used in the accompanying paper for the measured power samples. 

* `03_whole-facility_profiles/`: Contains analysis and plotting scripts used in the accompanying paper for the representative whole-facility compute profiles simulated using NLR's Data center Infrastructure Planning, Load Optimization for Energy Efficiency (**DIPLOEE**) modeling tool. Please, refer to the paper for more information on how these synthetic profiles are generated.

<!-- -------------- -->

## Python Environment

Running the scrips in this repository requires a Python environment with a few basic packages. Create and activate and environment using your preferred method (e.g. Python venv, Conda, uv) and install the packages with:

    pip install -r requirements.txt

<!-- -------------- -->

## Example Workflow

All data (raw and aggregated) in the dataset repository, along with the associated analysis plots, has been pre-generated; however, users can run the provided scripts to reproduce and verify the results:

1. Run aggregation scripts (postprocess.py) inside of each folder in `01_aggregated_datasets/`
2. Generate plots and analyze measured data using scripts in `02_analysis_scripts/`
3. Replicate whole-facility plots using scripts in `03_whole-facility_profiles/`
