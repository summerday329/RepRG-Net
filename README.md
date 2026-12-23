<div align="center">

# RepRG-Net

### Reparameterized Prototype-Guided Reliability-Gated Network for Real-Time Edge Multimodal Fault Diagnosis

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.7-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![Edge Device](https://img.shields.io/badge/Jetson-Orin%20Nano%20Super-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Official PyTorch implementation, anti-leakage benchmark protocols, and TensorRT 10.7 edge deployment pipeline for **RepRG-Net**.*

[Overview](#-overview) •
[Key Results](#-key-experimental-results) •
[Installation](#-installation) •
[Datasets](#-dataset-preparation--anti-leakage-protocol) •
[Reproduce](#-reproducing-paper-experiments) •
[Edge Deployment](#-jetson-orin-nano-super-deployment) •
[Citation](#-citation)

</div>

---

## 🔍 Overview

Multimodal fault diagnosis fusing synchronized **vibration** and **stator current** waveforms provides complementary mechanical and electromechanical fault observability. However, real industrial deployments face three tightly coupled bottlenecks:

1. **Cross-condition domain shift** across unseen torque, speed, and circulation regimes;
2. **Asymmetric sensor degradation, severe noise, or abrupt sensor dropout** causing *negative fusion*;
3. **Strict latency, memory, and power budgets** on embedded industrial edge gateways.

**RepRG-Net** co-designs algorithm and edge execution within a single compact framework:

<p align="center">
  <img src="assets/fig0_reprg_architecture.png" width="96%" alt="RepRG-Net Overall Architecture" />
</p>

### ✨ Core Highlights

- **Prototype-Guided Reliability-Gated Fusion (`PG-RelGate`)**: Combines parameter-free physical waveform quality cues (log-energy, roughness, scaled crest factor) with clamped cosine out-of-distribution (OOD) deviations from shared class prototypes—plus an optional temperature-scaled entropy floor for asymmetric sensor suites—inside a coupled feature- and decision-level fusion block.
- **Zero-Parameter Dual-Sensor Failure Monitoring**: Beyond relative weighting ($\alpha_v + \alpha_c = 1$), monitoring the already-computed maximum prototype similarity $\max(s_v, s_c)$ reliably flags simultaneous dual-sensor failure (**AUROC = 0.9993** at $-8\text{ dB}$, **1.0000** at $-12\text{ dB}$ and dual disconnection) with zero additional parameters.
- **Validity-Masked Auxiliary Supervision & Vectorized Prototype Alignment**: A 50-epoch two-stage corruption curriculum (12 warmup + 38 staged corruption epochs) with binary validity masks $(m_v, m_c)$ trains clean unimodal fallback without generative reconstruction overhead.
- **Asymmetric 1D Structural Reparameterization**: Multi-scale training stems ($\mathcal{K}_v = \{31, 15, 7, 1\}$ for vibration; $\mathcal{K}_c = \{63, 31, 15, 1\}$ for stator current) fold algebraically into single-path convolutions at deployment (**$-22.8\%$ parameters**, **$1.51\times$ FP32 speedup**, FP32 numerical discrepancy $\le 1.7 \times 10^{-5}$, no measurable accuracy degradation).
- **Sensitivity-Aware TensorRT 10.7 INT8/FP16 Mixed Precision**: Quantizes convolutional backbones to INT8 while locking normalization and gating operators to FP16, achieving **11,891.1 samples/s at 12.74 W (933.5 samples/J)** on a Jetson Orin Nano Super while preserving vibration-dropout fallback ($-0.37\%$ shift).

---

## 📊 Key Experimental Results

### 1. MCC5-THU-Motor: 5 Cross-Condition Tasks & 7-Scenario Robustness (3 Seeds)

| Model | Params | MACs | T1 ($20{\to}40$) | T2 ($40{\to}20$) | T3 (1k2k${\to}$3k) | T4 (2k3k${\to}$1k) | T5 (Trq${\to}$Spd) | **Clean Avg.** | **Vib Dead** | **7-Scen. Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WDCNN_MM` | 102.6K | 4.5M | 87.73 ± 0.97 | 93.68 ± 0.70 | 55.52 ± 2.84 | 16.36 ± 3.10 | 79.07 ± 0.95 | 66.47% | 7.53% | 36.27% |
| `ResNet1D_MM` | 553.6K | 59.2M | 87.94 ± 3.30 | 93.49 ± 0.82 | 70.68 ± 3.41 | 26.93 ± 8.73 | 86.06 ± 0.78 | 73.02% | 11.87% | 28.70% |
| `MobileNet1D_MM` | 161.3K | 14.3M | 90.17 ± 0.84 | 92.99 ± 0.23 | 53.55 ± 2.20 | 12.31 ± 2.09 | 84.01 ± 1.50 | 66.61% | 5.57% | 25.77% |
| `SE_MMNet` | 586.7K | 59.3M | 81.76 ± 2.81 | 92.31 ± 1.48 | 61.38 ± 1.28 | 28.44 ± 2.37 | 81.77 ± 0.61 | 69.13% | 9.54% | 27.97% |
| `LateFusion_MM` | 553.7K | 59.2M | 79.50 ± 3.24 | **94.22 ± 0.42** | 81.08 ± 1.43 | 68.16 ± 7.26 | 88.41 ± 0.08 | 82.27% | 51.95% | 33.16% |
| `CrossAttn_MM` | 393.6K | 12.3M | 75.50 ± 0.66 | 91.50 ± 1.13 | 55.82 ± 1.17 | 26.29 ± 3.43 | 85.21 ± 1.17 | 66.86% | 13.52% | 24.34% |
| `CrossAttn_MM_Aug` | 393.6K | 12.3M | 68.71 ± 1.15 | 90.48 ± 0.57 | 61.53 ± 1.92 | 29.87 ± 1.38 | 81.88 ± 0.28 | 66.49% | 13.47% | 57.35% |
| **RepRG-Net (Ours)** | **197.9K**\* | **19.8M** | **95.66 ± 0.21** | 93.33 ± 0.33 | **90.34 ± 0.62** | **79.29 ± 4.18** | **92.25 ± 0.04** | **90.17%** | **84.26%** | **83.08%** |

<sub>*198.0K deployed parameters for 24-class tasks (T1–T4) and 197.4K for 23-class T5 (5-task mean: 197.9K).</sub>

---

### 2. Simultaneous Dual-Sensor Degradation & Zero-Parameter Alarm (MCC5 T1, Seed 42)

| Condition | Acc (%) | $\alpha_v$ | $\max(s_v, s_c)$ | Norm. Entropy | Alarm AUROC ($\max(s_v, s_c)$) | Alarm AUROC (Entropy) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Both Clean | 95.08 | 0.365 | 0.810 | 0.143 | — | — |
| Both 0 dB | 92.25 | 0.931 | 0.704 | 0.188 | — | — |
| Both $-4$ dB | 90.42 | 0.883 | 0.544 | 0.230 | — | — |
| Both $-8$ dB | 78.79 | 0.699 | 0.366 | 0.491 | **0.9993** | 0.8994 |
| Both $-12$ dB | 45.04 | 0.531 | 0.303 | 0.742 | **1.0000** | 0.9861 |
| Both Dead | 4.17 | 0.513 | 0.312 | 0.954 | **1.0000** | **1.0000** |

---

### 3. Asymmetric KAIST-2023 (4ch Vib + 1ch `Mod2/ai0` Cur, 15 Classes)

| Configuration | Params | Clean | VibHead | CurHead | Vib Dead | Cur Dead | **7-Scen. Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CrossAttn_MM_Aug` (Best Baseline) | 390.9K | 77.78% | — | — | 8.27% | 76.36% | 66.84% |
| **RepRG-Net (Default Joint RMS)** | 189.9K | 79.69% | — | — | 18.67% | 80.58% | **68.36%** |
| **RepRG-Net (`N3`: Joint RMS + Log-Scale Emb.)** | 190.5K | 79.20% | 80.67% | 19.07% | 19.11% | 78.84% | **68.01%** |
| **RepRG-Net (`N0`: Amplitude-Preserving)** | 189.9K | **83.33%** | **83.20%** | **34.27%** | **35.42%** | **83.64%** | **73.05%** |

---

### 4. On-Device Hardware Benchmarks on NVIDIA Jetson Orin Nano Super (TensorRT 10.7)

| Power Mode | Model / Precision | Engine (MB) | Lat. B1 Mean (ms) | Lat. B1 P99 (ms) | Thru. B16 (smp/s) | Power `VDD_IN` (W) | Efficiency (smp/J) | Clean (%) | Vib Dead (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **25 W MAXN** | RepRG-Net Unfused (FP32) | 1.89 | 0.782 | 0.805 | 5,511.0 | 15.56 | 354.1 | 95.05 | 91.88 |
| **25 W MAXN** | **RepRG-Net Fused (FP32)** | 1.49 | **0.519** | **0.533** | 8,921.9 | 15.05 | 592.7 | **95.05** | **91.88** |
| **25 W MAXN** | **RepRG-Net Fused (INT8-Mix)** | **1.03** | 0.647 | 0.668 | **11,891.1** | **12.74** | **933.5** | 95.00 | 91.51 |
| **15 W Mode** | RepRG-Net Unfused (FP32) | 1.89 | 1.120 | 1.148 | 3,864.8 | 12.54 | 308.2 | 95.05 | 91.88 |
| **15 W Mode** | **RepRG-Net Fused (FP32)** | 1.49 | **0.748** | **0.768** | 6,216.0 | 12.19 | 509.9 | **95.05** | **91.88** |
| **15 W Mode** | **RepRG-Net Fused (INT8-Mix)** | **1.03** | 0.927 | 0.955 | **7,582.8** | **9.64** | **786.4** | 95.00 | 91.51 |

<sub>On-GPU forward execution over 1,000 CUDA-event iterations (`jetson_clocks` locked); accuracy verified on 1,920 stratified T1 test windows (80/class, seed 42).</sub>

---

## 📁 Repository Structure

```text
RepRG-Net/
├── assets/                          # Figures displayed in README
├── datasets/
│   ├── mcc5_dataset.py              # MCC5-THU-Motor tasks (T1–T5) & stress-test dataset
│   └── kaist_dataset.py             # KAIST-2023 dataset wrapper
├── deploy_orin/
│   └── README.md                    # Jetson Orin Nano Super TensorRT 10.7 deployment guide
├── models/
│   ├── reprg_net.py                 # RepRG-Net, RepConv1d, RepDSBlock1D, PG-RelGate, ProtoAlign
│   ├── baselines.py                 # Unimodal ResNet1D baselines (copy locally if reproducing KAIST unimodal)
│   └── sota_baselines.py            # 7 multimodal SOTA baselines (copy locally for full benchmark)
├── scripts/
│   ├── prepare_mcc5_cache.py        # Anti-leakage MCC5 window slicing (5–85 s, L=2048, stride=4096)
│   ├── prepare_kaist_cache.py       # Synchronized 12.8 kHz KAIST resampling (4ch Vib + 1ch Mod2/ai0)
│   ├── run_stage4_benchmark.py      # MCC5 5-task × 8-model × 3-seed benchmark
│   ├── run_stage3_ablation_unified.py # Unified 50-epoch A0–A5 incremental ablation
│   ├── run_stage4_kaist_mixed.py    # KAIST asymmetric-modality benchmark
│   ├── run_kaist_norm_ablation.py   # KAIST 4-strategy normalization boundary ablation
│   ├── eval_dual_degradation.py     # 7×7 simultaneous dual-degradation scan & AUROC alarm
│   ├── generate_paper_figures.py    # Publication-ready 300 DPI figure generation
│   ├── export_stage5_orin_bundle.py # ONNX (opset 17) & calibration bundle export
│   └── sanitize_and_audit.py        # Pre-push path/privacy leak checker
├── utils/
│   └── md_logger.py                 # Privacy-safe Markdown experiment logger
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/summerday329/RepRG-Net.git
cd RepRG-Net

conda create -n reprgnet python=3.10 -y
conda activate reprgnet

# Install PyTorch matching your CUDA toolkit (tested with PyTorch 2.1+ / CUDA 12.6)
pip install -r requirements.txt
```

---

## 📦 Dataset Preparation & Anti-Leakage Protocol

Both public datasets must be downloaded directly from their official repositories and placed under `data_raw/` (excluded from Git via `.gitignore`):

1. **MCC5-THU-Motor** ([Chen et al., *Data in Brief*, 2026](https://doi.org/10.1016/j.dib.2026.112583)) → place raw `.csv` files under `data_raw/MCC5_THU_Motor/`.
2. **KAIST-2023 Varying-Load Dataset** ([Jung et al., *Data in Brief*, 2023](https://doi.org/10.1016/j.dib.2023.109049)) → place paired `.mat` and `.tdms` files under `data_raw/KAIST_Load/`.

Build the strictly zero-overlap, anti-leakage `.npz` caches:

```bash
# 1. MCC5-THU-Motor: steady 5–85 s, 3ch Vib + 3ch Cur, L=2048, stride=4096 (2048-pt gap)
python scripts/prepare_mcc5_cache.py

# 2. KAIST-2023: anti-aliased sync resample to 12.8 kHz, 4ch Vib + 1ch Mod2/ai0 (eliminates BPFO missing-channel shortcut)
python scripts/prepare_kaist_cache.py
```

---

## 🚀 Reproducing Paper Experiments

### 1. MCC5-THU-Motor 3-Seed Benchmark (Tables 3 & 4)
```bash
# Full 120-run benchmark (5 tasks × 8 models × 3 seeds)
python scripts/run_stage4_benchmark.py --seeds 42 1024 2026

# Quick check on RepRG-Net only (T1 & T3, seed 42)
python scripts/run_stage4_benchmark.py --tasks T1_20to40 T3_1k2k_to_3k --models RepRGNet --seeds 42
```

### 2. Unified 50-Epoch Incremental Ablation (Table 6)
```bash
python scripts/run_stage3_ablation_unified.py --seeds 42
```

### 3. Simultaneous Dual-Sensor Degradation & Alarm AUROC (Table 5 & Fig. 3)
```bash
python scripts/eval_dual_degradation.py --task T1_20to40 --seed 42
```

### 4. Asymmetric KAIST-2023 & Normalization Boundary Study (Tables 7 & 9)
```bash
python scripts/run_stage4_kaist_mixed.py --seed 42
python scripts/run_kaist_norm_ablation.py --seeds 42
```

### 5. Regenerate Publication Figures (300 DPI PDF/PNG)
```bash
python scripts/generate_paper_figures.py
```

---

## ⚡ Jetson Orin Nano Super Deployment

Export single-file ONNX (`opset=17`) models alongside stratified INT8 calibration (512 windows) and evaluation (1,920 windows) arrays:

```bash
python scripts/export_stage5_orin_bundle.py
```

See [`deploy_orin/README.md`](deploy_orin/README.md) for TensorRT 10.7 compilation flags, 15 W / 25 W `nvpmodel` setup, and the sensitivity-aware FP16-protected gating policy.

---

## 🔒 Pre-Push Sanitization Check

Before pushing local modifications to GitHub, run the built-in leak audit script to verify that no absolute local paths, private IP addresses, or large binaries are tracked:

```bash
python scripts/sanitize_and_audit.py --fix
```

---

## 📖 Citation

If you find this repository helpful in your research, please consider citing our work:

```bibtex
@article{xia2026reprgnet,
  title   = {{RepRG-Net}: A Reparameterized Prototype-Guided Reliability-Gated Network for Real-Time Edge Multimodal Fault Diagnosis},
  author  = {Xia, Tian and Zhou, Lanju and Quan, Lihong},
  journal = {International Journal of Systems Science},
  year    = {2026},
  note    = {Under review}
}
```

---

## 🙏 Acknowledgements

This research was funded by the Natural Science Research Project for Higher Education Institutions of the Tianjin Municipal Education Commission (Grant No. 2025KJ226). We also thank the authors of the **MCC5-THU-Motor** and **KAIST-2023** datasets for making their rotating machinery recordings publicly available.

## 📄 License & Contact

Released under the [MIT License](LICENSE). For questions or collaboration inquiries, please contact **Tian Xia** (`Tian.xia@tjdz.edu.cn`).
