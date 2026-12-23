<div align="center">

# ST-FlowFormer

**Zero-Trust Encrypted Traffic Anomaly Detection via Edge-Conditioned Dynamic Graph Attention and Causal Linear-Complexity Temporal Transformers**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Polars](https://img.shields.io/badge/Polars-1.35%2B-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8_Quantized-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.x-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![Runtime](https://img.shields.io/badge/Hardware-100%25_CPU_Engineered-0D9488?style=for-the-badge)]()
[![License](https://img.shields.io/badge/License-MIT-1E293B?style=for-the-badge)](LICENSE)

*Payload-Agnostic • IP-Blind Dynamic Multigraphs • Dynamic Edge-Conditioned GATv2 • Strictly Causal $\Delta\tau$-Linformer ($\mathcal{O}(T \cdot k)$) • Split Conformal Zero-Day Calibration*

</div>

---

## Table of Contents

1. [Overview & Core Contributions](#1-overview--core-contributions)
2. [System Architecture & Mathematical Formulation](#2-system-architecture--mathematical-formulation)
3. [Benchmark Corpora & Leakage-Free Data Engineering](#3-benchmark-corpora--leakage-free-data-engineering)
4. [Repository & Notebook Pipeline Structure](#4-repository--notebook-pipeline-structure)
5. [Installation & CPU Environment Setup](#5-installation--cpu-environment-setup)
6. [End-to-End Execution Workflow](#6-end-to-end-execution-workflow)
7. [Experimental Results & Quantitative Benchmarks](#7-experimental-results--quantitative-benchmarks)
8. [Component Ablation & Sub-Quadratic CPU Scaling](#8-component-ablation--sub-quadratic-cpu-scaling)
9. [Generated Artifacts & Diagnostic Visualization Suite](#9-generated-artifacts--diagnostic-visualization-suite)
10. [Citation](#10-citation)

---

## 1. Overview & Core Contributions

<img width="1774" height="887" alt="b37933d2-7c6e-4faa-91dd-a9291d0e5bc5" src="https://github.com/user-attachments/assets/62080ee8-6325-40f2-9ff4-970f79312d9f" />
<img width="3840" height="1488" alt="st_flowformer_7model_comparison" src="https://github.com/user-attachments/assets/32563696-32db-4e53-9ffc-511c5943e10c" />
<img width="3600" height="2640" alt="st_flowformer_diagnostics" src="https://github.com/user-attachments/assets/c776ab08-c0bb-4328-b691-e3c894d4718f" />



Modern enterprise networks operate under encrypted transport protocols—including **TLS 1.3**, **QUIC**, **IPSec/WireGuard VPNs**, and **Tor**—rendering traditional payload-based Deep Packet Inspection (DPI) ineffective. Adversaries exploit this visibility gap to conceal Command-and-Control (C2) beaconing, multi-host lateral movement, and low-and-slow data exfiltration inside encrypted channels.

**ST-FlowFormer** is an end-to-end, CPU-engineered spatio-temporal graph transformer built for zero-trust network telemetry. It resolves three fundamental limitations in existing Network Intrusion Detection Systems (NIDS):

* **Payload-Agnostic, IP-Blind Dynamic Multigraphs:** Continuous traffic is segmented into sliding windows ($\Delta t = 60\text{ s}$, stride $s = 30\text{ s}$). Raw IP addresses serve strictly as ephemeral local vertex indices and are purged before feature extraction, preventing testbed hub or gateway IP memorization.
* **Multi-Scale Edge-Conditioned Dynamic Spatial Attention (`GATv2`):** Unlike static `GATv1` or uniform pooling (`E-GraphSAGE`), multi-head `GATv2` dynamically re-weights edges conditioned jointly on vertex states and 28 encrypted flow descriptors (augmented with bidirectional mean/max incident edge pooling), isolating low-volume periodic beacons amidst high-volume benign traffic.
* **Continuous-Time Elapsed Encoding & Strictly Causal $\Delta\tau$-Linformer:** Host trajectory tokens are fused with continuous Fourier elapsed embeddings $\Phi(\Delta\tau)$ encoding irregular dormancy gaps and processed via variance-stabilized, lower-triangular causal low-rank projections ($k = 8 \ll T = 32$), reducing temporal attention complexity from $\mathcal{O}(T^2)$ to $\mathcal{O}(T \cdot k)$ without future leakage.
* **Imbalance-Aware Metric Learning & Split Conformal Prediction (`SCP`):** Joint training with **Binary Focal Loss** and class-balanced **Supervised Contrastive Loss ($\mathcal{L}_{\text{SupCon}}$)** shapes a compact benign hypersphere, enabling finite-sample Split Conformal thresholds $\hat{q}_{1-\alpha}$ that control empirical False Alarm Rates ($\text{FAR} \le 0.1\%$ and $1.0\%$) on unseen zero-day attacks.

---

## 2. System Architecture & Mathematical Formulation

```text
Raw Flows (CSV / Parquet)
   │  [Polars Streaming • Schema Harmonization • Quarantine 'Attempted' Labels]
   ▼
Sliding Time Windows W_t (Δt = 60s, Stride = 30s)
   │  [Ephemeral IP-Blind Vertex Indexing • Purge Raw IPs]
   ├──► Vertex Behavioral Features X_t ∈ R^{|V_t| × 8}   (Degrees, Port Entropy, SYN/ACK, Byte I/O)
   └──► Encrypted Edge Descriptors E_t ∈ R^{|E_t| × 28}  (24 Flow Stats + IAT-CV, Asymmetry, Duty Cycle)
   │
   ▼
Multi-Scale Edge-Conditioned GATv2 Spatial Encoder
   │  [Dynamic Query-Key-Edge Attention + Bidirectional Mean/Max Edge Fusion]
   ▼
Host Trajectory Alignment (N_max = 192, Horizon T = 32)
   │  [Binary Activity Mask M_active + Continuous Fourier Dormancy Φ(Δτ)]
   ▼
Strictly Causal Δτ-Linformer Temporal Encoder (O(T · k), k = 8)
   │  [Variance-Stabilized Lower-Triangular Projections E_causal, F_causal + Gated Fusion]
   ▼
Dual-Head Output & Split Conformal Calibration
   ├──► Classification Head  ──► Binary Focal Loss (α = 0.75, γ = 2.0)
   ├──► Projection Head      ──► Class-Balanced SupCon Loss (τ = 0.15, λ = 0.025)
   └──► Conformal Calibrator ──► Non-Conformity Score s_i & Quantile Threshold q̂_{1-α}

```

### Key Equations

* **Dynamic Edge-Conditioned Spatial Attention (`GATv2`):**

$$e_{ij}^{(m,t)} = \mathbf{a}^{(m)\top} \text{LeakyReLU}\Big(\mathbf{W}_s^{(m)} \mathbf{h}_i^{(0,t)} + \mathbf{W}_d^{(m)} \mathbf{h}_j^{(0,t)} + \mathbf{W}_e^{(m)} \mathbf{e}_{ij}^{(t)}\Big)$$

* **Strictly Causal Low-Rank Temporal Attention ($\Delta\tau$-Linformer):**

$$\text{CausalLinAttn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}(\mathbf{E}_{\text{causal}}\mathbf{K})^\top}{\sqrt{d_h}} + \mathbf{C}\right) (\mathbf{F}_{\text{causal}}\mathbf{V})$$

* **Composite Metric Learning & Conformal Non-Conformity Score:**

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}}(\hat{\mathbf{Y}}_\Omega, \mathbf{Y}_\Omega) + \lambda_{\text{sc}} \mathcal{L}_{\text{SupCon}}(\tilde{\mathbf{Z}}_\Omega, \mathbf{Y}_\Omega), \qquad s_i = 0.90 \cdot \sigma(\hat{y}_i) + 0.10 \cdot \sigma\!\left(\frac{d_i - \mu_{d,\text{cal}}}{\sigma_{d,\text{cal}} + \epsilon} - 2.5\right)$$

---

## 3. Benchmark Corpora & Leakage-Free Data Engineering

Evaluated across **2,603,121 audited bidirectional flows** from corrected public intrusion and encrypted tunnel datasets:

| Benchmark Corpus | Source Path / Format | Audited Flows | Quarantined `Attempted` | Clean Benign | Clean Attack / Tunnel | Imbalance (B:A) | Graph Windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Improved CIC-IDS2017** (Liu et al., 2022) | `CICIDS2017_improved/*.csv` | $1,250,000$ | $9,608$ | $932,565$ | $307,827$ | $3.03 : 1$ | \multirow{2}{*}{$2,598$} |
| **Improved CSE-CIC-IDS2018** (Liu et al., 2022) | `CSECICIDS2018_improved/*.csv` | $1,250,000$ | $0$ | $1,250,000$ | $0$ | — |  |
| **CIC-Darknet2020** | `cicdarknet2020.parquet` | $103,121$ | $0$ | $64,804$ | $38,317$ | $1.69 : 1$ | $860$ |

* **Artifact Quarantine:** Incomplete exploit records labeled with `"- Attempted"` in Liu et al.'s improved release ($9,608$ flows) are quarantined prior to graph construction to prevent label noise.
* **Leakage-Free Validation Splits:**
* *Per-Day Chronological Split ($60\% / 18\% / 22\%$):* Strictly preserves chronological ordering within every capture day (`Train` $\to$ `Cal/Val` $\to$ `Future Test`), with `RobustScaler` fitted exclusively on training windows.
* *Block-Stratified Darknet Split ($60\% / 18\% / 22\%$):* Partitions `CIC-Darknet2020` into contiguous non-overlapping $T=32$ window blocks so no flow or window bridges splits.
* *Zero-Day Leave-One-Attack-Out (`LOAO`):* Completely removes all `Infiltration` lateral movement trajectories from training (`169` sequences) and evaluates open-set detection on unseen `Infiltration` traffic (`51` sequences, `72,350` active host-window states).



---

## 4. Repository & Notebook Pipeline Structure

The codebase is organized as a modular 13-cell sequential pipeline designed for Kaggle CPU runtimes or local multi-core Linux/Windows workstations:

```text
st_flowformer_workspace/
├── notebook_cells/
│   ├── Cell_01_runtime_setup.py             # CPU thread affinity, deterministic seeds, workspace setup
│   ├── Cell_02_schema_audit.py              # Column synonym harmonization & corpus inventory audit
│   ├── Cell_03_graph_builder.py             # Streaming Polars -> IP-blind dynamic multigraph cache (.pt)
│   ├── Cell_04_sequence_splits.py           # Chronological & Zero-Day LOAO trajectory dataset builder
│   ├── Cell_05_st_flowformer_arch.py        # EdgeConditionedGATv2, FourierEncoder, CausalLinformer, E-GraphSAGE
│   ├── Cell_06_loss_and_conformal.py        # Focal + SupCon composite loss & Split Conformal evaluator
│   ├── Cell_07_core_benchmarks.py           # 4-model benchmark suite (LightGBM, E-GraphSAGE, Vanilla GT, Ours)
│   ├── Cell_08_ablations_and_onnx.py        # Zero-Day LOAO ablations + CPU scaling + ONNX INT8 quantization
│   ├── Cell_09_core_diagnostics.py          # 4-panel primary diagnostic figure & JSON export
│   ├── Cell_10_extended_7models.py          # Adds 1D-CNN-BiGRU, E-GIN, TGN-GRU + 7-model LaTeX table
│   ├── Cell_11_zeroday_loao_7models.py      # Full 7-model Zero-Day LOAO evaluation & ranked LaTeX tables
│   ├── Cell_12_numerical_data_audit.py      # Mann-Whitney U, Cliff's Delta effect sizes & corpus statistics
│   └── Cell_13_100panel_visual_suite.py     # Renders 25 figures (100 subplots incl. 3D) & ZIP archive
├── graph_cache/
│   ├── enterprise_ids_graphs.pt             # 2,598 pre-materialized enterprise dynamic multigraphs
│   └── cic_darknet2020_graphs.pt            # 860 pre-materialized darknet dynamic multigraphs
├── onnx_exports/
│   ├── st_flowformer_temporal_fp32.onnx     # Exported FP32 ONNX model (288.7 KB)
│   └── st_flowformer_temporal_int8.onnx     # Dynamically quantized INT8 ONNX model (109.1 KB)
└── artifacts/
    ├── figures_25x4_100panels/              # 25 high-DPI 4-panel figures (100 panels) + LaTeX captions
    ├── st_flowformer_ranked_tables.tex      # Publication-ready IEEE booktabs LaTeX benchmark tables
    ├── st_flowformer_dataset_table.tex      # Corpus & graph topology LaTeX table
    └── st_flowformer_complete_summary.json  # Full quantitative metrics & statistical audit telemetry

```

---

## 5. Installation & CPU Environment Setup

### Prerequisites

* **OS:** Linux (Ubuntu 20.04+/Kaggle Docker) or Windows 10/11 (WSL2/Native)
* **Hardware:** 4+ CPU cores, $\ge 16\text{ GB}$ RAM (no GPU required)
* **Python:** `3.10` – `3.13`

### Quick Setup

```bash
git clone [https://github.com/sourishdey2005/ST-FlowFormer.git](https://github.com/sourishdey2005/ST-FlowFormer.git)
cd ST-FlowFormer

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install polars lightgbm scikit-learn scipy onnx onnxscript onnxruntime psutil matplotlib seaborn

```

---

## 6. End-to-End Execution Workflow

1. **Mount Datasets:** Place `Improved CIC-IDS2017 & CSE-CIC-IDS2018` under `/kaggle/input/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018` and `CIC-Darknet2020` under `/kaggle/input/datasets/dhoogla/cicdarknet2020` (automatic recursive path discovery is built into `Cell 1` and `Cell 2`).
2. **Materialize Graph Caches (`Cells 1–3`):** Streams raw CSV/Parquet files via `Polars`, sanitizes `Inf`/`NaN` values, quarantines `"Attempted"` flows, builds IP-blind multigraphs, and caches `.pt` shards to disk (`~20 seconds` total).
3. **Train & Benchmark All 7 Architectures (`Cells 4–7, 10–11`):** Evaluates `LightGBM`, `1D-CNN-BiGRU`, `E-GraphSAGE`, `E-GIN`, `Vanilla Graph-Transformer`, `TGN-GRU`, and `ST-FlowFormer` across supervised enterprise, encrypted darknet, and zero-day `Infiltration` (`LOAO`) splits.
4. **Run Ablations, ONNX INT8 Profiling & Statistical Audits (`Cells 8, 12–13`):** Generates component ablations, $\mathcal{O}(T \cdot k)$ vs. $\mathcal{O}(T^2)$ CPU scaling curves, ONNX INT8 throughput benchmarks, Cliff's Delta feature rankings, LaTeX tables, and the 100-panel 2D/3D diagnostic figure archive.

---

## 7. Experimental Results & Quantitative Benchmarks

### 7.1 Supervised Multi-Dataset Evaluation (7 Models)

| Model Architecture | Enterprise Macro-F1 | Enterprise PR-AUC | Enterprise TPR@0.1%FAR | Enterprise TPR@1.0%FAR | Darknet Macro-F1 | Darknet PR-AUC | Darknet TPR@0.1%FAR | Darknet TPR@1.0%FAR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LightGBM** *(Tabular GBDT)* | *0.7869* | *0.5139* | **0.5154** | *0.5188* | 0.6536 | **0.8761** | **0.2334** | **0.6272** |
| **1D-CNN-BiGRU** *(Sequential)* | 0.7541 | 0.5014 | 0.4676 | **0.6792** | 0.5878 | 0.6328 | *0.2021* | *0.2334* |
| **E-GraphSAGE** *(Spatial GNN)* | 0.7721 | 0.4017 | 0.4846 | 0.5051 | **0.6915** | 0.5616 | 0.0000 | 0.0000 |
| **E-GIN** *(Isomorphic GNN)* | 0.7328 | 0.3869 | 0.3686 | 0.4369 | 0.6522 | 0.4876 | 0.0000 | 0.0000 |
| **Vanilla Graph-Transf.** *($\mathcal{O}(T^2)$)* | 0.7490 | 0.4064 | 0.4164 | 0.4710 | 0.6064 | 0.4171 | 0.0000 | 0.0000 |
| **TGN-GRU** *(Recurrent Memory)* | **0.8323** | **0.5202** | *0.5051* | 0.5154 | 0.5164 | 0.4810 | 0.0000 | 0.0557 |
| **ST-FlowFormer (Ours)** | 0.7694 | 0.5011 | *0.5051* | 0.5051 | *0.6671* | *0.7066* | 0.1220 | 0.1847 |

### 7.2 Zero-Day Leave-One-Attack-Out (`Infiltration` Holdout) Generalization

| Model Architecture | Paradigm | Zero-Day Macro-F1 | Zero-Day PR-AUC | Zero-Day ROC-AUC | Zero-Day TPR @ 0.1% FAR | Zero-Day TPR @ 1.0% FAR |
| --- | --- | --- | --- | --- | --- | --- |
| **LightGBM** | Tabular GBDT | **0.8434** | **0.6302** | **0.9189** | *0.5480* | *0.6147* |
| **1D-CNN-BiGRU** | Deep Sequential | 0.4975 | 0.3223 | 0.8807 | 0.1029 | 0.5299 |
| **E-GraphSAGE** | Spatial GNN | 0.6801 | *0.6244* | *0.9185* | 0.5369 | *0.6147* |
| **E-GIN** | Isomorphic GNN | 0.5080 | 0.3448 | 0.9151 | 0.2337 | 0.4673 |
| **Vanilla Graph-Transf.** | Quadratic Spatio-Temp. | 0.7765 | 0.5525 | 0.8888 | 0.5202 | 0.5619 |
| **TGN-GRU** | Recurrent Memory GNN | 0.7783 | 0.5294 | 0.8863 | 0.4784 | 0.5410 |
| **ST-FlowFormer (Ours)** | **Causal Linear GT** | *0.8266* | 0.5788 | 0.8684 | **0.5883** | **0.6732** |

* **#1 Across All Seven Models on SOC False-Alarm Budgets:** On unseen `Infiltration` lateral movement, ST-FlowFormer achieves **`0.5883` TPR at 0.1% FAR** ($+4.03\%$ over `LightGBM`, $+10.99\%$ over `TGN-GRU`) and **`0.6732` TPR at 1.0% FAR** ($+5.85\%$ over `LightGBM`/`E-GraphSAGE`), while ranking **#1 among all six neural architectures** across cross-regime Mean Macro-F1 (`0.7544`) with zero low-FAR collapses (`0 / 3`).

---

## 8. Component Ablation & Sub-Quadratic CPU Scaling

### Zero-Day Component Ablation (`Infiltration` LOAO)

| Configuration | Zero-Day Macro-F1 | $\Delta$ F1 vs. Full | Zero-Day PR-AUC | TPR @ 0.1% FAR |
| --- | --- | --- | --- | --- |
| **Ablation A:** `w/o Edge Metadata` | 0.6145 | $-0.2121$ | 0.4745 | 0.4506 |
| **Ablation B:** `Static GATv1` | 0.7721 | $-0.0545$ | **0.5937** | **0.6106** |
| **Ablation C:** `Vanilla O(T²) Attention` | 0.7736 | $-0.0530$ | 0.5431 | 0.5118 |
| **Ablation D:** `Focal-Only (No SupCon)` | *0.7859* | $-0.0407$ | 0.5457 | 0.5744 |
| **Full ST-FlowFormer (Proposed)** | **0.8266** | **—** | *0.5788* | *0.5883* |

### CPU Scaling & ONNX INT8 Gateway Throughput ($N = 256$ Active Hosts)

| Horizon ($T$) | Vanilla $\mathcal{O}(T^2)$ Latency | Causal Linformer $\mathcal{O}(T \cdot k)$ Latency | CPU Speedup | Vanilla Attention RAM | Linformer Attention RAM | Memory Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| **$T = 16$** | $5.57\text{ ms}$ | $5.89\text{ ms}$ | $0.94\times$ | $0.50\text{ MB}$ | **$0.25\text{ MB}$** | $2.0\times$ |
| **$T = 32$** | $10.13\text{ ms}$ | $10.21\text{ ms}$ | $0.99\times$ | $2.00\text{ MB}$ | **$0.50\text{ MB}$** | $4.0\times$ |
| **$T = 64$** | $23.09\text{ ms}$ | **$18.78\text{ ms}$** | **$1.23\times$** | $8.00\text{ MB}$ | **$1.00\text{ MB}$** | **$8.0\times$** |
| **$T = 128$** | $104.20\text{ ms}$ | **$35.95\text{ ms}$** | **$2.90\times$** | $32.00\text{ MB}$ | **$2.00\text{ MB}$** | **$16.0\times$** |
| **$T = 256$** | $338.10\text{ ms}$ | **$147.75\text{ ms}$** | **$2.29\times$** | $128.00\text{ MB}$ | **$4.00\text{ MB}$** | **$32.0\times$** |

* **ONNX Runtime Dynamic INT8 (`QInt8`):** Compresses the temporal inference model by **$62.21\%$** (`288.7 KB` $\to$ `109.1 KB`), achieving **`36.93 ms` latency per 10,000 host-windows** (**`270,779` host-windows/sec**) on a 4-thread CPU runtime.

---

## 9. Generated Artifacts & Diagnostic Visualization Suite

Executing the pipeline automatically exports two downloadable archives in `/kaggle/working/`:

* **`st_flowformer_complete_artifacts.zip` (`3.82 MB`):** Contains ranked IEEE `booktabs` LaTeX tables (`st_flowformer_ranked_tables.tex`), ONNX FP32/INT8 binaries, JSON summaries, and 20 diagnostic figures (`80` panels).
* **`st_flowformer_100panel_visual_suite.zip` (`11.81 MB`):** Contains **25 high-resolution 4-panel figures (`100` distinct subplots)**—including 3D `SupCon` hypersphere manifolds, 3D CPU scaling surfaces across $(T, N)$, 3D multi-objective Pareto spaces, log-FPR ROC envelopes, and auto-generated `captions_manifest.tex`.

---

