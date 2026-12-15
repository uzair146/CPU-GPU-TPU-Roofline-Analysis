# CPU vs GPU vs TPU: Roofline Analysis of AI Workloads on Google Colab

**Author:** Uzair Hussain (24F-0810)  
**Course:** Computer Architecture — BSCS Batch 2028  
**Institution:** FAST NUCES, CFD Campus  
**Instructors:** Ms. Sumaira Mustafa | Mr. Muhammad Adeel | Mr. Saad Aleem  
**Date:** November 2026

---

## Project Overview

This project compares how three different types of hardware — a CPU, a GPU, and a TPU — handle AI workloads, and tries to explain the performance differences using concepts from Computer Architecture (specifically the Roofline model and operational intensity). The work is based on the paper "Searching for Fast Model Families on Datacenter Accelerators" by Sheng Li et al. (CVPR 2021).

The short version of what I found: FLOPs alone can't predict how fast something will run. What actually matters is how well a model's arithmetic intensity matches the hardware's ridge point.

---

## Hardware Used

| Device | Model | Key Spec |
|--------|-------|----------|
| CPU | Intel Xeon @ 2.20 GHz | 1 core, 2 threads, AVX2 |
| GPU | NVIDIA Tesla T4 | 2560 CUDA cores, 15.64 GB VRAM |
| TPU | Google TPU v5e | 4 MXUs, 16 GB HBM2 |

All hardware was accessed through Google Colab (free tier). The CPU and GPU were on separate Colab runtimes with PyTorch 2.14.1. The TPU runtime used JAX 0.11.2 — I couldn't get torch_xla working with PyTorch 2.14 so JAX was the only option.

---

## Frameworks and Library Versions

- Python: 3.13.x (Colab default)
- PyTorch: 2.14.1+cpu (CPU), 2.14.1+cu130 (GPU, CUDA 13.0)
- JAX: 0.11.2 (TPU)
- TensorFlow: 2.21.0 (installed but not used for benchmarks)
- HuggingFace Transformers: for DistilBERT tokenizer and weights
- torchvision: for ResNet-50 pretrained weights
- NumPy, Pandas, Matplotlib: for data processing and plotting

---

## Repository Structure

```
24F-0810_BS(CS)-5D_CA_Project/
│
├── README.md                          ← This file
├── CA_Project_Report_FINAL_24F-0810.docx  ← Final research report
│
├── F24_0810_CA_Project_Hardware_Info.ipynb  ← Main benchmark notebook
├── generate_figures.py                ← Script to regenerate all plots
│
├── ca_project_data_cpu/               ← All CPU benchmark CSVs
│   ├── 00_hardware_info_cpu.csv
│   ├── 01_matmul_cpu.csv
│   ├── 02_bandwidth_cpu.csv
│   ├── 03_precision_cpu.csv
│   ├── 04_transfer_overhead_cpu.csv
│   ├── 05_resnet50_inference_cpu.csv
│   ├── 06_distilbert_inference_cpu.csv
│   ├── 07_lstm_inference_cpu.csv
│   ├── 08_training_cpu.csv
│   ├── 09_thread_scaling_cpu.csv
│   └── 10_numerical_agreement.csv
│
├── ca_project_data_gpu/               ← All GPU benchmark CSVs
│   ├── 00_hardware_info_gpu.csv
│   ├── 01_matmul_gpu.csv
│   ... (same structure)
│   └── 08_training_gpu.csv
│
├── ca_project_data_tpu/               ← All TPU benchmark CSVs
│   ├── 00_hardware_info_tpu.csv
│   ├── 01_matmul_tpu.csv
│   ... (same structure)
│   └── 08_training_tpu.csv
│
└── Graphs/                            ← Generated figures (PNG)
    ├── 01_roofline_plot.png
    ├── 02_matmul_gflops.png
    ├── 03_memory_bandwidth.png
    ├── 04_precision_benchmark.png
    ├── 05_resnet50_throughput.png
    ├── 06_distilbert_throughput.png
    ├── 07_lstm_throughput.png
    ├── 08_transfer_overhead.png
    ├── 09_training_throughput.png
    ├── 10_speedup_summary.png
    └── 11_cpu_thread_scaling.png
```

---

## How to Reproduce the Results

### Step 1 — Set Up Colab Runtimes

You'll need three separate Colab sessions:

**CPU Runtime:**
1. Open Google Colab and make sure the runtime is set to "CPU" (Edit → Notebook settings → Hardware accelerator: None)
2. Upload `F24_0810_CA_Project_Hardware_Info.ipynb`
3. Run the CPU section of the notebook (sections labeled "CPU")
4. Download the generated `ca_project_data_cpu.zip`

**GPU Runtime:**
1. Change runtime to T4 GPU (Edit → Notebook settings → Hardware accelerator: T4 GPU)
2. Run the GPU section of the notebook
3. Download `ca_project_data_gpu.zip`

**TPU Runtime:**
1. Change runtime to TPU v5e (Edit → Notebook settings → Hardware accelerator: TPU v5e)
2. Run the TPU section of the notebook
3. Download `ca_project_data_tpu.zip`

### Step 2 — Organize Data Files

Extract the downloaded ZIPs into the three `ca_project_data_*` folders in this directory.

### Step 3 — Regenerate Figures

Once you have all the CSV data, run the figure generation script locally (requires Python with matplotlib and pandas):

```bash
python generate_figures.py
```

This will recreate all 11 PNG files in the `Graphs/` folder.

### Step 4 — View the Report

Open `CA_Project_Report_FINAL_24F-0810.docx` in Microsoft Word or Google Docs.

---

## Experiment Summary

| # | Experiment | Devices Tested | Key Finding |
|---|-----------|---------------|-------------|
| 1 | Matrix Multiplication | CPU, GPU, TPU | TPU reaches 55,833 GFLOPS at 2048×2048 — 955× faster than CPU |
| 2 | Memory Bandwidth | CPU, GPU, TPU | TPU HBM2: 603 GB/s, GPU GDDR6: 230 GB/s, CPU DDR4: 4.47 GB/s |
| 3 | Precision Comparison | CPU, GPU, TPU | CPU FP16 is 134× SLOWER than FP32 — no hardware acceleration |
| 4 | Transfer Overhead | GPU, TPU | GPU D2H is 3.4× slower than H2D due to PCIe asymmetry |
| 5 | ResNet-50 Inference | CPU, GPU, TPU | TPU: 11,864 img/s vs CPU: 4.48 img/s at batch 8 |
| 6 | DistilBERT Inference | CPU, GPU | GPU scales to 2,931 samples/s at batch 32 |
| 7 | LSTM Inference | CPU, GPU, TPU | Sequential dependencies limit scaling on all devices |
| 8 | ResNet-50 Training | CPU, GPU, TPU | GPU is 64.7× faster than CPU for training |
| 9 | CPU Thread Scaling | CPU | HyperThreading gives 1.42× speedup; 4 threads = same as 2 |

---

## Timing Methodology

All experiments followed this protocol:
- **Warm-up:** 3 iterations before timing (to handle JIT compilation, cache warming, GPU kernel startup)
- **Timed runs:** 10 repetitions
- **Reported stats:** mean, median, standard deviation, P95 (95th percentile), P99 (99th percentile)
- **GPU synchronization:** `torch.cuda.synchronize()` called before every timer stop
- **TPU synchronization:** `.block_until_ready()` called after every JAX operation
- **CPU:** `time.perf_counter()` with no additional sync needed

---

## Important Notes and Limitations

1. **TPU Framework:** `torch_xla` 2.8+ is incompatible with PyTorch 2.14. I had to use JAX 0.11.2 instead. The TPU DistilBERT, LSTM, and training benchmarks use JAX proxy models (architecturally similar but not identical to the PyTorch versions). These show architectural trends, not direct model-to-model comparisons.

2. **Colab Variability:** Since Colab is a shared cloud platform, performance can vary between sessions. I ran all experiments within a short time window and took 10 repetitions each to reduce noise.

3. **Single Chip:** Colab gives access to only 1 TPU v5e chip. Production TPU pods use 256 chips. Results represent single-chip performance.

4. **Thread Scaling (CSV 09):** The thread scaling data in `09_thread_scaling_cpu.csv` was measured using `torch.set_num_threads()` on the same Colab CPU runtime (Intel Xeon, 2 virtual cores via HyperThreading).

5. **Accuracy Evaluation:** Due to Colab dataset download limitations, accuracy was not measured on a held-out labeled dataset. All inference benchmarks used synthetic random inputs. This is noted as a limitation in the report.

---

## Random Seeds

For reproducibility:
- PyTorch: `torch.manual_seed(42)` was used before model initialization
- JAX: `jax.random.PRNGKey(42)` was used for array initialization
- Inputs were generated fresh each run from the same distribution (not cached), which is reflected in the standard deviation values

---

## Citation

If you reference this work:
> Uzair Hussain, "Operational Intensity and Roofline Analysis of CNN Workloads on CPU, GPU, and TPU," FAST NUCES CA Course Project, November 2026.

Based on:
> S. Li et al., "Searching for Fast Model Families on Datacenter Accelerators," CVPR 2021. arXiv:2102.05610.

---

## AI Tool Disclosure

Claude AI (Anthropic) was used to assist with parts of the code structure and to help organize report sections. All experimental results, benchmark measurements, and conclusions were personally verified and interpreted by the author.
