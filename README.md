# CPU vs GPU vs TPU: Roofline Analysis of AI Workloads

**Author:** Muhammad Uzair Hussain (24F-0810)  
**Course:** Computer Architecture — BS(CS)-5D (Batch 2024)  
**Institution:** FAST NUCES, CFD Campus  

---

## Overview

This repository benchmarks and compares how three different hardware architectures — an **Intel Xeon CPU**, an **NVIDIA Tesla T4 GPU**, and a **Google TPU v5e** — execute deep learning and linear algebra workloads on Google Colab.

Extending the CVPR 2021 paper *"Searching for Fast Model Families on Datacenter Accelerators"* (Sheng Li et al., arXiv:2102.05610), this project demonstrates why **FLOPs, clock speed, and core count alone cannot predict execution speed**, and how **Operational Intensity** and the **Roofline Model** explain real-world accelerator performance.

---

## Hardware & Frameworks

| Device | Model | Key Specs | Framework |
|--------|-------|-----------|-----------|
| **CPU** | Intel Xeon @ 2.20 GHz | 1 core, 2 threads (HT), AVX2, 4.47 GB/s DDR4 | PyTorch 2.14.1+cpu |
| **GPU** | NVIDIA Tesla T4 | 2,560 CUDA cores, 320 Tensor Cores, 234 GB/s GDDR6 | PyTorch 2.14.1+cu130 (CUDA 13.0) |
| **TPU** | Google TPU v5e | 4 × 128×128 MXUs (Systolic Array), 609 GB/s HBM2 | JAX 0.11.2 |

---

## Key Results

| Benchmark | CPU | GPU (T4) | TPU (v5e) | Key Takeaway |
|-----------|-----|----------|-----------|--------------|
| **MatMul (2048×2048)** | 58.5 GFLOPS | 3,472 GFLOPS | **55,833 GFLOPS** | TPU is **955× faster** than CPU |
| **Memory Bandwidth** | 4.47 GB/s | 234 GB/s | **603 GB/s** | TPU HBM2 hits 74% of theoretical peak |
| **FP16 vs FP32** | 134× slower | **4.6× faster** | BF16 ≈ FP32 | CPU lacks FP16 hardware; GPU uses Tensor Cores |
| **ResNet-50 Inference (BS=8)** | 4.48 img/s | 310 img/s | **11,864 img/s** | Batching amortizes memory overhead |
| **ResNet-50 Training (BS=8)** | 5,699 ms/step | **88.1 ms/step** | 0.33 ms/step (proxy) | GPU is **64.7× faster** than CPU |
| **CPU Thread Scaling** | 41.2 → 58.6 GFLOPS | — | — | HyperThreading gives 1.42×; 4 threads = 0% extra gain |

---

## Repository Structure

```
CPU-GPU-TPU-Roofline-Analysis/
├── README.md
├── CA_Project_Report_24F-0810.pdf            # Final research paper
├── CA_Project_Presentation_24F-0810.pptx     # Presentation slides
├── F24_0810_CA_Project_Hardware_Info.ipynb   # Google Colab benchmark notebook
├── generate_figures.py                       # Script to regenerate all 11 benchmark plots
├── generate_arch_diagrams.py                 # Script to generate CPU/GPU/TPU diagrams
├── ca_project_data_cpu/                      # Raw CPU benchmark CSVs
├── ca_project_data_gpu/                      # Raw GPU benchmark CSVs
├── ca_project_data_tpu/                      # Raw TPU benchmark CSVs
└── Graphs/                                   # Roofline, throughput, and architecture PNGs
```

---

## How to Reproduce

1. **Run Benchmarks on Google Colab:**
   - Open `F24_0810_CA_Project_Hardware_Info.ipynb` in Google Colab.
   - Run the respective sections on **CPU**, **T4 GPU**, and **TPU v5e** runtimes (3 warm-up runs + 10 timed repetitions with `torch.cuda.synchronize()` / `.block_until_ready()`).
2. **Regenerate Plots:**
   ```bash
   pip install matplotlib pandas numpy
   python generate_figures.py
   python generate_arch_diagrams.py
   ```

---

## Reference

> S. Li et al., *"Searching for Fast Model Families on Datacenter Accelerators,"* CVPR 2021. [arXiv:2102.05610](https://arxiv.org/abs/2102.05610)
