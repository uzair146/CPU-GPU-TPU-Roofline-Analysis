"""
Computer Architecture Project — Figure Generation Script
Generates all 11 PNG figures into the Graphs/ subfolder.
Run: python generate_figures.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = r"C:\Users\SMART TECH\OneDrive\Desktop\24F-0810_BS(CS)-5D_CA_Project"
OUT_DIR   = os.path.join(BASE_DIR, "Graphs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')
    except OSError:
        plt.style.use('ggplot')

CPU_COLOR = '#4472C4'
GPU_COLOR = '#ED7D31'
TPU_COLOR = '#70AD47'
COLORS    = {'CPU': CPU_COLOR, 'GPU': GPU_COLOR, 'TPU': TPU_COLOR}
DPI       = 150
FIGSIZE   = (10, 6)

def savefig(name):
    path = os.path.join(OUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {name}")

# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------

# MatMul
matmul_sizes  = [256, 512, 1024, 2048, 1500]
cpu_mm_gflops = [33.37, 37.25, 51.28, 58.47, 58.09]
gpu_mm_gflops = [543.63, 2086.06, 3036.81, 3472.45, 3185.53]
tpu_mm_gflops = [187.67, 1450.72, 11187.61, 55833.0, 29851.93]
mm_intensity  = [42.67, 85.33, 170.67, 341.33, 250.0]

# Bandwidth (sizes in MB)
bw_sizes    = [64, 256, 512, 1024]
cpu_bw      = [5.18, 5.05, 4.93, 4.47]
gpu_bw      = [228.0, 233.74, 230.76, 229.66]
tpu_bw      = [366.15, 526.8, 568.03, 603.05]

# Precision
cpu_prec_fmt   = ['FP32', 'FP16', 'BF16']
cpu_prec_gf    = [57.62, 0.43, 0.48]
gpu_prec_fmt   = ['INT8', 'FP32', 'FP16', 'BF16']
gpu_prec_gf    = [12917.95, 5676.56, 26088.26, 3625.36]
tpu_prec_fmt   = ['FP32', 'BF16']
tpu_prec_gf    = [10665.28, 10124.34]

# ResNet50 inference
cpu_rn_batch = [1, 2, 4, 8]
cpu_rn_tp    = [4.28, 5.24, 4.35, 4.48]
gpu_rn_batch = [1, 2, 4, 8, 16, 32]
gpu_rn_tp    = [64.25, 169.01, 309.31, 309.98, 353.14, 359.82]
tpu_rn_batch = [1, 2, 4, 8]
tpu_rn_tp    = [3554.35, 6360.66, 9411.19, 11864.03]

# DistilBERT inference
cpu_db_batch = [1, 2, 4, 8]
cpu_db_tp    = [23.2, 32.23, 15.63, 30.44]
gpu_db_batch = [1, 2, 4, 8, 16, 32]
gpu_db_tp    = [231.19, 524.46, 782.71, 1137.44, 2581.55, 2931.25]
tpu_db_batch = [1, 2, 4, 8, 16, 32]
tpu_db_tp    = [2779.72, 8987.83, 13650.66, 34041.83, 61921.95, 95074.26]

# LSTM inference
cpu_lstm_batch = [1, 2, 4, 8]
cpu_lstm_tp    = [25.06, 34.83, 59.66, 66.46]
gpu_lstm_batch = [1, 2, 4, 8, 16, 32]
gpu_lstm_tp    = [349.32, 627.0, 1193.47, 1575.89, 2640.2, 3881.89]
tpu_lstm_batch = [1, 2, 4, 8, 16, 32]
tpu_lstm_tp    = [4392.46, 10949.78, 20036.06, 35250.26, 78258.74, 149122.28]

# Transfer overhead
xfer_sizes   = [64, 256, 512, 1024]
gpu_h2d_bw   = [4.45, 4.19, 4.13, 4.39]
gpu_d2h_bw   = [1.44, 1.40, 1.30, 1.35]
tpu_h2d_bw   = [7.43, 7.88, 7.72, 7.13]
tpu_d2h_bw   = [6.68, 7.19, 6.99, 7.01]

# Training throughput (step times in ms)
cpu_train_ms = [6332, 5023, 6286, 5089, 5500, 6258, 5006, 6493, 4984, 5015]
gpu_train_ms = [87.6, 88.0, 87.9, 89.1, 87.4, 88.3, 87.9, 88.7, 88.6, 88.5]
tpu_train_ms = [0.342, 0.352, 0.331, 0.336, 0.327, 0.328, 0.310, 0.321, 0.315, 0.297]

# Thread scaling
threads_list   = [1, 2, 4]
thread_mean_ms = [418.3, 294.1, 293.8]
thread_gflops  = [41.2, 58.6, 58.5]

# ---------------------------------------------------------------------------
# Figure 1 — Roofline Model
# ---------------------------------------------------------------------------
print("Generating figure 01 …")
fig, ax = plt.subplots(figsize=FIGSIZE)

devices = {
    'CPU': {'peak': 63,     'bw': 4.17,  'gflops': cpu_mm_gflops, 'color': CPU_COLOR, 'marker': 'o'},
    'GPU': {'peak': 8141,   'bw': 234.0, 'gflops': gpu_mm_gflops, 'color': GPU_COLOR, 'marker': 's'},
    'TPU': {'peak': 197000, 'bw': 609.0, 'gflops': tpu_mm_gflops, 'color': TPU_COLOR, 'marker': '^'},
}

x_range = np.logspace(np.log10(10), np.log10(5000), 500)

for dev, info in devices.items():
    peak = info['peak']
    bw   = info['bw']
    ridge = peak / bw                       # FLOP/byte at ridge point
    roof  = np.minimum(bw * x_range, peak)
    ax.loglog(x_range, roof, color=info['color'], linewidth=2, label=f'{dev} Roofline')
    ax.axvline(ridge, color=info['color'], linestyle='--', linewidth=1, alpha=0.6)
    ax.scatter(mm_intensity, info['gflops'], color=info['color'],
               marker=info['marker'], s=80, zorder=5, edgecolors='black', linewidths=0.5)

ax.set_xlabel('Arithmetic Intensity (FLOP/byte)', fontsize=13)
ax.set_ylabel('Performance (GFLOPS)', fontsize=13)
ax.set_title('Roofline Model — CPU, GPU, TPU (MatMul)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, which='both', alpha=0.4)
# Extra legend for measured points
scatter_handles = [
    Line2D([0], [0], marker=info['marker'], color='w', markerfacecolor=info['color'],
           markeredgecolor='black', markersize=8, label=f'{dev} measured')
    for dev, info in devices.items()
]
ax.legend(handles=ax.get_legend_handles_labels()[0] + scatter_handles,
          labels=ax.get_legend_handles_labels()[1] + [h.get_label() for h in scatter_handles],
          fontsize=9, loc='upper left')
savefig('01_roofline_plot.png')

# ---------------------------------------------------------------------------
# Figure 2 — MatMul GFLOPS grouped bar chart
# ---------------------------------------------------------------------------
print("Generating figure 02 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
x      = np.arange(len(matmul_sizes))
width  = 0.25
labels = [str(s) for s in matmul_sizes]

bars1 = ax.bar(x - width, cpu_mm_gflops, width, label='CPU', color=CPU_COLOR, edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x,          gpu_mm_gflops, width, label='GPU', color=GPU_COLOR, edgecolor='black', linewidth=0.5)
bars3 = ax.bar(x + width,  tpu_mm_gflops, width, label='TPU', color=TPU_COLOR, edgecolor='black', linewidth=0.5)

ax.set_yscale('log')
ax.set_xticks(x)
ax.set_xticklabels([f'{s}×{s}' for s in matmul_sizes])
ax.set_xlabel('Matrix Size', fontsize=13)
ax.set_ylabel('Performance (GFLOPS, log scale)', fontsize=13)
ax.set_title('Matrix Multiplication Performance (GFLOPS)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.4)
savefig('02_matmul_gflops.png')

# ---------------------------------------------------------------------------
# Figure 3 — Memory Bandwidth
# ---------------------------------------------------------------------------
print("Generating figure 03 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(bw_sizes, cpu_bw, 'o-', color=CPU_COLOR, linewidth=2, markersize=7, label='CPU')
ax.plot(bw_sizes, gpu_bw, 's-', color=GPU_COLOR, linewidth=2, markersize=7, label='GPU')
ax.plot(bw_sizes, tpu_bw, '^-', color=TPU_COLOR, linewidth=2, markersize=7, label='TPU')

ax.axhline(8,   color=CPU_COLOR, linestyle='--', linewidth=1.2, alpha=0.7, label='CPU peak ~8 GB/s')
ax.axhline(320, color=GPU_COLOR, linestyle='--', linewidth=1.2, alpha=0.7, label='GPU peak ~320 GB/s')
ax.axhline(819, color=TPU_COLOR, linestyle='--', linewidth=1.2, alpha=0.7, label='TPU peak ~819 GB/s')

ax.set_xlabel('Transfer Size (MB)', fontsize=13)
ax.set_ylabel('Bandwidth (GB/s)', fontsize=13)
ax.set_title('Memory Bandwidth', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.4)
savefig('03_memory_bandwidth.png')

# ---------------------------------------------------------------------------
# Figure 4 — Precision Benchmark
# ---------------------------------------------------------------------------
print("Generating figure 04 …")
fig, ax = plt.subplots(figsize=FIGSIZE)

all_formats = sorted(set(cpu_prec_fmt + gpu_prec_fmt + tpu_prec_fmt),
                     key=lambda f: ['INT8','FP16','BF16','FP32'].index(f) if f in ['INT8','FP16','BF16','FP32'] else 99)

cpu_dict = dict(zip(cpu_prec_fmt, cpu_prec_gf))
gpu_dict = dict(zip(gpu_prec_fmt, gpu_prec_gf))
tpu_dict = dict(zip(tpu_prec_fmt, tpu_prec_gf))

x = np.arange(len(all_formats))
w = 0.25
cpu_vals = [cpu_dict.get(f, np.nan) for f in all_formats]
gpu_vals = [gpu_dict.get(f, np.nan) for f in all_formats]
tpu_vals = [tpu_dict.get(f, np.nan) for f in all_formats]

ax.bar(x - w, cpu_vals, w, label='CPU', color=CPU_COLOR, edgecolor='black', linewidth=0.5)
ax.bar(x,     gpu_vals, w, label='GPU', color=GPU_COLOR, edgecolor='black', linewidth=0.5)
ax.bar(x + w, tpu_vals, w, label='TPU', color=TPU_COLOR, edgecolor='black', linewidth=0.5)

ax.set_yscale('log')
ax.set_xticks(x)
ax.set_xticklabels(all_formats)
ax.set_xlabel('Precision Format', fontsize=13)
ax.set_ylabel('Performance (GFLOPS, log scale)', fontsize=13)
ax.set_title('Precision Benchmark', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.4)
savefig('04_precision_benchmark.png')

# ---------------------------------------------------------------------------
# Figure 5 — ResNet-50 Inference Throughput
# ---------------------------------------------------------------------------
print("Generating figure 05 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.loglog(cpu_rn_batch, cpu_rn_tp, 'o-', color=CPU_COLOR, linewidth=2, markersize=7, label='CPU')
ax.loglog(gpu_rn_batch, gpu_rn_tp, 's-', color=GPU_COLOR, linewidth=2, markersize=7, label='GPU')
ax.loglog(tpu_rn_batch, tpu_rn_tp, '^-', color=TPU_COLOR, linewidth=2, markersize=7, label='TPU')
ax.set_xlabel('Batch Size (log scale)', fontsize=13)
ax.set_ylabel('Throughput (img/s, log scale)', fontsize=13)
ax.set_title('ResNet-50 Inference Throughput', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, which='both', alpha=0.4)
savefig('05_resnet50_throughput.png')

# ---------------------------------------------------------------------------
# Figure 6 — DistilBERT Inference Throughput
# ---------------------------------------------------------------------------
print("Generating figure 06 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.loglog(cpu_db_batch, cpu_db_tp, 'o-', color=CPU_COLOR, linewidth=2, markersize=7, label='CPU')
ax.loglog(gpu_db_batch, gpu_db_tp, 's-', color=GPU_COLOR, linewidth=2, markersize=7, label='GPU')
ax.loglog(tpu_db_batch, tpu_db_tp, '^-', color=TPU_COLOR, linewidth=2, markersize=7, label='TPU')
ax.set_xlabel('Batch Size (log scale)', fontsize=13)
ax.set_ylabel('Throughput (seq/s, log scale)', fontsize=13)
ax.set_title('DistilBERT Inference Throughput', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, which='both', alpha=0.4)
savefig('06_distilbert_throughput.png')

# ---------------------------------------------------------------------------
# Figure 7 — LSTM Inference Throughput
# ---------------------------------------------------------------------------
print("Generating figure 07 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.loglog(cpu_lstm_batch, cpu_lstm_tp, 'o-', color=CPU_COLOR, linewidth=2, markersize=7, label='CPU')
ax.loglog(gpu_lstm_batch, gpu_lstm_tp, 's-', color=GPU_COLOR, linewidth=2, markersize=7, label='GPU')
ax.loglog(tpu_lstm_batch, tpu_lstm_tp, '^-', color=TPU_COLOR, linewidth=2, markersize=7, label='TPU')
ax.set_xlabel('Batch Size (log scale)', fontsize=13)
ax.set_ylabel('Throughput (seq/s, log scale)', fontsize=13)
ax.set_title('LSTM Inference Throughput', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, which='both', alpha=0.4)
savefig('07_lstm_throughput.png')

# ---------------------------------------------------------------------------
# Figure 8 — Host–Device Transfer Bandwidth
# ---------------------------------------------------------------------------
print("Generating figure 08 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
n_sizes = len(xfer_sizes)
x       = np.arange(n_sizes)
w       = 0.2

ax.bar(x - 1.5*w, gpu_h2d_bw, w, label='GPU H2D', color=GPU_COLOR, edgecolor='black', linewidth=0.5)
ax.bar(x - 0.5*w, gpu_d2h_bw, w, label='GPU D2H', color=GPU_COLOR, edgecolor='black', linewidth=0.5, alpha=0.5, hatch='//')
ax.bar(x + 0.5*w, tpu_h2d_bw, w, label='TPU H2D', color=TPU_COLOR, edgecolor='black', linewidth=0.5)
ax.bar(x + 1.5*w, tpu_d2h_bw, w, label='TPU D2H', color=TPU_COLOR, edgecolor='black', linewidth=0.5, alpha=0.5, hatch='//')

ax.set_xticks(x)
ax.set_xticklabels([f'{s} MB' for s in xfer_sizes])
ax.set_xlabel('Transfer Size', fontsize=13)
ax.set_ylabel('Bandwidth (GB/s)', fontsize=13)
ax.set_title('Host–Device Transfer Bandwidth', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, axis='y', alpha=0.4)
savefig('08_transfer_overhead.png')

# ---------------------------------------------------------------------------
# Figure 9 — Training Throughput (average step time)
# ---------------------------------------------------------------------------
print("Generating figure 09 …")
avg_cpu = np.mean(cpu_train_ms)
avg_gpu = np.mean(gpu_train_ms)
avg_tpu = np.mean(tpu_train_ms)

fig, ax = plt.subplots(figsize=FIGSIZE)
devs    = ['CPU', 'GPU', 'TPU']
avgs    = [avg_cpu, avg_gpu, avg_tpu]
cols    = [CPU_COLOR, GPU_COLOR, TPU_COLOR]

bars = ax.bar(devs, avgs, color=cols, edgecolor='black', linewidth=0.7, width=0.5)
ax.set_yscale('log')
for bar, val in zip(bars, avgs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.15,
            f'{val:.3f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_xlabel('Device', fontsize=13)
ax.set_ylabel('Avg Step Time (ms, log scale)', fontsize=13)
ax.set_title('ResNet-50 Training — Average Step Time (ms)', fontsize=14, fontweight='bold')
ax.grid(True, axis='y', alpha=0.4)
savefig('09_training_throughput.png')

# ---------------------------------------------------------------------------
# Figure 10 — Speedup Summary (horizontal bar)
# ---------------------------------------------------------------------------
print("Generating figure 10 …")
# CPU baselines for each metric
metrics = [
    'MatMul 2048',
    'Bandwidth 1024 MB',
    'ResNet-50 BS=1',
    'DistilBERT BS=8',
    'LSTM BS=8',
    'Training (avg step)',
]
cpu_base = [
    cpu_mm_gflops[matmul_sizes.index(2048)],   # 58.47
    cpu_bw[bw_sizes.index(1024)],              # 4.47
    cpu_rn_tp[cpu_rn_batch.index(1)],          # 4.28
    cpu_db_tp[cpu_db_batch.index(8)],          # 30.44
    cpu_lstm_tp[cpu_lstm_batch.index(8)],       # 66.46
    1 / avg_cpu,                                # throughput proxy
]
gpu_vals_sp = [
    gpu_mm_gflops[matmul_sizes.index(2048)],
    gpu_bw[bw_sizes.index(1024)],
    gpu_rn_tp[gpu_rn_batch.index(1)],
    gpu_db_tp[gpu_db_batch.index(8)],
    gpu_lstm_tp[gpu_lstm_batch.index(8)],
    1 / avg_gpu,
]
tpu_vals_sp = [
    tpu_mm_gflops[matmul_sizes.index(2048)],
    tpu_bw[bw_sizes.index(1024)],
    tpu_rn_tp[tpu_rn_batch.index(1)],
    tpu_db_tp[tpu_db_batch.index(8)],
    tpu_lstm_tp[tpu_lstm_batch.index(8)],
    1 / avg_tpu,
]
gpu_speedup = [g/c for g, c in zip(gpu_vals_sp, cpu_base)]
tpu_speedup = [t/c for t, c in zip(tpu_vals_sp, cpu_base)]

y       = np.arange(len(metrics))
height  = 0.35
fig, ax = plt.subplots(figsize=(11, 6))
bars_g  = ax.barh(y + height/2, gpu_speedup, height, label='GPU/CPU Speedup', color=GPU_COLOR, edgecolor='black', linewidth=0.5)
bars_t  = ax.barh(y - height/2, tpu_speedup, height, label='TPU/CPU Speedup', color=TPU_COLOR, edgecolor='black', linewidth=0.5)

for bar in bars_g:
    ax.text(bar.get_width() + max(gpu_speedup)*0.01, bar.get_y() + bar.get_height()/2,
            f'{bar.get_width():.1f}×', va='center', ha='left', fontsize=9)
for bar in bars_t:
    ax.text(bar.get_width() + max(tpu_speedup)*0.01, bar.get_y() + bar.get_height()/2,
            f'{bar.get_width():.1f}×', va='center', ha='left', fontsize=9)

ax.set_yticks(y)
ax.set_yticklabels(metrics, fontsize=11)
ax.set_xlabel('Speedup over CPU (×)', fontsize=13)
ax.set_title('GPU and TPU Speedup vs CPU', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xscale('log')
ax.grid(True, axis='x', alpha=0.4)
savefig('10_speedup_summary.png')

# ---------------------------------------------------------------------------
# Figure 11 — CPU Thread Count Scaling
# ---------------------------------------------------------------------------
print("Generating figure 11 …")
fig, ax = plt.subplots(figsize=FIGSIZE)
x = np.arange(len(threads_list))
bars = ax.bar([str(t) for t in threads_list], thread_gflops,
              color=CPU_COLOR, edgecolor='black', linewidth=0.7, width=0.4)
for bar, val, ms in zip(bars, thread_gflops, thread_mean_ms):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val} GFLOPS\n({ms} ms)', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylim(0, max(thread_gflops) * 1.25)
ax.set_xlabel('Number of Threads', fontsize=13)
ax.set_ylabel('Performance (GFLOPS)', fontsize=13)
ax.set_title('CPU Thread Count Scaling (MatMul 2048×2048)', fontsize=14, fontweight='bold')
ax.grid(True, axis='y', alpha=0.4)
savefig('11_cpu_thread_scaling.png')

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n=== All 11 figures generated successfully ===")
print(f"Output directory: {OUT_DIR}")
generated = sorted(f for f in os.listdir(OUT_DIR) if f.endswith('.png'))
for i, f in enumerate(generated, 1):
    print(f"  {i:2d}. {f}")
