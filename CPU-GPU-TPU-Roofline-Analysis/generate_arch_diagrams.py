import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

graphs_dir = r"C:\Users\SMART TECH\OneDrive\Desktop\24F-0810_BS(CS)-5D_CA_Project\Graphs"
os.makedirs(graphs_dir, exist_ok=True)

# -------------------------------------------------------------
# 1. CPU ARCHITECTURE DIAGRAM (Intel Xeon @ 2.20 GHz)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Title & Citation
ax.text(50, 96, "Figure 1A: Intel Xeon Skylake Microarchitecture (Colab CPU)", 
        ha='center', va='center', fontsize=12, fontweight='bold', color='#1A365D')
ax.text(50, 92, "Citation: Adapted from Intel 64 and IA-32 Architectures Optimization Reference Manual", 
        ha='center', va='center', fontsize=8.5, fontstyle='italic', color='#4A5568')

# Outer Chip Boundary
chip_box = patches.FancyBboxPatch((4, 6), 92, 82, boxstyle="round,pad=1.5", 
                                  facecolor='#F7FAFC', edgecolor='#2B6CB0', linewidth=2)
ax.add_patch(chip_box)
ax.text(6, 85, "Single Physical Core (2 Logical Threads via HyperThreading)", 
        fontsize=9, fontweight='bold', color='#2B6CB0')

# Front-End Box
fe_box = patches.FancyBboxPatch((8, 68), 84, 14, boxstyle="round,pad=0.8", 
                                facecolor='#EBF8FF', edgecolor='#3182CE', linewidth=1.5)
ax.add_patch(fe_box)
ax.text(50, 78, "Instruction Front-End (Fetch, Decode, Micro-op Queue)", 
        ha='center', va='center', fontsize=9.5, fontweight='bold', color='#2C5282')
ax.text(20, 72, "Branch Predictor\n& Target Buffer", ha='center', va='center', fontsize=8, color='#2D3748')
ax.text(50, 72, "4-Way Instruction Decoder\n(Translates x86 to Micro-ops)", ha='center', va='center', fontsize=8, color='#2D3748')
ax.text(80, 72, "Micro-op Queue & DSB\n(Decoded Stream Buffer)", ha='center', va='center', fontsize=8, color='#2D3748')

# Out-of-Order Engine Box
ooo_box = patches.FancyBboxPatch((8, 48), 84, 16, boxstyle="round,pad=0.8", 
                                 facecolor='#FEFCBF', edgecolor='#D69E2E', linewidth=1.5)
ax.add_patch(ooo_box)
ax.text(50, 60.5, "Out-of-Order Execution Engine & Scheduler", 
        ha='center', va='center', fontsize=9.5, fontweight='bold', color='#744210')

# Execution Ports & Units
ports = [
    ("Port 0\nAVX2 / FMA\nInteger ALU", 16),
    ("Port 1\nAVX2 / FMA\nInteger ALU", 33),
    ("Port 5\nAVX2 Shuffle\nVector Logic", 50),
    ("Port 2/3\nLoad AGU\n(Read Ops)", 67),
    ("Port 4/7\nStore AGU\n(Write Ops)", 84)
]
for text, xpos in ports:
    pbox = patches.FancyBboxPatch((xpos-7.5, 49.5), 15, 8.5, boxstyle="round,pad=0.4",
                                  facecolor='#FFF', edgecolor='#B7791F', linewidth=1)
    ax.add_patch(pbox)
    ax.text(xpos, 53.7, text, ha='center', va='center', fontsize=7, color='#2D3748')

# Memory Hierarchy Layers
# L1 Caches
l1i_box = patches.FancyBboxPatch((8, 35), 40, 9, boxstyle="round,pad=0.5", 
                                 facecolor='#E2E8F0', edgecolor='#718096', linewidth=1.2)
ax.add_patch(l1i_box)
ax.text(28, 39.5, "32 KB L1 Instruction Cache\n(8-way set associative)", 
        ha='center', va='center', fontsize=8, color='#1A202C')

l1d_box = patches.FancyBboxPatch((52, 35), 40, 9, boxstyle="round,pad=0.5", 
                                 facecolor='#E2E8F0', edgecolor='#718096', linewidth=1.2)
ax.add_patch(l1d_box)
ax.text(72, 39.5, "32 KB L1 Data Cache (8-way)\nLoad/Store Bandwidth: 64B/cycle", 
        ha='center', va='center', fontsize=8, color='#1A202C')

# L2 Cache
l2_box = patches.FancyBboxPatch((8, 24), 84, 8, boxstyle="round,pad=0.5", 
                                facecolor='#CBD5E0', edgecolor='#4A5568', linewidth=1.2)
ax.add_patch(l2_box)
ax.text(50, 28, "1 MB Dedicated L2 Cache per Core (16-way set associative, ~14 cycle latency)", 
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1A202C')

# L3 Shared Cache
l3_box = patches.FancyBboxPatch((8, 14), 84, 7.5, boxstyle="round,pad=0.5", 
                                facecolor='#A0AEC0', edgecolor='#2D3748', linewidth=1.2)
ax.add_patch(l3_box)
ax.text(50, 17.7, "39 MB Shared L3 Cache (LLC - Last Level Cache, ~50-70 cycle latency)", 
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#FFF')

# System Memory
dram_box = patches.FancyBboxPatch((8, 4), 84, 7, boxstyle="round,pad=0.5", 
                                  facecolor='#ED8936', edgecolor='#C05621', linewidth=1.5)
ax.add_patch(dram_box)
ax.text(50, 7.5, "12.7 GB DDR4 System DRAM (Dual-Channel, Measured BW: 4.47-5.18 GB/s in Colab VM)", 
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#FFF')

# Connection Arrows
arrow_style = dict(facecolor='#4A5568', edgecolor='#4A5568', width=1.5, headwidth=6, headlength=6)
ax.annotate('', xy=(50, 68), xytext=(50, 64), arrowprops=arrow_style)
ax.annotate('', xy=(50, 48), xytext=(50, 44), arrowprops=arrow_style)
ax.annotate('', xy=(50, 35), xytext=(50, 32), arrowprops=arrow_style)
ax.annotate('', xy=(50, 24), xytext=(50, 21.5), arrowprops=arrow_style)
ax.annotate('', xy=(50, 14), xytext=(50, 11), arrowprops=arrow_style)

plt.tight_layout()
cpu_path = os.path.join(graphs_dir, "arch_cpu_xeon.png")
plt.savefig(cpu_path)
plt.close()
print("Saved:", cpu_path)

# -------------------------------------------------------------
# 2. GPU ARCHITECTURE DIAGRAM (NVIDIA Tesla T4 - Turing TU104)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Title & Citation
ax.text(50, 96, "Figure 1B: NVIDIA Tesla T4 (Turing TU104) Architecture", 
        ha='center', va='center', fontsize=12, fontweight='bold', color='#1A365D')
ax.text(50, 92, "Citation: Adapted from NVIDIA Turing GPU Architecture Whitepaper (WP-09183-001_v01, 2018)", 
        ha='center', va='center', fontsize=8.5, fontstyle='italic', color='#4A5568')

# Outer Chip Boundary
chip_box = patches.FancyBboxPatch((4, 6), 92, 82, boxstyle="round,pad=1.5", 
                                  facecolor='#F7FAFC', edgecolor='#2F855A', linewidth=2)
ax.add_patch(chip_box)
ax.text(6, 85, "NVIDIA Turing TU104 GPU (40 Streaming Multiprocessors, 2560 CUDA Cores, 320 Tensor Cores)", 
        fontsize=9, fontweight='bold', color='#2F855A')

# Host Interface
ax.text(50, 80, "PCIe 3.0 x16 Host Interface (Host-to-Device: 4.45 GB/s, Device-to-Host: 1.44 GB/s Measured)", 
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2D3748',
        bbox=dict(boxstyle="round,pad=0.4", facecolor='#E2E8F0', edgecolor='#718096'))

# Representative SM Details Box
sm_outer = patches.FancyBboxPatch((8, 38), 84, 38, boxstyle="round,pad=1.0", 
                                  facecolor='#F0FFF4', edgecolor='#38A169', linewidth=1.5)
ax.add_patch(sm_outer)
ax.text(50, 73, "Streaming Multiprocessor (SM) Microarchitecture (x40 SMs on T4)", 
        ha='center', va='center', fontsize=10, fontweight='bold', color='#22543D')

# 4 Sub-cores inside SM
for idx in range(4):
    bx = 11 + idx * 20.5
    sub_box = patches.FancyBboxPatch((bx, 45), 19, 25, boxstyle="round,pad=0.5", 
                                     facecolor='#FFF', edgecolor='#48BB78', linewidth=1)
    ax.add_patch(sub_box)
    ax.text(bx+9.5, 68, f"Sub-Core {idx+1}", ha='center', va='center', fontsize=8, fontweight='bold', color='#276749')
    ax.text(bx+9.5, 64, "Warp Scheduler\n& Dispatch Unit", ha='center', va='center', fontsize=6.5, color='#4A5568')
    ax.text(bx+9.5, 59.5, "64 KB Register File", ha='center', va='center', fontsize=6.5, color='#2D3748')
    ax.text(bx+9.5, 55, "16x FP32 Cores\n16x INT32 Cores", ha='center', va='center', fontsize=6.5, fontweight='bold', color='#2B6CB0')
    ax.text(bx+9.5, 49.5, "2x Turing Tensor Cores\n(4x4 FP16/INT8 MMA)", ha='center', va='center', fontsize=6.5, fontweight='bold', color='#C53030')

# Unified L1 / Shared Memory
l1_sm = patches.FancyBboxPatch((11, 39.5), 78, 4.5, boxstyle="round,pad=0.4", 
                               facecolor='#C6F6D5', edgecolor='#2F855A', linewidth=1)
ax.add_patch(l1_sm)
ax.text(50, 41.7, "96 KB Configurable Shared Memory & L1 Data Cache per SM", 
        ha='center', va='center', fontsize=8, fontweight='bold', color='#22543D')

# 4 MB L2 Cache
l2_box = patches.FancyBboxPatch((8, 26), 84, 8, boxstyle="round,pad=0.5", 
                                facecolor='#CBD5E0', edgecolor='#4A5568', linewidth=1.2)
ax.add_patch(l2_box)
ax.text(50, 30, "4 MB High-Bandwidth Shared L2 Cache (Interconnect Hub)", 
        ha='center', va='center', fontsize=9, fontweight='bold', color='#1A202C')

# GDDR6 Memory Subsystem
mem_box = patches.FancyBboxPatch((8, 14), 84, 9, boxstyle="round,pad=0.5", 
                                 facecolor='#319795', edgecolor='#234E52', linewidth=1.5)
ax.add_patch(mem_box)
ax.text(50, 18.5, "8x 32-bit Memory Controllers (256-bit Wide Bus) | 16 GB GDDR6 Memory", 
        ha='center', va='center', fontsize=9, fontweight='bold', color='#FFF')
ax.text(50, 15, "Theoretical Peak: 320 GB/s  |  Measured Bandwidth: 230-234 GB/s (73% efficiency)", 
        ha='center', va='center', fontsize=7.5, color='#E6FFFA')

# Arrows
ax.annotate('', xy=(50, 38), xytext=(50, 34), arrowprops=arrow_style)
ax.annotate('', xy=(50, 26), xytext=(50, 23), arrowprops=arrow_style)

plt.tight_layout()
gpu_path = os.path.join(graphs_dir, "arch_gpu_t4.png")
plt.savefig(gpu_path)
plt.close()
print("Saved:", gpu_path)

# -------------------------------------------------------------
# 3. TPU ARCHITECTURE DIAGRAM (Google TPU v5e)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.5), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Title & Citation
ax.text(50, 96, "Figure 1C: Google TPU v5e TensorCore & Systolic Array Architecture", 
        ha='center', va='center', fontsize=12, fontweight='bold', color='#1A365D')
ax.text(50, 92, "Citation: Adapted from Jouppi et al. (ISCA 2017) & Google Cloud TPU v5e Documentation (2023)", 
        ha='center', va='center', fontsize=8.5, fontstyle='italic', color='#4A5568')

# Outer Chip Boundary
chip_box = patches.FancyBboxPatch((4, 6), 92, 82, boxstyle="round,pad=1.5", 
                                  facecolor='#F7FAFC', edgecolor='#975A16', linewidth=2)
ax.add_patch(chip_box)
ax.text(6, 85, "Google TPU v5e Single Chip (1 TensorCore, 4 MXUs, 197 TFLOPS BF16 Peak)", 
        fontsize=9, fontweight='bold', color='#975A16')

# Interconnect / Host
ax.text(50, 80, "Inter-Chip Interconnect (ICI) & Host DMA Interface (H2D: ~7.8 GB/s Measured)", 
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2D3748',
        bbox=dict(boxstyle="round,pad=0.4", facecolor='#E2E8F0', edgecolor='#718096'))

# Systolic Array / MXU Box
mxu_outer = patches.FancyBboxPatch((8, 41), 58, 35, boxstyle="round,pad=1.0", 
                                  facecolor='#FFFAF0', edgecolor='#DD6B20', linewidth=1.5)
ax.add_patch(mxu_outer)
ax.text(37, 73.5, "Matrix Multiply Engine (4x 128x128 Systolic MXUs)", 
        ha='center', va='center', fontsize=9.5, fontweight='bold', color='#9C4221')

# 4 MXU blocks
mxu_positions = [(13, 58), (38, 58), (13, 44), (38, 44)]
for i, (mx, my) in enumerate(mxu_positions):
    mbox = patches.FancyBboxPatch((mx, my), 22, 11, boxstyle="round,pad=0.4", 
                                  facecolor='#FEEBC8', edgecolor='#C05621', linewidth=1)
    ax.add_patch(mbox)
    ax.text(mx+11, my+7, f"MXU #{i+1} (Systolic)", ha='center', va='center', fontsize=7.5, fontweight='bold', color='#7B341E')
    ax.text(mx+11, my+3, "128x128 MAC Grid\n(BF16 / INT8 Native)", ha='center', va='center', fontsize=6.5, color='#4A5568')

# Vector & Scalar Unit Box
vpu_box = patches.FancyBboxPatch((70, 52), 22, 24, boxstyle="round,pad=0.8", 
                                facecolor='#EBF8FF', edgecolor='#3182CE', linewidth=1.5)
ax.add_patch(vpu_box)
ax.text(81, 72, "Vector Unit (VPU)", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2B6CB0')
ax.text(81, 64, "Element-wise Ops\n(ReLU, GELU, Add)\nBatch Normalization\nSoftmax Activation", 
        ha='center', va='center', fontsize=6.8, color='#2D3748')
ax.text(81, 55, "Scalar Core (Control)", ha='center', va='center', fontsize=7.5, fontweight='bold', color='#4A5568')

# Unified Buffer (SRAM Scratchpad)
ub_box = patches.FancyBboxPatch((8, 27), 84, 11, boxstyle="round,pad=0.5", 
                                facecolor='#FEFCBF', edgecolor='#B7791F', linewidth=1.2)
ax.add_patch(ub_box)
ax.text(50, 34, "Unified Buffer (UB) -- On-Chip SRAM (Software-Managed Scratchpad, ~16 MB)", 
        ha='center', va='center', fontsize=9, fontweight='bold', color='#744210')
ax.text(50, 29.5, "High-Bandwidth Low-Latency Internal Routing between MXUs, VPU, and Memory Controller", 
        ha='center', va='center', fontsize=7.5, color='#4A5568')

# High Bandwidth Memory (HBM2)
hbm_box = patches.FancyBboxPatch((8, 14), 84, 10, boxstyle="round,pad=0.5", 
                                 facecolor='#805AD5', edgecolor='#553C9A', linewidth=1.5)
ax.add_patch(hbm_box)
ax.text(50, 20, "16 GB High Bandwidth Memory (HBM2) 3D-Stacked Subsystem", 
        ha='center', va='center', fontsize=9.5, fontweight='bold', color='#FFF')
ax.text(50, 16, "Theoretical Peak: 819 GB/s  |  Measured Bandwidth: 603-609 GB/s (74% efficiency)", 
        ha='center', va='center', fontsize=8, color='#E9D8FD')

# Arrows
ax.annotate('', xy=(50, 41), xytext=(50, 38), arrowprops=arrow_style)
ax.annotate('', xy=(50, 27), xytext=(50, 24), arrowprops=arrow_style)

plt.tight_layout()
tpu_path = os.path.join(graphs_dir, "arch_tpu_v5e.png")
plt.savefig(tpu_path)
plt.close()
print("Saved:", tpu_path)
print("All 3 architecture diagrams generated successfully!")
