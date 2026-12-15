"""
embed_images_final.py
Reads the already-generated CA_Project_Report_FINAL_24F-0810.docx,
inserts all benchmark graphs and architecture diagrams at the correct
sections, and re-saves as the same filename.
"""

import os, re, copy
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = r"C:\Users\SMART TECH\OneDrive\Desktop\24F-0810_BS(CS)-5D_CA_Project"
GRAPHS = os.path.join(BASE, "Graphs")
REPORT_IN  = os.path.join(BASE, "CA_Project_Report_FINAL_24F-0810.docx")
REPORT_OUT = os.path.join(BASE, "CA_Project_Report_FINAL_24F-0810.docx")

doc = Document(REPORT_IN)

# ------------------------------------------------------------------
# Helper: insert an image paragraph + caption after paragraph index i
# ------------------------------------------------------------------
def insert_figure(doc, after_idx, img_file, caption_text, width=Inches(5.8)):
    """Insert image + caption after paragraph at after_idx (0-based)."""
    img_path = os.path.join(GRAPHS, img_file)
    if not os.path.exists(img_path):
        print(f"  [SKIP – not found] {img_path}")
        return after_idx

    # -- image paragraph --
    img_para = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    jc = OxmlElement('w:jc')
    jc.set(qn('w:val'), 'center')
    pPr.append(jc)
    img_para.append(pPr)

    # Build run with inline picture
    temp_para = doc.add_paragraph()
    temp_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = temp_para.add_run()
    try:
        run.add_picture(img_path, width=width)
    except Exception as e:
        print(f"  [IMG ERROR] {img_file}: {e}")
        temp_para._element.getparent().remove(temp_para._element)
        return after_idx

    # Move built para element to after target paragraph
    ref_elem = doc.paragraphs[after_idx]._element
    ref_elem.addnext(temp_para._element)

    # -- caption paragraph --
    cap_para = doc.add_paragraph()
    cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = cap_para.add_run(caption_text)
    run2.font.size = Pt(9)
    run2.font.italic = True
    run2.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    # Move caption after image
    temp_para._element.addnext(cap_para._element)

    print(f"  [OK] {img_file} -> after para {after_idx}")
    # We inserted 2 new elements; actual indices shifted but we return
    return after_idx + 2


# ------------------------------------------------------------------
# Find paragraph index by partial heading or text match
# ------------------------------------------------------------------
def find_para_idx(doc, keyword, start=0):
    for i, p in enumerate(doc.paragraphs):
        if i < start:
            continue
        if keyword.lower() in p.text.lower():
            return i
    return -1


# ------------------------------------------------------------------
# Mapping: search keyword → (image filename, caption, insert_after_offset)
# insert_after_offset: how many paragraphs AFTER the found heading
# to place the image (0 = right after heading, 1 = after next para, etc.)
# ------------------------------------------------------------------
insertions = [
    # Architecture diagrams – in Section 2
    ("2.1 cpu", "arch_cpu_xeon.png",
     "Figure A1: Intel Xeon Skylake CPU microarchitecture. The von Neumann out-of-order "
     "pipeline with AVX2 SIMD units is shown. Data flows from DRAM (4.47 GB/s measured) "
     "through L3→L2→L1 caches to the execution ports. Source: adapted from Intel IA-32 "
     "Optimization Reference Manual [1].", 3),

    ("2.2 gpu", "arch_gpu_t4.png",
     "Figure A2: NVIDIA Tesla T4 (Turing TU104) architecture. Each of the 40 SMs contains "
     "four sub-cores with 16 FP32 CUDA cores and 2 Tensor Cores (4×4 FP16/INT8 MAC). "
     "16 GB GDDR6 delivers 234 GB/s measured bandwidth via a 256-bit memory bus. "
     "Source: adapted from NVIDIA Turing GPU Architecture Whitepaper [1].", 3),

    ("2.3 tpu", "arch_tpu_v5e.png",
     "Figure A3: Google TPU v5e systolic-array architecture. Four 128×128 MXUs perform "
     "BF16/INT8 matrix-multiply-accumulate in a wave-flow pattern, maximising data reuse. "
     "16 GB HBM2 delivers 609 GB/s measured bandwidth. Source: adapted from "
     "Jouppi et al. ISCA 2017 [4] and Google Cloud TPU v5e docs [2].", 3),

    # Benchmark result graphs
    ("3.1 insufficient operational intensity", "01_roofline_plot.png",
     "Figure 1: Roofline model for CPU, GPU, and TPU. Points show measured MatMul "
     "performance; dashed verticals mark ridge points. TPU points cross the compute "
     "ceiling at large matrix sizes, confirming compute-bound operation above N=1024.", 5),

    ("5.1 matrix multiplication", "02_matmul_gflops.png",
     "Figure 2: Matrix multiplication GFLOPS (log scale). TPU dominates at large sizes "
     "due to full systolic-array utilisation above its ridge point (323 FLOP/byte).", 5),

    ("5.2 memory bandwidth", "03_memory_bandwidth.png",
     "Figure 3: Memory bandwidth comparison. Dashed lines show theoretical peak for each "
     "device. GPU and TPU both approach 73-74 % of their respective theoretical peaks.", 5),

    ("5.3 numerical precision", "04_precision_benchmark.png",
     "Figure 4: Precision benchmark (log scale). CPU FP16/BF16 bars are barely visible "
     "because the Xeon lacks FP16 hardware acceleration (~134× slowdown). "
     "GPU FP16 dominates via Tensor Core acceleration.", 5),

    ("5.4 host-device transfer", "08_transfer_overhead.png",
     "Figure 5: Host–device transfer bandwidth for GPU and TPU. GPU D2H is 3.4× slower "
     "than H2D due to PCIe asymmetry. TPU shows more symmetric H2D/D2H performance "
     "over its inter-chip interconnect.", 5),

    ("5.5 resnet", "05_resnet50_throughput.png",
     "Figure 6: ResNet-50 inference throughput (img/s, log scale). "
     "Note: TPU used a JAX SimpleCNN proxy — results illustrate architectural trends. "
     "GPU throughput scales ~5.6× from batch 1 to 32.", 5),

    ("5.6 distilbert", "06_distilbert_throughput.png",
     "Figure 7: DistilBERT inference throughput (samples/s). GPU Tensor Core acceleration "
     "of attention dot-products yields a 12.7× throughput gain from batch 1 to 32. "
     "CPU scaling is limited to 1.3× over the same range.", 5),

    ("5.7 lstm", "07_lstm_throughput.png",
     "Figure 8: LSTM inference throughput. Sequential hidden-state dependencies limit "
     "parallelism on all devices. GPU still achieves 15.5× improvement at batch 32 vs CPU.", 5),

    ("5.8 training", "09_training_throughput.png",
     "Figure 9: ResNet-50 training — average total step time (ms, log scale). "
     "GPU is 64.7× faster than CPU. Backward pass accounts for ~67 % of total step time "
     "on both devices due to gradient accumulation across all layers.", 5),

    ("6.7 original research question", "10_speedup_summary.png",
     "Figure 10: GPU and TPU speedup vs CPU across workloads. TPU advantage grows "
     "dramatically with operational intensity — confirming the Li et al. (2021) thesis.", 5),

    ("4.9 additional profiling", "11_cpu_thread_scaling.png",
     "Figure 11: CPU thread-count scaling for MatMul 2048×2048 "
     "(torch.set_num_threads). HyperThreading gives a 1.42× speedup from 1→2 threads; "
     "adding a 4th thread provides no further gain because only 1 physical core exists.", 5),
]

# ------------------------------------------------------------------
# Execute insertions from BOTTOM to TOP so indices stay valid
# (each insertion shifts later paragraphs down)
# ------------------------------------------------------------------
print(f"\nTotal paragraphs in document: {len(doc.paragraphs)}")
print(f"Planned insertions: {len(insertions)}\n")

# Collect (index, img, caption) tuples first
to_insert = []
for keyword, img, caption, offset in insertions:
    idx = find_para_idx(doc, keyword)
    if idx == -1:
        print(f"  [NOT FOUND] keyword='{keyword}'")
        continue
    target_idx = min(idx + offset, len(doc.paragraphs) - 1)
    to_insert.append((target_idx, img, caption))
    print(f"  Found '{keyword}' at para {idx} -> insert after {target_idx}")

# Sort descending so top insertions don't shift later ones
to_insert.sort(key=lambda x: x[0], reverse=True)

for target_idx, img, caption in to_insert:
    insert_figure(doc, target_idx, img, caption)

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
doc.save(REPORT_OUT)
print(f"\n[SAVED] {REPORT_OUT}")
print(f"   Final paragraph count: {len(doc.paragraphs)}")

# Count pictures
pic_count = sum(1 for p in doc.paragraphs if 'graphic' in p._element.xml)
print(f"   Inline graphics: {pic_count}")
