"""
Generate a world-class, publication-grade architecture diagram for Wave-CompGAN.
Flawless vector aesthetics, zero line/text intersections, explicit 2D Haar IDWT reconstruction,
and publication-ready typography for IEEE Transactions on Medical Imaging (TMI).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from PIL import Image

def create_publication_diagram(save_path='outputs/wave_compgan_architecture.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 1. Load real CT slices for input/output thumbnails
    comp_img_path = 'outputs/best_model_comparisons/comparison_01.png'
    if os.path.exists(comp_img_path):
        comp = Image.open(comp_img_path)
        w, h = comp.size
        pw = w // 4
        # Crop slices (removing any title text at top 10%)
        noisy_slice = comp.crop((0, int(h * 0.1), pw, h))
        clean_slice = comp.crop((pw, int(h * 0.1), pw * 2, h))
        gt_slice = comp.crop((pw * 2, int(h * 0.1), pw * 3, h))
        # Compute residual noise from noisy and clean
        n_arr = np.array(noisy_slice.convert('L'), dtype=float)
        c_arr = np.array(clean_slice.convert('L'), dtype=float)
        diff = np.abs(n_arr - c_arr)
        diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8) * 255.0
        noise_slice = Image.fromarray(diff.astype(np.uint8))
    else:
        # Fallback synthetic slices if file missing
        noisy_slice = Image.fromarray(np.random.randint(50, 200, (256, 256), dtype=np.uint8))
        clean_slice = Image.fromarray(np.random.randint(50, 200, (256, 256), dtype=np.uint8))
        noise_slice = Image.fromarray(np.random.randint(50, 200, (256, 256), dtype=np.uint8))

    # Canvas dimensions: 26.0 x 12.5 (expanded for perfect breathing room)
    fig = plt.figure(figsize=(26, 12.5), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 12.5)
    ax.axis('off')

    # Background canvas: clean pure white
    ax.fill_between([0, 26], [0, 0], [12.5, 12.5], color='#FFFFFF')

    # Color Palette (IEEE TMI / Nature Medicine grade)
    c_enc = '#1D4ED8'        # Royal Blue
    c_enc_bg = '#EFF6FF'     # Soft Blue Fill
    c_dec_clean = '#059669'  # Emerald Green
    c_dec_clean_bg = '#ECFDF5'
    c_dec_noise = '#7C3AED'  # Violet Purple
    c_dec_noise_bg = '#F5F3FF'
    c_dwt = '#D97706'        # Amber Orange
    c_dwt_bg = '#FFFBEB'
    c_dag = '#DC2626'        # Crimson Red
    c_dag_bg = '#FEF2F2'
    c_disc = '#475569'       # Slate Gray
    c_disc_bg = '#F8FAFC'
    c_text_dark = '#0F172A'
    c_text_muted = '#475569'

    # Helper function: draw rounded card
    def draw_card(x, y, w, h, bg_color, border_color='#CBD5E1', rad=0.22, lw=1.5, zorder=1):
        box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                             facecolor=bg_color, edgecolor=border_color, linewidth=lw, zorder=zorder)
        ax.add_patch(box)
        return box

    # Helper function: draw connection arrow
    def draw_arrow(x1, y1, x2, y2, color='#64748B', lw=2.0, zorder=5):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14, zorder=zorder))

    # =========================================================================
    # 1. OUTER FRAME & HEADER BANNER
    # =========================================================================
    draw_card(0.4, 0.4, 25.2, 11.7, '#FFFFFF', border_color='#E2E8F0', rad=0.35, lw=1.6)
    
    # Title & Subtitle
    ax.text(13.0, 11.65, "Wave-CompGAN: Wavelet-Domain Complementary Generative Adversarial Network",
            ha='center', va='center', fontsize=20, fontweight='bold', color=c_text_dark)
    ax.text(13.0, 11.32, "Dual-Head Complementary Restoration with 2D Haar DWT Bottleneck & Directional High-Frequency Attention",
            ha='center', va='center', fontsize=12, fontstyle='italic', color=c_text_muted)

    # =========================================================================
    # 2. MAIN STAGE BACKDROPS
    # =========================================================================
    # Stage 1: Input (y: 3.7 to 9.2, h=5.5)
    draw_card(0.7, 3.7, 2.5, 5.5, '#F8FAFC', border_color='#E2E8F0', rad=0.22)
    ax.text(1.95, 8.85, "STAGE 1", ha='center', va='center', fontsize=10, fontweight='bold', color='#64748B')
    ax.text(1.95, 8.55, "Low-Dose Input", ha='center', va='center', fontsize=11.5, fontweight='bold', color=c_text_dark)

    # Stage 2: Encoder (y: 3.7 to 9.2, h=5.5)
    draw_card(3.5, 3.7, 4.4, 5.5, c_enc_bg, border_color='#BFDBFE', rad=0.22)
    ax.text(5.7, 8.85, "STAGE 2: MULTI-SCALE ENCODER", ha='center', va='center', fontsize=9.5, fontweight='bold', color=c_enc)
    ax.text(5.7, 8.55, "U-Net Hierarchical Downsampling", ha='center', va='center', fontsize=11.5, fontweight='bold', color=c_text_dark)

    # Stage 3: Wavelet Bottleneck + DAG (y: 1.0 to 9.2, h=8.2)
    draw_card(8.2, 1.0, 8.7, 8.2, c_dwt_bg, border_color='#FDE68A', rad=0.22)
    ax.text(12.55, 8.85, "STAGE 3: 2D HAAR DWT BOTTLENECK & DIRECTIONAL ATTENTION GATE (DAG)",
            ha='center', va='center', fontsize=9.5, fontweight='bold', color=c_dwt)
    ax.text(12.55, 8.55, "Orthonormal Subband Frequency Decoupling (LL / LH / HL / HH)",
            ha='center', va='center', fontsize=11.5, fontweight='bold', color=c_text_dark)

    # Stage 4: Dual Decoders (y: 3.7 to 9.2, h=5.5)
    draw_card(17.2, 3.7, 5.3, 5.5, '#F8FAFC', border_color='#E2E8F0', rad=0.22)
    ax.text(19.85, 8.85, "STAGE 4: SYMMETRICAL DUAL DECODERS", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#475569')
    ax.text(19.85, 8.55, "Skip-Connected Synthesis", ha='center', va='center', fontsize=11.5, fontweight='bold', color=c_text_dark)

    # Stage 5: Dual Heads (y: 3.7 to 9.2, h=5.5)
    draw_card(22.8, 3.7, 2.5, 5.5, '#F8FAFC', border_color='#E2E8F0', rad=0.22)
    ax.text(24.05, 8.85, "STAGE 5", ha='center', va='center', fontsize=10, fontweight='bold', color='#64748B')
    ax.text(24.05, 8.55, "Dual Outputs", ha='center', va='center', fontsize=11.5, fontweight='bold', color=c_text_dark)

    # =========================================================================
    # 3. STAGE 1: INPUT CT SLICE EMBEDDING
    # =========================================================================
    ax_in = fig.add_axes([0.042, 0.44, 0.082, 0.25])
    ax_in.imshow(noisy_slice, cmap='gray')
    ax_in.axis('off')
    
    draw_card(0.9, 3.9, 2.1, 0.85, '#FFFFFF', border_color='#CBD5E1', rad=0.15)
    ax.text(1.95, 4.45, r"$I_{\mathrm{noisy}} \in \mathbb{R}^{B \times 1 \times 128 \times 128}$", ha='center', va='center', fontsize=9.2, fontweight='bold', color=c_text_dark)
    ax.text(1.95, 4.15, "Photon Noise & Streaks", ha='center', va='center', fontsize=7.8, color='#EF4444')

    draw_arrow(3.0, 6.1, 3.65, 6.1, color=c_enc, lw=2.5)

    # =========================================================================
    # 4. STAGE 2: ENCODER HIERARCHY (E1 to E4)
    # =========================================================================
    enc_blocks = [
        {"name": "E1", "skip": "→ D4", "shape": "B×16×128×128", "desc": "Conv 3×3 + LReLU", "x": 3.75, "y": 4.8, "w": 0.85, "h": 2.6},
        {"name": "E2", "skip": "→ D3", "shape": "B×32×64×64",   "desc": "MaxPool + Conv",  "x": 4.85, "y": 5.0, "w": 0.85, "h": 2.2},
        {"name": "E3", "skip": "→ D2", "shape": "B×64×32×32",   "desc": "MaxPool + Conv",  "x": 5.95, "y": 5.2, "w": 0.85, "h": 1.8},
        {"name": "E4", "skip": "",     "shape": "B×128×16×16",  "desc": "MaxPool + Conv",  "x": 7.05, "y": 5.4, "w": 0.85, "h": 1.4},
    ]

    for i, b in enumerate(enc_blocks):
        draw_card(b["x"], b["y"], b["w"], b["h"], c_enc, border_color='#1D4ED8', rad=0.15, zorder=3)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.35, b["name"], ha='center', va='center', fontsize=11, fontweight='bold', color='#FFFFFF', zorder=4)
        if b["skip"]:
            ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.65, f"[{b['skip']}]", ha='center', va='center', fontsize=7.2, fontweight='bold', color='#BFDBFE', zorder=4)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"]/2 - (0.15 if b["skip"] else 0), b["shape"].replace("×", r"$\times$"), ha='center', va='center', fontsize=7.2, color='#E0E7FF', zorder=4, rotation=90 if b["h"]>2.0 else 0)
        ax.text(b["x"] + b["w"]/2, b["y"] - 0.25, b["desc"], ha='center', va='center', fontsize=7.0, color=c_text_muted)
        
        if i < len(enc_blocks) - 1:
            draw_arrow(b["x"] + b["w"], b["y"] + b["h"]/2, enc_blocks[i+1]["x"], enc_blocks[i+1]["y"] + enc_blocks[i+1]["h"]/2, color=c_enc, lw=2.0)

    # Arrow E4 -> Bottleneck
    draw_arrow(7.9, 6.1, 8.4, 6.1, color=c_dwt, lw=2.5)

    # =========================================================================
    # 5. STAGE 3: WAVELET BOTTLENECK & DIRECTIONAL ATTENTION GATE (DAG)
    # =========================================================================
    # Bottleneck input card
    draw_card(8.4, 5.25, 1.3, 1.7, '#FEF3C7', border_color=c_dwt, rad=0.15)
    ax.text(9.05, 6.65, "Bottleneck", ha='center', va='center', fontsize=9.5, fontweight='bold', color=c_dwt)
    ax.text(9.05, 6.15, r"$B \times 128$", ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_text_dark)
    ax.text(9.05, 5.75, r"$\times 16 \times 16$", ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_text_dark)
    ax.text(9.05, 5.45, "Feature Map", ha='center', va='center', fontsize=7.2, color=c_text_muted)

    # 2D Haar DWT Block
    draw_card(9.95, 5.35, 1.25, 1.5, '#F59E0B', border_color='#B45309', rad=0.15)
    ax.text(10.575, 6.55, "2D Haar", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#FFFFFF')
    ax.text(10.575, 6.15, "DWT", ha='center', va='center', fontsize=11.5, fontweight='bold', color='#FFFFFF')
    ax.text(10.575, 5.7, "Orthogonal", ha='center', va='center', fontsize=7.2, color='#FEF3C7')

    draw_arrow(9.7, 6.1, 9.95, 6.1, color=c_dwt, lw=2.5)

    # DWT 4 Subbands Breakdown
    # LL Subband (Low frequency)
    draw_card(11.45, 6.95, 1.4, 1.25, '#DBEAFE', border_color='#3B82F6', rad=0.12)
    ax.text(12.15, 7.85, "LL Subband", ha='center', va='center', fontsize=9.2, fontweight='bold', color='#1D4ED8')
    ax.text(12.15, 7.5, r"Coarse Anatomy", ha='center', va='center', fontsize=7.2, color='#1E40AF')
    ax.text(12.15, 7.2, r"$B \times 128 \times 8 \times 8$", ha='center', va='center', fontsize=7.2, fontweight='bold', color=c_text_dark)

    # High-Frequency Subbands (LH, HL, HH)
    hf_boxes = [
        {"name": "LH Subband", "sub": "Horizontal Detail", "color": '#ECFDF5', "border": '#10B981', "y": 5.55},
        {"name": "HL Subband", "sub": "Vertical Detail",   "color": '#F5F3FF', "border": '#8B5CF6', "y": 4.25},
        {"name": "HH Subband", "sub": "Diagonal Mottle",   "color": '#FFF1F2', "border": '#F43F5E', "y": 2.95},
    ]
    for hf in hf_boxes:
        draw_card(11.45, hf["y"], 1.4, 1.2, hf["color"], border_color=hf["border"], rad=0.12)
        ax.text(12.15, hf["y"] + 0.9, hf["name"], ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_text_dark)
        ax.text(12.15, hf["y"] + 0.6, hf["sub"], ha='center', va='center', fontsize=7.2, color=c_text_muted)
        ax.text(12.15, hf["y"] + 0.28, r"$B \times 128 \times 8 \times 8$", ha='center', va='center', fontsize=7.2, fontweight='bold', color=c_text_dark)

    # Arrows from DWT to 4 subbands
    draw_arrow(11.2, 6.4, 11.45, 7.55, color='#3B82F6', lw=1.5)
    draw_arrow(11.2, 6.1, 11.45, 6.15, color='#10B981', lw=1.5)
    draw_arrow(11.2, 5.9, 11.45, 4.85, color='#8B5CF6', lw=1.5)
    draw_arrow(11.2, 5.6, 11.45, 3.55, color='#F43F5E', lw=1.5)

    # Directional Attention Gate (DAG) Enclosure
    draw_card(13.2, 2.3, 2.05, 5.2, c_dag_bg, border_color=c_dag, rad=0.2)
    ax.text(14.225, 7.25, "Directional Attention Gate", ha='center', va='center', fontsize=9.2, fontweight='bold', color=c_dag)
    ax.text(14.225, 7.0, "(DAG Recalibration)", ha='center', va='center', fontsize=7.8, fontstyle='italic', color=c_dag)

    # Concat input into DAG
    draw_arrow(12.85, 4.85, 13.2, 4.85, color=c_dag, lw=2.0)
    ax.text(13.02, 5.05, r"$\mathbf{F}_{\mathrm{HF}}$", ha='center', va='center', fontsize=8.5, fontweight='bold', color=c_dag)

    # Inner DAG operations
    # 1. Clean Gating Output Block (Top of DAG) -> directly aligned with Clean IDWT!
    draw_card(13.35, 5.65, 1.75, 1.15, '#FFFFFF', border_color='#059669', rad=0.1)
    ax.text(14.225, 6.55, "Clean High-Freq Gating", ha='center', va='center', fontsize=7.8, fontweight='bold', color=c_dec_clean)
    ax.text(14.225, 6.2, r"$\mathbf{F}_{\mathrm{clean}} = \mathbf{F}_{\mathrm{HF}} \odot \mathbf{M}_{\mathrm{sp}}$", ha='center', va='center', fontsize=7.5, color=c_dec_clean, fontweight='bold')
    ax.text(14.225, 5.85, r"$B \times 384 \times 8 \times 8$", ha='center', va='center', fontsize=6.8, color=c_text_muted)

    # 2. Middle: Channel & Spatial Recalibration Logic
    draw_card(13.35, 4.05, 1.75, 1.45, '#FFFFFF', border_color='#FCA5A5', rad=0.1)
    ax.text(14.225, 5.25, "Attention Mechanism", ha='center', va='center', fontsize=8.0, fontweight='bold', color=c_text_dark)
    ax.text(14.225, 4.9, r"$\mathbf{w}_{\mathrm{ch}} = \sigma(\mathbf{W}_2 \cdot \mathrm{LReLU}(\mathbf{W}_1 \cdot \mathrm{GAP}))$", ha='center', va='center', fontsize=6.8, color=c_dag)
    ax.text(14.225, 4.55, r"$\mathbf{M}_{\mathrm{sp}} = \sigma(\mathrm{Conv}_{1\times1}(\mathrm{Conv}_{3\times3}))$", ha='center', va='center', fontsize=7.0, color=c_dag)
    ax.text(14.225, 4.25, "Streak Discrimination Mask", ha='center', va='center', fontsize=6.8, color=c_text_muted)

    # 3. Noise Gating Output Block (Bottom of DAG) -> directly aligned with Noise IDWT!
    draw_card(13.35, 2.5, 1.75, 1.35, '#FFFFFF', border_color='#7C3AED', rad=0.1)
    ax.text(14.225, 3.55, "Noise High-Freq Gating", ha='center', va='center', fontsize=7.8, fontweight='bold', color=c_dec_noise)
    ax.text(14.225, 3.2, r"$\mathbf{F}_{\mathrm{noise}} = \mathbf{F}_{\mathrm{HF}} \odot (1 - \mathbf{M}_{\mathrm{sp}})$", ha='center', va='center', fontsize=7.5, color=c_dec_noise, fontweight='bold')
    ax.text(14.225, 2.85, r"$B \times 384 \times 8 \times 8$", ha='center', va='center', fontsize=6.8, color=c_text_muted)

    # Subband Cosine Orthogonality Constraint Banner
    draw_card(13.2, 1.25, 2.05, 0.9, '#FEF2F2', border_color=c_dag, rad=0.12)
    ax.text(14.225, 1.85, r"$\mathcal{L}_{\mathrm{ortho}}$ Subband Orthogonality", ha='center', va='center', fontsize=7.8, fontweight='bold', color=c_dag)
    ax.text(14.225, 1.55, r"$\frac{|\langle \mathbf{\Phi}_c, \mathbf{\Phi}_n \rangle|}{\|\mathbf{\Phi}_c\|_2 \|\mathbf{\Phi}_n\|_2 + \epsilon} \to 0$", ha='center', va='center', fontsize=7.5, color=c_dag)
    ax.text(14.225, 1.35, "Frequency-Domain Decorrelation", ha='center', va='center', fontsize=6.6, color=c_text_muted)

    # =========================================================================
    # 6. EXPLICIT 2D HAAR IDWT RECONSTRUCTION BLOCKS
    # =========================================================================
    # Clean IDWT Block
    draw_card(15.55, 6.85, 1.2, 1.45, '#CCFBF1', border_color='#0D9488', rad=0.12)
    ax.text(16.15, 8.0, "2D Haar", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F766E')
    ax.text(16.15, 7.65, "IDWT", ha='center', va='center', fontsize=11.5, fontweight='bold', color='#0F766E')
    ax.text(16.15, 7.3, r"$LL + \mathbf{F}_{\mathrm{clean}}$", ha='center', va='center', fontsize=7.2, color='#115E59', fontweight='bold')
    ax.text(16.15, 7.05, r"$B \times 128 \times 16 \times 16$", ha='center', va='center', fontsize=6.2, color='#134E4A')

    # Straight horizontal routing to Clean IDWT
    draw_arrow(12.85, 7.55, 15.55, 7.55, color='#1D4ED8', lw=1.8)
    draw_arrow(15.1, 6.2, 15.55, 7.05, color=c_dec_clean, lw=1.8)

    # Noise IDWT Block
    draw_card(15.55, 4.4, 1.2, 1.45, '#F3E8FF', border_color='#9333EA', rad=0.12)
    ax.text(16.15, 5.55, "2D Haar", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#7E22CE')
    ax.text(16.15, 5.2, "IDWT", ha='center', va='center', fontsize=11.5, fontweight='bold', color='#7E22CE')
    ax.text(16.15, 4.85, r"$\mathbf{0} + \mathbf{F}_{\mathrm{noise}}$", ha='center', va='center', fontsize=7.2, color='#6B21A8', fontweight='bold')
    ax.text(16.15, 4.6, r"$B \times 128 \times 16 \times 16$", ha='center', va='center', fontsize=6.2, color='#581C87')

    # Straight routing to Noise IDWT from DAG F_noise
    draw_arrow(15.1, 3.2, 15.55, 4.8, color=c_dec_noise, lw=1.8)

    # =========================================================================
    # 7. STAGE 4: SYMMETRICAL DUAL DECODERS (Clean & Noise Branches)
    # =========================================================================
    # Clean Decoder Stages (Top Row: Green, y=6.95)
    dec_clean_blocks = [
        {"name": "D1", "skip": "",     "shape": "B×256×16×16", "x": 17.4, "y": 6.95, "w": 0.85, "h": 1.25},
        {"name": "D2", "skip": "⊕ E3", "shape": "B×128×32×32", "x": 18.55, "y": 6.95, "w": 0.85, "h": 1.25},
        {"name": "D3", "skip": "⊕ E2", "shape": "B×64×64×64",   "x": 19.7, "y": 6.95, "w": 0.85, "h": 1.25},
        {"name": "D4", "skip": "⊕ E1", "shape": "B×32×128×128", "x": 20.85, "y": 6.95, "w": 0.85, "h": 1.25},
    ]
    ax.text(19.5, 6.60, "Clean Anatomical Reconstruction Path (IDWT + Up ×2)", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_dec_clean)
    
    # Arrow Clean IDWT -> D1
    draw_arrow(16.75, 7.55, 17.4, 7.55, color=c_dec_clean, lw=2.2)

    for i, b in enumerate(dec_clean_blocks):
        draw_card(b["x"], b["y"], b["w"], b["h"], c_dec_clean, border_color='#047857', rad=0.12)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.32, b["name"], ha='center', va='center', fontsize=10.5, fontweight='bold', color='#FFFFFF')
        if b["skip"]:
            ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.62, f"[{b['skip']}]", ha='center', va='center', fontsize=7.2, fontweight='bold', color='#A7F3D0')
        ax.text(b["x"] + b["w"]/2, b["y"] + 0.28, b["shape"].replace("×", r"$\times$"), ha='center', va='center', fontsize=6.8, color='#D1FAE5')
        if i < len(dec_clean_blocks) - 1:
            draw_arrow(b["x"] + b["w"], b["y"] + b["h"]/2, dec_clean_blocks[i+1]["x"], dec_clean_blocks[i+1]["y"] + dec_clean_blocks[i+1]["h"]/2, color=c_dec_clean, lw=1.8)

    # Noise Decoder Stages (Bottom Row: Purple, y=4.5)
    dec_noise_blocks = [
        {"name": "D1_n", "shape": "B×256×16×16", "x": 17.4, "y": 4.5, "w": 0.85, "h": 1.25},
        {"name": "D2_n", "shape": "B×128×32×32", "x": 18.55, "y": 4.5, "w": 0.85, "h": 1.25},
        {"name": "D3_n", "shape": "B×64×64×64",   "x": 19.7, "y": 4.5, "w": 0.85, "h": 1.25},
        {"name": "D4_n", "shape": "B×32×128×128", "x": 20.85, "y": 4.5, "w": 0.85, "h": 1.25},
    ]
    ax.text(19.5, 4.15, "Residual Streak Noise Path (IDWT + Up ×2)", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_dec_noise)
    
    # Arrow Noise IDWT -> D1_n
    draw_arrow(16.75, 5.1, 17.4, 5.1, color=c_dec_noise, lw=2.2)

    for i, b in enumerate(dec_noise_blocks):
        draw_card(b["x"], b["y"], b["w"], b["h"], c_dec_noise, border_color='#6D28D9', rad=0.12)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.35, b["name"], ha='center', va='center', fontsize=10.5, fontweight='bold', color='#FFFFFF')
        ax.text(b["x"] + b["w"]/2, b["y"] + 0.35, b["shape"].replace("×", r"$\times$"), ha='center', va='center', fontsize=6.8, color='#EDE9FE')
        if i < len(dec_noise_blocks) - 1:
            draw_arrow(b["x"] + b["w"], b["y"] + b["h"]/2, dec_noise_blocks[i+1]["x"], dec_noise_blocks[i+1]["y"] + dec_noise_blocks[i+1]["h"]/2, color=c_dec_noise, lw=1.8)

    # =========================================================================
    # 8. MULTI-SCALE SKIP CONNECTIONS HIGHWAY (Zero Intersection)
    # Clean skyway connector between Stage 2 and Stage 4
    # =========================================================================
    # High-level bridge spanning over Stage 3 in open sky
    ax.plot([5.7, 5.7, 19.85, 19.85], [9.2, 10.35, 10.35, 9.2], color='#2563EB', lw=1.8, ls='--', zorder=6)
    draw_arrow(19.85, 9.3, 19.85, 9.2, color='#2563EB', lw=1.8, zorder=6)

    # Centered Badge on top of the bridge
    draw_card(9.7, 10.12, 5.8, 0.46, '#FFFFFF', border_color='#93C5FD', rad=0.1, zorder=7)
    ax.text(12.6, 10.35, "Symmetrical Multi-Scale Feature Concatenation ($E_k \\oplus D_{5-k}$)",
            ha='center', va='center', fontsize=8.5, color='#1D4ED8', fontweight='bold', zorder=8)

    # =========================================================================
    # 9. STAGE 5: DUAL COMPLEMENTARY OUTPUT HEADS (Zero Overlap)
    # =========================================================================
    draw_arrow(21.7, 7.55, 22.8, 7.55, color=c_dec_clean, lw=2.2)
    draw_arrow(21.7, 5.1, 22.8, 5.1, color=c_dec_noise, lw=2.2)

    # Clean Output Card (y=6.25 to 8.45, h=2.2)
    draw_card(22.95, 6.25, 2.2, 2.2, c_dec_clean_bg, border_color=c_dec_clean, rad=0.15)
    # ax_clean in figure coordinates: y: 6.95 to 8.25 -> 6.95/12.5 = 0.556, h=1.3/12.5 = 0.104
    ax_clean = fig.add_axes([0.893, 0.565, 0.075, 0.098])
    ax_clean.imshow(clean_slice, cmap='gray')
    ax_clean.axis('off')
    ax.text(24.05, 6.70, r"$\hat{I}_{\mathrm{clean}} \in \mathbb{R}^{B \times 1 \times 128 \times 128}$", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_dec_clean)
    ax.text(24.05, 6.42, "Restored Clean CT", ha='center', va='center', fontsize=7.5, color=c_text_muted)

    # Noise Output Card (y=3.85 to 6.05, h=2.2)
    draw_card(22.95, 3.85, 2.2, 2.2, c_dec_noise_bg, border_color=c_dec_noise, rad=0.15)
    # ax_noise in figure coordinates: y: 4.55 to 5.85 -> 4.55/12.5 = 0.364, h=1.3/12.5 = 0.104
    ax_noise = fig.add_axes([0.893, 0.372, 0.075, 0.098])
    ax_noise.imshow(noise_slice, cmap='gray')
    ax_noise.axis('off')
    ax.text(24.05, 4.30, r"$\hat{I}_{\mathrm{noise}} \in \mathbb{R}^{B \times 1 \times 128 \times 128}$", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_dec_noise)
    ax.text(24.05, 4.02, "Isolated Photon Streaks", ha='center', va='center', fontsize=7.5, color=c_text_muted)

    # Complementary Conservation Check Banner (y=2.65 to 3.60)
    draw_card(22.8, 2.65, 2.5, 0.95, '#EFF6FF', border_color='#3B82F6', rad=0.12)
    ax.text(24.05, 3.25, "Physical Conservation", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#1D4ED8')
    ax.text(24.05, 2.95, r"$\hat{I}_{\mathrm{clean}} + \hat{I}_{\mathrm{noise}} \approx I_{\mathrm{noisy}}$", ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_text_dark)

    # =========================================================================
    # 10. BOTTOM PANELS: DUAL DISCRIMINATORS & MULTI-OBJECTIVE LOSS SUPERVISION
    # =========================================================================
    # Bottom Left: Dual-Domain Discriminators
    draw_card(0.7, 0.8, 7.2, 2.6, c_disc_bg, border_color='#CBD5E1', rad=0.2)
    ax.text(4.3, 3.1, "DUAL-DOMAIN DISCRIMINATORS", ha='center', va='center', fontsize=10.0, fontweight='bold', color=c_disc)
    
    # Spatial PatchGAN
    draw_card(1.0, 1.1, 3.15, 1.7, '#FFFFFF', border_color='#94A3B8', rad=0.12)
    ax.text(2.575, 2.5, "Spatial PatchGAN ($D_s$)", ha='center', va='center', fontsize=9.2, fontweight='bold', color='#0F172A')
    ax.text(2.575, 2.15, "Penalizes pixel-level artifact distribution", ha='center', va='center', fontsize=7.2, color=c_text_muted)
    ax.text(2.575, 1.7, r"Input: $\hat{I}_{\mathrm{clean}} + \hat{I}_{\mathrm{noise}}$ vs $I_{\mathrm{clean}}$", ha='center', va='center', fontsize=7.8, color='#2563EB')
    ax.text(2.575, 1.35, "Receptive field: 70×70 patches", ha='center', va='center', fontsize=7.0, color=c_text_muted)

    # Wavelet Spectrum Discriminator
    draw_card(4.45, 1.1, 3.15, 1.7, '#FFFFFF', border_color='#94A3B8', rad=0.12)
    ax.text(6.025, 2.5, "Wavelet Spectrum ($D_w$)", ha='center', va='center', fontsize=9.2, fontweight='bold', color='#0F172A')
    ax.text(6.025, 2.15, "Supervises NPS & directional streaks", ha='center', va='center', fontsize=7.2, color=c_text_muted)
    ax.text(6.025, 1.7, r"Input: $\mathrm{DWT}_{\mathrm{HF}}(\hat{I})$ vs $\mathrm{DWT}_{\mathrm{HF}}(I)$", ha='center', va='center', fontsize=7.8, color='#D97706')
    ax.text(6.025, 1.35, "Frequency-domain adversary", ha='center', va='center', fontsize=7.0, color=c_text_muted)

    # Bottom Right: Total Multi-Objective Loss Panel
    draw_card(17.2, 0.8, 5.3, 2.6, '#F8FAFC', border_color='#CBD5E1', rad=0.2)
    ax.text(19.85, 3.1, "MULTI-OBJECTIVE LOSS SUPERVISION", ha='center', va='center', fontsize=10.0, fontweight='bold', color='#0F172A')
    
    losses = [
        r"$\mathcal{L}_{\mathrm{content}} = \|\hat{I}_{\mathrm{clean}} - I_{\mathrm{clean}}\|_1$",
        r"$\mathcal{L}_{\mathrm{noise}} = \|\hat{I}_{\mathrm{noise}} - (I_{\mathrm{noisy}} - I_{\mathrm{clean}})\|_1$",
        r"$\mathcal{L}_{\mathrm{edge}} = \|\mathbf{K}_x * \hat{I}_{\mathrm{clean}} - \mathbf{K}_x * I_{\mathrm{clean}}\|_1 + \|\mathbf{K}_y * \dots\|_1$",
        r"$\mathcal{L}_{\mathrm{ortho}} = \frac{|\langle \mathbf{\Phi}_c, \mathbf{\Phi}_n \rangle|}{\|\mathbf{\Phi}_c\|_2 \|\mathbf{\Phi}_n\|_2 + \epsilon} \quad \text{(Wavelet Space)}$",
        r"$\mathcal{L}_G = 0.1\mathcal{L}_{\mathrm{adv}} + 10\mathcal{L}_{\mathrm{content}} + 5\mathcal{L}_{\mathrm{noise}} + 2\mathcal{L}_{\mathrm{edge}} + \mathcal{L}_{\mathrm{ortho}}$"
    ]
    for i, formula in enumerate(losses):
        y_pos = 2.65 - i * 0.4
        ax.text(17.5, y_pos, formula, ha='left', va='center', fontsize=7.8, color='#1E293B')

    # Save final figure
    plt.savefig(save_path, dpi=300, facecolor='#FFFFFF', bbox_inches='tight')
    plt.close()
    print(f"Publication-grade architecture diagram saved to {save_path}")

if __name__ == '__main__':
    create_publication_diagram('outputs/wave_compgan_architecture.png')
