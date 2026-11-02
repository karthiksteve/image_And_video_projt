import os
import pymupdf

out_dir = os.path.join("base_papers", "performance_screen_shots")
os.makedirs(out_dir, exist_ok=True)

# 1. Full-page screenshots at 2.5x zoom (super sharp)
full_page_targets = [
    (
        "image_paper.pdf",
        4,
        "00_OUR_PAPER_Page4_Table_I_Benchmark.png",
        "Our Paper (Wave-CompGAN) - Page 4: Table I Quantitative Performance Benchmark & Table II Ablation Study",
    ),
    (
        "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        8,
        "01_RED_CNN_Page8_Table_I_and_II.png",
        "RED-CNN (Chen et al. 2017) - Page 8: Table I (Abdominal CT) & Table II (Testing Dataset PSNR, RMSE, SSIM)",
    ),
    (
        "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        10,
        "01_RED_CNN_Page10_Table_III_and_IV.png",
        "RED-CNN (Chen et al. 2017) - Page 10: Table III & Table IV (Cross-Validation Metrics across Noise Levels)",
    ),
    (
        "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        11,
        "01_RED_CNN_Page11_Table_V_and_Curves.png",
        "RED-CNN (Chen et al. 2017) - Page 11: Table V (Radiologist Reader Scores) & Fig 14-17 (PSNR/RMSE Convergence Curves)",
    ),
    (
        "base_papers/02_DnCNN_Zhang_et_al_2017.pdf",
        7,
        "02_DnCNN_Page7_Table_II_BSD68.png",
        "DnCNN (Zhang et al. 2017) - Page 7: Table II (Average PSNR on BSD68 for sigma=15, 25, 50 vs BM3D, WNNM, MLP)",
    ),
    (
        "base_papers/02_DnCNN_Zhang_et_al_2017.pdf",
        10,
        "02_DnCNN_Page10_Table_IV_Set12.png",
        "DnCNN (Zhang et al. 2017) - Page 10: Table IV & Table V (Benchmark PSNR/SSIM on Standard Images)",
    ),
    (
        "base_papers/03_WGAN_VGG_Yang_et_al_2018.pdf",
        7,
        "03_WGAN_VGG_Page7_Table_II_and_III.png",
        "WGAN-VGG (Yang et al. 2018) - Page 7: Table II (PSNR & SSIM on Low-Dose CT) & Table III (HU ROI Statistics)",
    ),
    (
        "base_papers/04_MWCNN_Wavelet_Liu_et_al_2018.pdf",
        6,
        "04_MWCNN_Page6_Table_1_Denoising.png",
        "MWCNN (Liu et al. 2018) - Page 6: Table 1 (Average PSNR/SSIM on BSD68, Set14, Urban100 vs DnCNN, BM3D)",
    ),
    (
        "base_papers/07_CPCE_3DCNN_Shan_et_al_2018.pdf",
        8,
        "07_CPCE_Page8_Table_II_Quantitative.png",
        "CPCE 3D CNN (Shan et al. 2018) - Page 8: Quantitative CT Denoising Performance Tables",
    ),
    (
        "base_papers/08_BM3D_Dabov_et_al_2007.pdf",
        7,
        "08_BM3D_Page7_Table_I_and_II.png",
        "BM3D (Dabov et al. 2007) - Page 7: Table I & Table II (Benchmark PSNR on Standard Test Images)",
    ),
]

matrix = pymupdf.Matrix(2.5, 2.5)  # 2.5x zoom (~180 DPI) for crystal clear readability

print("=== Generating Full-Page High-Res Screenshots ===")
for pdf_path, page_num, out_name, desc in full_page_targets:
    if not os.path.exists(pdf_path):
        print(f"Skipping missing file: {pdf_path}")
        continue
    doc = pymupdf.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(matrix=matrix)
    save_path = os.path.join(out_dir, out_name)
    pix.save(save_path)
    print(f"[Page {page_num}] Saved: {out_name} ({pix.width}x{pix.height}) - {desc[:50]}...")

# 2. Focused Table Crops (High Zoom 3.0x on the exact tables)
crop_targets = [
    {
        "pdf": "image_paper.pdf",
        "page": 4,
        "out": "CROP_OUR_PAPER_Table_I_Benchmark.png",
        "desc": "Wave-CompGAN Paper - Table I & Table II",
        # Crop upper half of Page 4
        "rect_pct": (0.05, 0.05, 0.95, 0.40)
    },
    {
        "pdf": "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        "page": 8,
        "out": "CROP_RED_CNN_Table_I_and_II.png",
        "desc": "RED-CNN (2017) - Table I (Abdominal CT) & Table II (Testing Dataset Mean±SD)",
        "rect_pct": (0.48, 0.35, 0.98, 0.95)
    },
    {
        "pdf": "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        "page": 10,
        "out": "CROP_RED_CNN_Table_III_and_IV.png",
        "desc": "RED-CNN (2017) - Table III & Table IV (Cross-Validation Results)",
        "rect_pct": (0.48, 0.05, 0.98, 0.70)
    },
    {
        "pdf": "base_papers/02_DnCNN_Zhang_et_al_2017.pdf",
        "page": 7,
        "out": "CROP_DnCNN_Table_II_BSD68_PSNR.png",
        "desc": "DnCNN (2017) - Table II (Average PSNR on BSD68 across noise levels)",
        "rect_pct": (0.05, 0.05, 0.95, 0.25)
    },
    {
        "pdf": "base_papers/03_WGAN_VGG_Yang_et_al_2018.pdf",
        "page": 7,
        "out": "CROP_WGAN_VGG_Table_II_Quantitative.png",
        "desc": "WGAN-VGG (2018) - Table II (Quantitative Results for Fig. 5 and Fig. 7)",
        "rect_pct": (0.05, 0.05, 0.50, 0.38)
    },
    {
        "pdf": "base_papers/04_MWCNN_Wavelet_Liu_et_al_2018.pdf",
        "page": 6,
        "out": "CROP_MWCNN_Table_1_Denoising.png",
        "desc": "MWCNN (2018) - Table 1 (Average PSNR/SSIM Benchmark)",
        "rect_pct": (0.05, 0.05, 0.95, 0.35)
    }
]

crop_matrix = pymupdf.Matrix(3.0, 3.0)  # 3.0x zoom (~216 DPI)

print("\n=== Generating Focused Table Crops ===")
for ct in crop_targets:
    pdf_path = ct["pdf"]
    if not os.path.exists(pdf_path):
        continue
    doc = pymupdf.open(pdf_path)
    page = doc[ct["page"] - 1]
    w, h = page.rect.width, page.rect.height
    rx0, ry0, rx1, ry1 = ct["rect_pct"]
    clip_rect = pymupdf.Rect(w * rx0, h * ry0, w * rx1, h * ry1)
    pix = page.get_pixmap(matrix=crop_matrix, clip=clip_rect)
    save_path = os.path.join(out_dir, ct["out"])
    pix.save(save_path)
    print(f"Saved Table Crop: {ct['out']} ({pix.width}x{pix.height}) - {ct['desc']}")

print("\nFinished generating all screenshots and table crops.")
