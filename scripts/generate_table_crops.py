import os
import pymupdf

out_dir = os.path.join("base_papers", "performance_screen_shots")
os.makedirs(out_dir, exist_ok=True)

crops = [
    {
        "pdf": "image_paper.pdf",
        "page": 4,
        "rect": pymupdf.Rect(25, 45, 560, 215),
        "out": "00_OUR_PAPER_Table_I_and_II_Benchmark.png",
        "title": "Wave-CompGAN (Our Paper) - Table I Benchmark & Table II Ablation"
    },
    {
        "pdf": "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        "page": 8,
        "rect": pymupdf.Rect(40, 210, 305, 495),
        "out": "01_RED_CNN_Table_I_and_II_Quantitative.png",
        "title": "RED-CNN (Chen et al. 2017) - Table I (Abdominal CT) & Table II (Testing Dataset Mean±SD)"
    },
    {
        "pdf": "base_papers/01_RED_CNN_Chen_et_al_2017.pdf",
        "page": 10,
        "rect": pymupdf.Rect(40, 450, 570, 715),
        "out": "01_RED_CNN_Table_III_and_IV_CrossValidation.png",
        "title": "RED-CNN (Chen et al. 2017) - Table III & Table IV (Cross-Validation Metrics across Noise Levels)"
    },
    {
        "pdf": "base_papers/02_DnCNN_Zhang_et_al_2017.pdf",
        "page": 7,
        "rect": pymupdf.Rect(40, 135, 570, 275),
        "out": "02_DnCNN_Table_II_BSD68_PSNR.png",
        "title": "DnCNN (Zhang et al. 2017) - Table II (Average PSNR on BSD68 for sigma=15, 25, 50)"
    },
    {
        "pdf": "base_papers/03_WGAN_VGG_Yang_et_al_2018.pdf",
        "page": 7,
        "rect": pymupdf.Rect(40, 50, 310, 360),
        "out": "03_WGAN_VGG_Table_II_and_III_Quantitative.png",
        "title": "WGAN-VGG (Yang et al. 2018) - Table II (PSNR & SSIM on Low-Dose CT) & Table III (HU Stats)"
    },
    {
        "pdf": "base_papers/04_MWCNN_Wavelet_Liu_et_al_2018.pdf",
        "page": 6,
        "rect": pymupdf.Rect(40, 55, 570, 220),
        "out": "04_MWCNN_Table_1_Denoising_Benchmark.png",
        "title": "MWCNN (Liu et al. 2018) - Table 1 (Average PSNR/SSIM Benchmark on BSD68, Set14, Urban100)"
    },
    {
        "pdf": "base_papers/07_CPCE_3DCNN_Shan_et_al_2018.pdf",
        "page": 9,
        "rect": pymupdf.Rect(40, 80, 570, 220),
        "out": "07_CPCE_3DCNN_Table_I_and_II_Quantitative.png",
        "title": "CPCE 3D CNN (Shan et al. 2018) - Page 9: Table I & Table II (Quantitative CT Denoising Results)"
    }
]

matrix = pymupdf.Matrix(3.0, 3.0)

for c in crops:
    pdf_path = c["pdf"]
    if not os.path.exists(pdf_path):
        continue
    doc = pymupdf.open(pdf_path)
    page = doc[c["page"] - 1]
    pix = page.get_pixmap(matrix=matrix, clip=c["rect"])
    save_path = os.path.join(out_dir, c["out"])
    pix.save(save_path)
    print(f"Saved: {c['out']}")
