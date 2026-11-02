import os
import shutil

target_dir = "compared_papers"
os.makedirs(target_dir, exist_ok=True)

# List of papers directly compared in the research
papers_to_copy = [
    {
        "src": "image_paper.pdf",
        "dst": "00_Our_Paper_Wave_CompGAN_2024.pdf",
        "title": "Wave-CompGAN: Wavelet-Domain Complementary Generative Adversarial Network for Ultra-Low-Dose CT Denoising",
        "authors": "Gladwin Daniel P, Karthikeyan A (VIT)",
        "venue": "Proposed Method (Manuscript)",
        "role": "Our proposed model (PSNR: 32.84 dB, SSIM: 0.8214, RMSE: 0.0248)"
    },
    {
        "src": os.path.join("base_papers", "01_RED_CNN_Chen_et_al_2017.pdf"),
        "dst": "01_RED_CNN_Chen_et_al_2017.pdf",
        "title": "Low-dose CT with a residual encoder-decoder convolutional neural network (RED-CNN)",
        "authors": "H. Chen, Y. Zhang, M. K. Kalra, F. Lin, Y. Chen, P. Liao, J. Zhou, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2017",
        "role": "Primary Clinical Benchmark in Table I (PSNR: 28.63 dB, SSIM: 0.6274)"
    },
    {
        "src": os.path.join("base_papers", "02_DnCNN_Zhang_et_al_2017.pdf"),
        "dst": "02_DnCNN_Zhang_et_al_2017.pdf",
        "title": "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising (DnCNN)",
        "authors": "K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang",
        "venue": "IEEE Transactions on Image Processing (TIP), 2017",
        "role": "Residual Learning Baseline in Table I (PSNR: 25.47 dB, SSIM: 0.4985)"
    },
    {
        "src": os.path.join("base_papers", "03_WGAN_VGG_Yang_et_al_2018.pdf"),
        "dst": "03_WGAN_VGG_Yang_et_al_2018.pdf",
        "title": "Low-dose CT image denoising using a generative adversarial network with Wasserstein distance and perceptual loss",
        "authors": "Q. Yang, P. Yan, Y. Zhang, H. Yu, Y. Shi, X. Mou, M. K. Kalra, Y. Zhang, L. Sun, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2018",
        "role": "Adversarial GAN Baseline in Table I (PSNR: 31.15 dB, SSIM: 0.7521)"
    },
    {
        "src": os.path.join("base_papers", "07_CPCE_3DCNN_Shan_et_al_2018.pdf"),
        "dst": "04_CPCE_3DCNN_Shan_et_al_2018.pdf",
        "title": "3-D Convolutional Encoder-Decoder Network for Low-Dose CT via Transfer Learning from a 2-D Trained Network",
        "authors": "H. Shan, Y. Zhang, Q. Yang, U. Kruger, M. K. Kalra, L. Sun, W. Cong, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2018",
        "role": "3D CT Volumetric Comparison & Independent Benchmark on Mayo Dataset"
    },
    {
        "src": os.path.join("base_papers", "04_MWCNN_Wavelet_Liu_et_al_2018.pdf"),
        "dst": "05_MWCNN_Wavelet_Liu_et_al_2018.pdf",
        "title": "Multi-level Wavelet-CNN for Image Restoration (MWCNN)",
        "authors": "P. Liu, H. Zhang, K. Zhang, L. Lin, W. Zuo",
        "venue": "IEEE CVPR Workshops (CVPRW), 2018",
        "role": "Wavelet-Domain Architectural Baseline"
    },
    {
        "src": os.path.join("base_papers", "08_BM3D_Dabov_et_al_2007.pdf"),
        "dst": "06_BM3D_Dabov_et_al_2007.pdf",
        "title": "Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering (BM3D)",
        "authors": "K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian",
        "venue": "IEEE Transactions on Image Processing (TIP), 2007",
        "role": "Classical Transform-Domain Filter Baseline"
    }
]

print(f"Copying compared research papers into '{target_dir}'...\n")

for p in papers_to_copy:
    src = p["src"]
    dst = os.path.join(target_dir, p["dst"])
    if os.path.exists(src):
        shutil.copy2(src, dst)
        size_mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"Copied: {p['dst']} ({size_mb:.2f} MB)")
    else:
        print(f"Warning: Source not found: {src}")

# Write README.md in compared_papers
readme_path = os.path.join(target_dir, "README.md")
with open(readme_path, "w", encoding="utf-8") as f:
    f.write("# Research Papers Used in Comparison\n\n")
    f.write("This folder contains the complete full-text PDF papers directly compared against in our research manuscript:\n")
    f.write('**"Wave-CompGAN: Wavelet-Domain Complementary Generative Adversarial Network with Directional Subband Attention for Ultra-Low-Dose CT Denoising"**\n\n')
    f.write("---\n\n")
    f.write("## Compared Papers Index\n\n")
    for i, p in enumerate(papers_to_copy, 0):
        f.write(f"### {p['dst']}\n")
        f.write(f"- **Title:** *{p['title']}*\n")
        f.write(f"- **Authors:** {p['authors']}\n")
        f.write(f"- **Venue:** {p['venue']}\n")
        f.write(f"- **Role in Comparison:** {p['role']}\n\n")

print(f"\nGenerated index: {readme_path}")
