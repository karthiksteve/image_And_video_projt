import os
import sys
import time
import ssl
import urllib.request

PAPERS = [
    {
        "filename": "01_RED_CNN_Chen_et_al_2017.pdf",
        "title": "Low-dose CT with a residual encoder-decoder convolutional neural network (RED-CNN)",
        "authors": "H. Chen, Y. Zhang, M. K. Kalra, F. Lin, Y. Chen, P. Liao, J. Zhou, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2017",
        "category": "Baseline Benchmark",
        "url": "https://arxiv.org/pdf/1702.00288.pdf",
    },
    {
        "filename": "02_DnCNN_Zhang_et_al_2017.pdf",
        "title": "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising (DnCNN)",
        "authors": "K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang",
        "venue": "IEEE Transactions on Image Processing (TIP), 2017",
        "category": "Baseline Benchmark",
        "url": "https://arxiv.org/pdf/1608.03981.pdf",
    },
    {
        "filename": "03_WGAN_VGG_Yang_et_al_2018.pdf",
        "title": "Low-dose CT Image Denoising Using a Generative Adversarial Network with Wasserstein Distance and Perceptual Loss (WGAN-VGG)",
        "authors": "Q. Yang, P. Yan, Y. Zhang, H. Yu, Y. Shi, X. Mou, M. K. Kalra, Y. Zhang, L. Sun, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2018",
        "category": "Baseline GAN",
        "url": "https://arxiv.org/pdf/1708.00961.pdf",
    },
    {
        "filename": "04_MWCNN_Wavelet_Liu_et_al_2018.pdf",
        "title": "Multi-level Wavelet-CNN for Image Restoration (MWCNN)",
        "authors": "P. Liu, H. Zhang, K. Zhang, L. Lin, W. Zuo",
        "venue": "IEEE CVPR Workshops (CVPRW), 2018",
        "category": "Wavelet Architecture Foundation",
        "url": "https://arxiv.org/pdf/1805.07071.pdf",
    },
    {
        "filename": "05_UNet_Ronneberger_et_al_2015.pdf",
        "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation",
        "authors": "O. Ronneberger, P. Fischer, T. Brox",
        "venue": "MICCAI, 2015",
        "category": "Generator Backbone Foundation",
        "url": "https://arxiv.org/pdf/1505.04597.pdf",
    },
    {
        "filename": "06_Pix2Pix_PatchGAN_Isola_et_al_2017.pdf",
        "title": "Image-to-Image Translation with Conditional Adversarial Networks (Pix2Pix / PatchGAN)",
        "authors": "P. Isola, J.-Y. Zhu, T. Zhou, A. A. Efros",
        "venue": "IEEE CVPR, 2017",
        "category": "Discriminator Foundation",
        "url": "https://arxiv.org/pdf/1611.07004.pdf",
    },
    {
        "filename": "07_CPCE_3DCNN_Shan_et_al_2018.pdf",
        "title": "3-D Convolutional Encoder-Decoder Network for Low-Dose CT via Transfer Learning (CPCE)",
        "authors": "H. Shan, Y. Zhang, Q. Yang, U. Kruger, M. K. Kalra, L. Sun, W. Cong, G. Wang",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2018",
        "category": "3D CT Denoising Related Work",
        "url": "https://arxiv.org/pdf/1802.05656.pdf",
    },
    {
        "filename": "08_BM3D_Dabov_et_al_2007.pdf",
        "title": "Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering (BM3D)",
        "authors": "K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian",
        "venue": "IEEE Transactions on Image Processing (TIP), 2007",
        "category": "Classical Transform Benchmark",
        "url": "https://webpages.tuni.fi/foi/GCF-BM3D/BM3D_TIP_2007.pdf",
    },
    {
        "filename": "09_SSIM_Wang_et_al_2004.pdf",
        "title": "Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM)",
        "authors": "Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli",
        "venue": "IEEE Transactions on Image Processing (TIP), 2004",
        "category": "Evaluation Metric Foundation",
        "url": "https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf",
    },
    {
        "filename": "10_Brenner_Hall_NEJM_2007.pdf",
        "title": "Computed Tomography — An Increasing Source of Radiation Exposure",
        "authors": "D. J. Brenner, E. J. Hall",
        "venue": "New England Journal of Medicine (NEJM), 2007",
        "category": "Medical Physics Motivation",
        "url": "http://www.columbia.edu/~djb3/papers/nejm1.pdf",
    },
    {
        "filename": "11_Tomographic_Deep_Learning_Wang_et_al_2020.pdf",
        "title": "Deep Learning for Tomographic Image Reconstruction",
        "authors": "G. Wang, J. C. Ye, B. De Man",
        "venue": "IEEE Transactions on Medical Imaging (TMI), 2020",
        "category": "Tomographic Reconstruction Foundation",
        "url": "https://arxiv.org/pdf/1912.04988.pdf",
    },
    {
        "filename": "12_GAN_Goodfellow_et_al_2014.pdf",
        "title": "Generative Adversarial Nets",
        "authors": "I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, Y. Bengio",
        "venue": "NeurIPS, 2014",
        "category": "GAN Theoretical Foundation",
        "url": "https://arxiv.org/pdf/1406.2661.pdf",
    },
    {
        "filename": "13_ResNet_He_et_al_2016.pdf",
        "title": "Deep Residual Learning for Image Recognition",
        "authors": "K. He, X. Zhang, S. Ren, J. Sun",
        "venue": "IEEE CVPR, 2016",
        "category": "Deep Residual Learning Foundation",
        "url": "https://arxiv.org/pdf/1512.03385.pdf",
    },
    {
        "filename": "14_Mamba_State_Space_Gu_Dao_2023.pdf",
        "title": "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
        "authors": "A. Gu, T. Dao",
        "venue": "arXiv preprint, 2023",
        "category": "Future Architectural Extension",
        "url": "https://arxiv.org/pdf/2312.00752.pdf",
    },
]

def download_papers(target_dir="base_papers"):
    os.makedirs(target_dir, exist_ok=True)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,application/pdf,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    }

    results = []

    print(f"Starting download of {len(PAPERS)} base papers into '{target_dir}'...\n")

    for i, paper in enumerate(PAPERS, 1):
        filename = paper["filename"]
        filepath = os.path.join(target_dir, filename)
        url = paper["url"]
        print(f"[{i}/{len(PAPERS)}] Downloading: {paper['title']}")
        print(f"       File: {filename}")
        print(f"       URL:  {url}")

        success = False
        err_msg = ""
        file_size = 0

        # If already exists and valid PDF, skip re-download
        if os.path.exists(filepath) and os.path.getsize(filepath) > 10000:
            with open(filepath, "rb") as f:
                header = f.read(5)
                if header.startswith(b"%PDF"):
                    print(f"       -> Already exists and valid ({os.path.getsize(filepath):,} bytes). Skipping.\n")
                    results.append({**paper, "status": "Success (Cached)", "size": os.path.getsize(filepath)})
                    continue

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=60) as response:
                content = response.read()
                if not content.startswith(b"%PDF"):
                    raise ValueError(f"Content does not start with PDF magic bytes (%PDF), got: {content[:20]}")
                with open(filepath, "wb") as f:
                    f.write(content)
                file_size = len(content)
                success = True
                print(f"       -> Downloaded successfully ({file_size:,} bytes).\n")
        except Exception as e:
            err_msg = str(e)
            print(f"       -> FAILED: {err_msg}\n")

        status = "Success" if success else f"Failed: {err_msg}"
        results.append({**paper, "status": status, "size": file_size})
        time.sleep(1)  # Polite delay

    print("=" * 70)
    print("DOWNLOAD SUMMARY:")
    for res in results:
        size_str = f"{res['size']:,} B" if res['size'] > 0 else "N/A"
        print(f"- {res['filename']} [{res['category']}]: {res['status']} ({size_str})")
    print("=" * 70)

if __name__ == "__main__":
    download_papers()
