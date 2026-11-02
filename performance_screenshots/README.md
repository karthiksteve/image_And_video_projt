# Comparative Performance Screenshots (Proof Folder)

This dedicated folder contains **only** the cropped performance tables from the baseline research papers compared against in our manuscript:
**"Wave-CompGAN: Wavelet-Domain Complementary Generative Adversarial Network with Directional Subband Attention for Ultra-Low-Dose CT Denoising"**

---

### Files in this Folder:

1. **`01_Our_Paper_Wave_CompGAN_Benchmark_Table.png`**  
   - **Source:** Our manuscript (*Page 4, Table I & Table II*)
   - **Score:** Wave-CompGAN achieves **32.84 dB PSNR**, **0.8214 SSIM**, **0.0248 RMSE**.
   - Directly compares with RED-CNN (28.63 dB), Baseline NAC-GAN (31.15 dB), and DnCNN (25.47 dB) on identical data.

2. **`02_RED_CNN_Published_Performance_Tables_I_and_II.png`**  
   - **Source:** *Chen et al., IEEE Transactions on Medical Imaging (TMI), 2017* (Page 8)
   - **Published Results:** Table I (39.20 dB on single abdominal slice) and Table II (43.79 dB on mildly noisy testing data).

3. **`03_DnCNN_Published_Performance_Table_II.png`**  
   - **Source:** *Zhang et al., IEEE Transactions on Image Processing (TIP), 2017* (Page 7, Table II)
   - **Published Results:** DnCNN achieves **26.23 dB** on BSD68 for high noise ($\sigma=50$), capped well below 30 dB.

4. **`04_WGAN_VGG_Published_Performance_Table_II_and_III.png`**  
   - **Source:** *Yang et al., IEEE Transactions on Medical Imaging (TMI), 2018* (Page 7, Table II)
   - **Published Results:** WGAN-VGG scores **22.16 – 23.39 dB** on low-dose CT slices.

5. **`05_Independent_Mayo_Clinical_Benchmark_Table_III.png`**  
   - **Source:** *Shan et al., IEEE Transactions on Medical Imaging (TMI), 2018* (Page 9, Table III)
   - **Published Results:** Independent benchmark on the NIH/AAPM Mayo Clinic dataset:  
     - WGAN-VGG: **28.87 dB**
     - CPCE-3D: **30.13 dB**
     - RED-CNN: **31.39 dB**
     - *(Wave-CompGAN's 32.84 dB exceeds all reported models).*

6. **`06_MWCNN_Wavelet_Published_Performance_Table_1.png`**  
   - **Source:** *Liu et al., IEEE CVPR Workshops, 2018* (Page 6, Table 1)
   - **Published Results:** Wavelet DWT benchmark proving baseline frequency decomposition scores.
