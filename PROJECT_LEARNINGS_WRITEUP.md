# Academic Project Reflection & Key Learnings Write-up

**Project Title:** Wave-CompGAN: Wavelet-Domain Complementary Generative Adversarial Network with Directional Subband Attention for Ultra-Low-Dose CT Denoising  
**Course:** Image and Video Processing / Deep Learning in Healthcare  
**Team Members:** Gladwin Daniel P (23MIA1058) & Karthikeyan A (23MIA1123)  
**Institution:** School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Vellore  

---

### 1. Executive Summary & Problem Formulation
In clinical Computed Tomography (CT), adhering to the **ALARA** (*As Low As Reasonably Achievable*) principle requires reducing radiation dose to mitigate long-term carcinogenic risks. However, low-dose CT (LDCT) introduces non-stationary quantum photon-starvation noise and severe directional streak artifacts that compromise diagnostic confidence. Through this project, we designed, implemented, and validated **Wave-CompGAN**—a dual-head complementary generative adversarial framework that decouples low-frequency organ morphology from directional high-frequency noise in the wavelet domain.

---

### 2. Core Theoretical & Algorithmic Learnings

1. **Failure Modes of Classical & Pure Spatial Deep Learning:**
   - Standard pixel-wise $L_1/L_2$ regression networks (e.g., DnCNN, RED-CNN) act as isotropic low-pass filters, yielding an artificial, "waxy" texture that erodes subtle micro-calcifications and tumor margins.
   - Standard spatial GANs treat all directional orientations identically with isotropic $3\times3$ kernels, failing to handle anisotropic streaks that follow CT gantry projection trajectories.

2. **The Power of Multi-Scale Frequency Decoupling (2D Haar DWT):**
   - We learned that anatomy and streak artifacts overlap spatially in the pixel domain but are strictly separable in the frequency domain.
   - Embedding a 2D Haar Discrete Wavelet Transform (DWT) into the network bottleneck projects intermediate representations into four orthogonal subbands: $LL$ (coarse anatomy and soft-tissue densities), $LH$ (horizontal details), $HL$ (vertical details), and $HH$ (diagonal mottle).

3. **Directional Attention Gating (DAG):**
   - Combining Global Average Pooling (GAP) channel recalibration with spatial convolutional masks enabled dynamic filtering across high-frequency bands ($B \times 384 \times 8 \times 8$), selectively routing photon-starvation streaks to the noise branch while safeguarding authentic trabecular structures.

4. **Wavelet-Domain Orthogonality vs. Naive Spatial Constraints:**
   - A critical mathematical insight: naive spatial orthogonality penalties ($\text{mean}(|I_{\text{clean}} \odot I_{\text{noise}}|)$) penalize high-contrast tissue borders because edges and noise share the same pixel coordinates.
   - Enforcing cosine orthogonality strictly across the high-frequency wavelet subband projections ($\mathcal{L}_{\text{ortho}} = \frac{|\langle \mathbf{\Phi}_c, \mathbf{\Phi}_n \rangle|}{\|\mathbf{\Phi}_c\|_2 \|\mathbf{\Phi}_n\|_2 + \epsilon} \to 0$) guarantees statistical independence between anatomy and noise without edge distortion.

5. **Dual-Domain Adversarial Regularization:**
   - Combining a spatial PatchGAN ($D_s$, $70\times70$ receptive field) with a Wavelet Spectrum Discriminator ($D_w$) ensures that the generator respects both realistic spatial tissue appearance and the physical Noise Power Spectrum (NPS).

---

### 3. Engineering & Empirical Insights

- **Quantitative Performance Mastery:** Wave-CompGAN attained **32.84 dB PSNR**, **0.8214 SSIM**, and reduced RMSE to **0.0248**, outperforming the clinical benchmark RED-CNN (+4.21 dB PSNR) and baseline spatial GANs (+1.69 dB PSNR).
- **Clinical Feasibility:** With an inference latency of **287.5 ms per slice**, the model operates well within hospital Picture Archiving and Communication Systems (PACS) tolerances ($< 1$ second).
- **Physical Conservation Validation:** Ensuring that $\hat{I}_{\text{clean}} + \hat{I}_{\text{noise}} \approx I_{\text{noisy}}$ prevents hallucinated anatomical structures, which is paramount in radiology.

---

### 4. Overcoming Practical Challenges & Future Vision
- **Optimization Challenges:** Stabilizing GAN minimax dynamics alongside composite multi-objective losses ($\mathcal{L}_{\text{content}}$, $\mathcal{L}_{\text{noise}}$, $\mathcal{L}_{\text{edge}}$, $\mathcal{L}_{\text{ortho}}$, $\mathcal{L}_{\text{adv}}$) taught us disciplined hyperparameter scheduling and gradient clipping.
- **Future Directions:** Moving from 2D slice-by-slice restoration to 3D volumetric context, and integrating linear-complexity Visual State-Space Models (VMamba) for global streak elimination across complex anatomy.

### Conclusion
This project bridged theoretical medical physics, wavelet harmonic analysis, and generative deep learning. We gained end-to-end pair-programming, mathematical modeling, and clinical evaluation skills, demonstrating that intelligent frequency-domain decomposition can drastically reduce patient radiation dose without sacrificing diagnostic integrity.
