# 🎓 Professor Demonstration Guide
## Noise-Aware Complementary GAN for Low-Dose CT Denoising

**Date:** November 14, 2025  
**Framework:** PyTorch (CPU-based)  
**Interactive Notebook:** `DEMO_NOTEBOOK.ipynb`

---

## 📋 Quick Start (For Demonstration)

### 1. Prerequisites
Ensure Python virtual environment is activated:
```powershell
.\.venv\Scripts\Activate.ps1
```

All dependencies already installed via `requirements.txt`.

### 2. Open the Interactive Notebook
Launch Jupyter or VS Code:
```powershell
# Option A: VS Code (recommended)
code DEMO_NOTEBOOK.ipynb

# Option B: Jupyter Lab
jupyter lab DEMO_NOTEBOOK.ipynb
```

### 3. Run the Demonstration
**Execute cells sequentially (Shift+Enter):**

| Section | Description | Approx. Time |
|---------|-------------|--------------|
| **1-2** | Environment setup & config loading | < 10 sec |
| **3** | Dataset loading (1,040 NPZ pairs) | < 5 sec |
| **4-5** | Model architecture definition | < 5 sec |
| **6** | Optimizer & loss setup | < 2 sec |
| **7** | **Training loop** (1 epoch demo) | **~5-10 min** (CPU) |
| **8** | Training curves visualization | < 5 sec |
| **9-10** | Evaluation & save outputs | < 30 sec |
| **11** | Summary & next steps | N/A |

**Total runtime:** ~10-15 minutes for full demonstration

For the full research training run, use the active Wave-CompGAN script:

```powershell
.\.venv\Scripts\python.exe .\train_wave_comp_gan.py
```

This runs exactly 100 epochs and automatically selects CUDA, AMD ROCm,
Intel Arc XPU, or CPU in that order.

The default configuration is tuned for the Intel Arc A370M 4 GB GPU:
batch size 1, 128x128 random training patches, 16 base feature channels, and
FP16 autocast on the XPU. Validation continues to use full slices. CUDA uses
the same autocast path with gradient scaling, while Intel XPU skips CUDA's
gradient scaler because it is unsupported by the XPU runtime.

---

## 📊 What You'll See

### During Training (Section 7)
- Live progress bar showing batch-by-batch updates
- Real-time loss values (Generator, Local/Global Discriminators)
- Validation PSNR/SSIM printed after each epoch
- Best checkpoint auto-saved to `checkpoints/`

### Visualizations (Sections 8-10)
1. **Training Curves**: 
   - Generator loss components (content, noise residual, complementary)
   - Discriminator losses (local PatchGAN, global)
   - Validation PSNR/SSIM trends

2. **Sample Comparisons** (6 test images):
   - Noisy input
   - Denoised output (our model)
   - Ground truth clean
   - Predicted noise residual

3. **Exported Outputs** (`outputs/` folder):
   - Individual comparison PNGs: `comparison_01.png` to `comparison_06.png`
   - Metrics report: `metrics_report.txt`

---

## 🗂️ Project Structure (Simplified)

```
dip fresh_2.0/
├── DEMO_NOTEBOOK.ipynb       ← **START HERE** (Interactive demo)
├── DEMO_README.md             ← This file
├── configs/
│   └── config.yaml            ← Hyperparameters & paths
├── images/                    ← 3,684 clean CT PNGs
├── pairs/                     ← 1,040 noisy/clean NPZ pairs
├── checkpoints/               ← Saved model weights
│   └── best.pth.tar           ← Best checkpoint (after training)
├── outputs/                   ← Evaluation results
│   ├── comparison_*.png       ← Visual comparisons
│   └── metrics_report.txt     ← Quantitative metrics
├── models/
│   └── networks.py            ← Generator & discriminators (also in notebook)
├── scripts/
│   ├── dataset.py             ← Dataset loader (also in notebook)
│   ├── preprocess.py          ← NPZ pair generation
│   └── convert_hdf5_to_png.py ← HDF5 extraction
├── train.py                   ← Standalone training script (alternative)
├── evaluate.py                ← Standalone evaluation (alternative)
└── requirements.txt           ← Python dependencies
```

---

## 🎯 Key Architecture Highlights

### Dual-Head UNet Generator
- **Input:** Noisy CT slice (1 channel, grayscale)
- **Output 1 (Clean Head):** Reconstructed clean image (Sigmoid activation)
- **Output 2 (Noise Head):** Predicted noise residual (Tanh activation)
- **Complementary Property:** `clean + noise ≈ noisy input`

### Dual Discriminators
1. **Local (PatchGAN):** 70×70 receptive field for texture realism
2. **Global:** Whole-image scalar output for overall quality

### Multi-Component Loss
```
Total G Loss = 0.1 × Adversarial + 10.0 × Content (L1) + 
               5.0 × Noise Residual (L1) + 1.0 × Complementary (orthogonality)
```

---

## 📈 Expected Results (1 Epoch Demo)

**Baseline Metrics:**
- Training samples: ~832 (80% of 1,040)
- Validation samples: ~104 (10%)
- Test samples: ~104 (10%)

**Typical Output (CPU, 1 epoch):**
- Validation PSNR: ~18-22 dB (baseline improvement; increases with more epochs)
- Validation SSIM: ~0.50-0.65
- Training time: 5-10 minutes

**For Production:**
- Increase `epochs` in `config.yaml` (e.g., 50-200)
- Expect PSNR > 28 dB, SSIM > 0.85 after convergence

---

## 🔧 Adjusting Configuration (Optional)

Edit `configs/config.yaml` before running notebook:

```yaml
training:
  epochs: 1        # Increase for longer training (e.g., 50)
  batch_size: 2    # Adjust based on available RAM
  lr: 0.0002       # Learning rate
  device: "cpu"    # Change to "cuda" if GPU available
```

---

## 🚀 Alternative: Standalone Scripts

If you prefer terminal execution (not interactive):

### Train
```powershell
.\.venv\Scripts\python.exe .\train.py --config .\configs\config.yaml
```

### Evaluate
```powershell
.\.venv\Scripts\python.exe .\evaluate.py --config .\configs\config.yaml --ckpt .\checkpoints\best.pth.tar
```

**Note:** The notebook provides richer inline visualization and is recommended for demonstration.

---

## 📝 Troubleshooting

### Notebook Kernel Issues
If kernel not found:
```powershell
python -m ipykernel install --user --name=dip_env
```
Then select `dip_env` kernel in VS Code.

### Out of Memory
Reduce `batch_size` in `config.yaml` to 1.

### Slow Training
CPU training is inherently slower. For production:
- Enable GPU (Intel Arc XPU or CUDA)
- Reduce dataset size temporarily
- Use mixed precision (FP16)

---

## 📚 Documentation References

- **Full Review:** `docs/PROFESSOR_REVIEW.md`
- **Step-by-Step CLI Guide:** `docs/PROJECT_STRUCTURE.md`
- **Intel Arc Setup:** `docs/INTEL_ARC_SETUP.md`

---

## ✅ Checklist for Presentation

- [ ] Environment activated (`.venv`)
- [ ] Notebook opened (`DEMO_NOTEBOOK.ipynb`)
- [ ] All cells executed sequentially
- [ ] Training curves displayed
- [ ] Comparison images generated in `outputs/`
- [ ] Metrics report reviewed (`outputs/metrics_report.txt`)
- [ ] Checkpoint saved (`checkpoints/best.pth.tar`)

---

**Ready to demonstrate!** 🎓 The notebook provides a complete end-to-end workflow with inline results perfect for professor presentation.

For questions or adjustments, refer to the main README or configuration files.
