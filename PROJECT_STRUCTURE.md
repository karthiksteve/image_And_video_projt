# Noise-Aware Content-Noise Complementary GAN for Low-Dose CT Denoising

**Project**: Noise Aware Content-Noise Complementary GAN with Local and Global Discrimination

## Simple Folder Structure

```
C:\Users\speak\Downloads\dip fresh_2.0\
├── images/           ← All PNG files (3684 CT slices)
├── pairs/            ← All NPZ paired files (noisy + clean)
├── checkpoints/      ← Saved model checkpoints
├── outputs/          ← Evaluation results (comparison images)
├── runs/             ← TensorBoard logs
├── scripts/          ← Helper scripts (convert, preprocess)
├── models/           ← Model definitions (networks.py)
├── configs/          ← Configuration (config.yaml)
├── train.py          ← Training script
├── evaluate.py       ← Evaluation script
└── utils.py          ← Utilities (PSNR, SSIM)
```

## Current Status

✅ **3684 PNG images** extracted from HDF5 → `images/`
✅ **1040 NPZ pairs** created (noisy/clean) → `pairs/`
✅ **All scripts updated** to use simple paths
✅ **Ready to train**

## Quick Commands

### 1. Convert more HDF5 to PNG (if needed)
```powershell
.\.venv\Scripts\python.exe .\scripts\convert_hdf5_to_png.py `
  --input_dir "C:\Users\speak\Downloads\dip_fresh\ground_truth_test" `
  --output_dir .\images
```

### 2. Create more paired NPZ files (if needed)
```powershell
.\.venv\Scripts\python.exe .\scripts\preprocess.py `
  --raw_dir .\images `
  --out_dir .\pairs `
  --mode simple --noise_level 0.05 `
  --no_compress --skip_existing
```

### 3. Train the GAN
```powershell
.\.venv\Scripts\python.exe .\train.py --config configs/config.yaml
```

### 4. Evaluate and generate comparison images
```powershell
.\.venv\Scripts\python.exe .\evaluate.py `
  --config configs/config.yaml `
  --ckpt checkpoints\checkpoint_epoch_2_best.pth.tar
```

### 5. View results
```powershell
# Open outputs folder to see before/after images
explorer outputs
```

## File Locations (Simple!)

- **Raw CT images**: `images/image_00000.png` ... `image_03683.png`
- **Training pairs**: `pairs/slice_0000.npz` ... `slice_1039.npz`
- **Model checkpoints**: `checkpoints/checkpoint_epoch_*.pth.tar`
- **Comparison images**: `outputs/compare_0000.png` ... (after evaluation)

## Model Architecture

**Generator**: UNet with dual outputs
- `clean_head`: Denoised image
- `noise_head`: Noise residual
- Constraint: clean + noise ≈ input

**Discriminators**:
- **Local (PatchGAN)**: Judges texture realism on patches
- **Global**: Judges whole-image anatomy

**Losses**:
- Adversarial (local + global)
- Content L1
- Noise-aware L1
- Complementary (orthogonality)

## Training Config

- Device: CPU
- Batch size: 2
- Epochs: 3 (quick demo)
- Learning rate: 0.0002
- Dataset: 1040 pairs (80% train / 10% val / 10% test)

## Next Steps

1. **Train**: Run `train.py` to train the model
2. **Monitor**: Use TensorBoard (`tensorboard --logdir runs`)
3. **Evaluate**: Run `evaluate.py` with best checkpoint
4. **Present**: Package `outputs/` images + checkpoint for demo
