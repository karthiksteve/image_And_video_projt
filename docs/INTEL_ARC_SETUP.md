# Intel Arc GPU Setup Guide

This guide helps you set up PyTorch with Intel Arc GPU (A370M) support for accelerated training.

## Prerequisites

- Intel Arc A370M GPU
- Windows 11 (recommended for Arc support)
- Python 3.9-3.11 (3.10 recommended)

## Installation Steps

### Option 1: Intel Extension for PyTorch (Recommended)

1. **Install Intel GPU drivers** (if not already installed):
   - Download latest Arc drivers from Intel website
   - https://www.intel.com/content/www/us/en/download/726609/intel-arc-graphics-windows-dch-driver.html

2. **Create virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install PyTorch with Intel Extension**:
   ```powershell
   # Install PyTorch CPU version first
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   
   # Install Intel Extension for PyTorch
   pip install intel-extension-for-pytorch
   
   # Install oneMKL (Intel's optimized math library)
   pip install onednn
   ```

4. **Install remaining dependencies**:
   ```powershell
   pip install numpy scikit-image scipy matplotlib tensorboard tqdm pyyaml opencv-python pillow
   ```

5. **Verify Intel Arc GPU is detected**:
   ```powershell
   python -c "import torch; import intel_extension_for_pytorch as ipex; print('XPU available:', torch.xpu.is_available()); print('Device:', torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'None')"
   ```

### Option 2: If Intel Extension Doesn't Work - Use CPU with Optimizations

```powershell
# Standard PyTorch installation
pip install torch torchvision
pip install -r requirements.txt

# Set device to 'cpu' in configs/config.yaml
# Use Intel MKL for faster CPU training:
pip install intel-openmp mkl mkl-include
```

## Configuration

The project is already configured for Intel Arc:
- `configs/config.yaml` has `device: "xpu"` set
- `train.py` and `evaluate.py` detect Intel XPU automatically
- Falls back to CPU if XPU is unavailable

## Performance Tips

### For Intel Arc GPU (XPU):
```yaml
# configs/config.yaml - optimized for Arc A370M (4GB VRAM)
training:
  batch_size: 4      # Reduce to 2 if out of memory
  epochs: 20
  device: "xpu"
```

### For CPU fallback:
```yaml
training:
  batch_size: 2      # Smaller batches for CPU
  epochs: 10         # Fewer epochs for faster demo
  device: "cpu"
```

## Troubleshooting

### Issue: "torch.xpu not available"
**Solution**: Intel Extension not installed correctly
```powershell
pip uninstall intel-extension-for-pytorch
pip install intel-extension-for-pytorch --upgrade
```

### Issue: "Out of memory" on Arc A370M
**Solution**: Reduce batch size
```yaml
# configs/config.yaml
training:
  batch_size: 2  # or even 1
```

### Issue: Training is slow on XPU
**Solution**: Check driver version and update:
```powershell
# Check current driver
python -c "import torch; import intel_extension_for_pytorch as ipex; print(torch.__version__, ipex.__version__)"
```

### Issue: Import errors
**Solution**: Install missing packages:
```powershell
pip install intel-extension-for-pytorch onednn torch torchvision
```

## Benchmark Performance

Expected training speeds on Intel Arc A370M:
- **With XPU acceleration**: ~5-8 seconds/epoch (batch_size=4, 100 images)
- **CPU fallback**: ~20-30 seconds/epoch (batch_size=2, 100 images)

## Running Training

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Verify GPU
python -c "import torch; print('XPU:', torch.xpu.is_available() if hasattr(torch, 'xpu') else False)"

# Train
python train.py --config configs/config.yaml

# The script will automatically print which device it's using
```

## Additional Resources

- Intel Extension for PyTorch Docs: https://intel.github.io/intel-extension-for-pytorch/
- Intel Arc GPU Support: https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/desktop/a-series/overview.html
- PyTorch Intel Support: https://pytorch.org/tutorials/recipes/recipes/intel_extension_for_pytorch.html
