# Noise Aware Content-Noise Complementary GAN (Demo)

This repository is a demo scaffold for "Noise Aware Content-Noise Complementary GAN with Local and Global Discrimination for Low-Dose CT Denoising".

Contents:
- `scripts/` : preprocessing, dataset, and utilities
- `models/`  : model definitions (generator + local/global discriminators)
- `train.py` : training loop
- `evaluate.py` : evaluation and image output
- `data/` : data/raw for originals and data/processed for preprocessed pairs

Quick start (PowerShell):
1. Create a venv and install requirements
   python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
2. Prepare data (see `scripts/preprocess.py`): place CT slices into `data/raw/normal/` then run preprocessing to generate low-dose/normal pairs
3. Train the proposed model for exactly 100 epochs:
   `python train_wave_comp_gan.py --config configs/config.yaml`
4. Evaluate: `python evaluate.py --config configs/config.yaml`

Training automatically selects devices in this order: NVIDIA CUDA, AMD ROCm,
Intel Arc XPU, then CPU. The selected device and available accelerator
information are printed before training. Use `--max_batches 5` only for a
100-epoch smoke test.

The default configuration is tuned for an Intel Arc A370M with 4 GB VRAM:
batch size 1, 128x128 random training patches, 16 base feature channels, and
BF16 autocast on the XPU. The learning rate is 0.0001 and gradients are
clipped to prevent mixed-precision GAN overflow. Validation still evaluates
full slices. On CUDA,
the same mixed-precision path also enables gradient scaling; Intel XPU uses
autocast without CUDA's gradient scaler because that scaler is not supported
by the XPU runtime. Non-finite losses or gradients are skipped, and
`checkpoints/wave_comp_latest.pth.tar` is updated after every epoch for
recovery.

See `docs/` for more details.
