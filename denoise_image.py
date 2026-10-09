"""
Interactive Clinical Low-Dose CT Denoising Tool.

Usage:
  # 1. Denoise a specific image (PNG, JPG, NPZ, HDF5):
  python denoise_image.py --image images/image_00000.png --output outputs/denoised_result.png

  # 2. Denoise a paired NPZ slice (evaluates against clean ground truth):
  python denoise_image.py --image pairs/slice_0005.npz --output outputs/denoised_pair.png

  # 3. Test on a random slice from dataset:
  python denoise_image.py --random --output outputs/denoised_random.png

  # 4. Compare models on the same slice:
  python denoise_image.py --random --model wave_comp
  python denoise_image.py --random --model nac_gan
"""

import os
import sys
import glob
import random
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from models.novel_wave_comp_gan import WaveCompGenerator
from models.networks import GeneratorUNetDual
from models.baselines import REDCNN, DnCNN
from utils import psnr, ssim, select_training_device


def load_image_file(file_path):
    """Loads image from various medical / standard formats (PNG, JPG, NPZ, H5)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Image file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    clean_gt = None

    if ext == '.npz':
        data = np.load(file_path)
        noisy = data['noisy'].astype(np.float32)
        if 'clean' in data:
            clean_gt = data['clean'].astype(np.float32)
    elif ext == '.npy':
        noisy = np.load(file_path).astype(np.float32)
    elif ext in ['.h5', '.hdf5']:
        import h5py
        with h5py.File(file_path, 'r') as hf:
            keys = list(hf.keys())
            noisy = np.array(hf[keys[0]]).astype(np.float32)
            if len(noisy.shape) == 3:
                noisy = noisy[noisy.shape[0] // 2]  # take central slice
    else:
        # Standard image (PNG, JPG, TIFF)
        img = Image.open(file_path).convert('L')
        noisy = np.array(img, dtype=np.float32)

    # Normalize to [0, 1] if not already
    if noisy.max() > 1.0:
        noisy = noisy / 255.0
    if clean_gt is not None and clean_gt.max() > 1.0:
        clean_gt = clean_gt / 255.0

    return noisy, clean_gt


def load_denoiser(model_type='wave_comp', ckpt_path=None, device='cpu'):
    """Loads requested denoiser model with best available checkpoint."""
    if model_type == 'wave_comp':
        model = WaveCompGenerator(in_channels=1, base_features=32)
        default_ckpts = [
            'checkpoints/wave_comp_best.pth.tar',
            'checkpoints/wave_comp_epoch_100_best.pth.tar',
            'checkpoints/best.pth.tar'
        ]
    elif model_type == 'nac_gan':
        model = GeneratorUNetDual(in_channels=1, base_features=32)
        default_ckpts = ['checkpoints/best.pth.tar', 'essentials/checkpoints/best.pth.tar']
    elif model_type == 'red_cnn':
        model = REDCNN(in_channels=1, num_features=32)
        default_ckpts = []
    elif model_type == 'dncnn':
        model = DnCNN(in_channels=1, num_layers=8, num_features=32)
        default_ckpts = []
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Find checkpoint
    selected_ckpt = ckpt_path
    if not selected_ckpt:
        for c in default_ckpts:
            if os.path.exists(c):
                selected_ckpt = c
                break

    if selected_ckpt and os.path.exists(selected_ckpt):
        print(f"[*] Loading model weights from: {selected_ckpt}")
        ckpt = torch.load(selected_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt['G_state'] if 'G_state' in ckpt else ckpt
        try:
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"[!] Warning: Partial state load ({e})")
    else:
        print("[!] Note: Running with initialized model parameters.")

    model.to(device).eval()
    return model


def denoise(model, noisy_np, device='cpu'):
    """Executes single slice inference and returns denoised image and noise residual."""
    h, w = noisy_np.shape
    tensor_in = torch.from_numpy(noisy_np).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        if isinstance(model, (WaveCompGenerator, GeneratorUNetDual)):
            pred_clean, pred_noise = model(tensor_in)
            clean_np = pred_clean.squeeze().cpu().numpy()
            noise_np = pred_noise.squeeze().cpu().numpy()
        else:
            pred_clean = model(tensor_in)
            clean_np = pred_clean.squeeze().cpu().numpy()
            noise_np = noisy_np - clean_np

    clean_np = np.clip(clean_np, 0.0, 1.0)
    return clean_np, noise_np


def run_interactive_denoise(image_path=None, use_random=False, model_type='wave_comp', output_path='outputs/denoised_result.png'):
    device = select_training_device()
    print(f"=== Low-Dose CT Interactive Denoising Engine on [{device}] ===")

    # Select image
    if use_random or not image_path:
        cand_files = glob.glob('pairs/*.npz') or glob.glob('essentials/pairs/*.npz') or glob.glob('images/*.png')
        if not cand_files:
            raise FileNotFoundError("No sample images found in pairs/ or images/")
        image_path = random.choice(cand_files)
        print(f"[*] Selected random test slice: {image_path}")
    else:
        print(f"[*] Processing input image: {image_path}")

    noisy, clean_gt = load_image_file(image_path)
    model = load_denoiser(model_type=model_type, device=device)

    # Denoise
    denoised, noise_residual = denoise(model, noisy, device=device)

    # Compute Statistics & Metrics
    print("\n" + "=" * 60)
    print("CLINICAL RESTORATION REPORT")
    print("=" * 60)
    print(f"Input Image Size:      {noisy.shape[0]} × {noisy.shape[1]}")
    print(f"Noisy Input Intensity: Min={noisy.min():.4f}, Max={noisy.max():.4f}, Mean={noisy.mean():.4f}")
    print(f"Denoised Intensity:    Min={denoised.min():.4f}, Max={denoised.max():.4f}, Mean={denoised.mean():.4f}")
    print(f"Noise Field Range:     Min={noise_residual.min():.4f}, Max={noise_residual.max():.4f}, Std={noise_residual.std():.4f}")

    if clean_gt is not None:
        p_in = psnr(noisy, clean_gt)
        s_in = ssim(noisy, clean_gt)
        p_out = psnr(denoised, clean_gt)
        s_out = ssim(denoised, clean_gt)
        print("-" * 60)
        print(f"Noisy Input Baseline:  PSNR = {p_in:.2f} dB  |  SSIM = {s_in:.4f}")
        print(f"Denoised Output:       PSNR = {p_out:.2f} dB  |  SSIM = {s_out:.4f}")
        print(f"Diagnostic Gain:       +{p_out - p_in:.2f} dB PSNR  |  +{s_out - s_in:.4f} SSIM")
    print("=" * 60 + "\n")

    # Generate Visualization Figure
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    num_panels = 4 if clean_gt is not None else 3
    fig, axes = plt.subplots(1, num_panels, figsize=(5 * num_panels, 5))

    # Panel 1: Noisy Input
    axes[0].imshow(noisy, cmap='gray')
    axes[0].set_title(f"Input Low-Dose CT\n(Noise Std: {noisy.std():.3f})", fontsize=12)

    # Panel 2: Denoised Output
    axes[1].imshow(denoised, cmap='gray')
    axes[1].set_title(f"Denoised ({model_type.upper()})\n(Restored Anatomy)", fontsize=12, fontweight='bold', color='navy')

    # Panel 3: Extracted Noise Residual
    axes[2].imshow(noise_residual, cmap='coolwarm', vmin=-0.2, vmax=0.2)
    axes[2].set_title(f"Extracted Noise Field\n(Streak Residuals)", fontsize=12)

    # Panel 4: Ground Truth (if available)
    if clean_gt is not None:
        axes[3].imshow(clean_gt, cmap='gray')
        axes[3].set_title("Ground Truth Normal-Dose\n(Clinical Reference)", fontsize=12)

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[*] Visual diagnostic report saved to -> {output_path}")

    # Also save the raw clean denoised image as single PNG
    clean_png_path = output_path.replace('.png', '_clean_only.png')
    clean_uint8 = (denoised * 255.0).astype(np.uint8)
    Image.fromarray(clean_uint8).save(clean_png_path)
    print(f"[*] Standalone denoised slice saved to -> {clean_png_path}")

    return denoised, output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Interactive CT Denoising Engine")
    parser.add_argument('--image', type=str, default=None, help='Path to CT image (PNG, JPG, NPZ, HDF5)')
    parser.add_argument('--random', action='store_true', help='Pick random slice from dataset')
    parser.add_argument('--model', type=str, default='wave_comp', choices=['wave_comp', 'nac_gan', 'red_cnn', 'dncnn'])
    parser.add_argument('--output', type=str, default='outputs/denoised_result.png', help='Output figure path')
    args = parser.parse_args()

    run_interactive_denoise(
        image_path=args.image,
        use_random=args.random,
        model_type=args.model,
        output_path=args.output
    )
