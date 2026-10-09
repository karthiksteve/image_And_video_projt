"""
Training Pipeline for Proposed Novel Architecture:
Wavelet-Domain Complementary GAN (Wave-CompGAN) with Directional Attention
and Dual-Domain (Spatial + Wavelet) Discriminators for Low-Dose CT Denoising.

Usage:
  python train_wave_comp_gan.py --max_batches 5  # Quick test run
"""

import os
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from scripts.dataset import CTPairDataset
from models.networks import PatchDiscriminator
from models.novel_wave_comp_gan import (
    WaveCompGenerator,
    WaveletSpectrumDiscriminator,
    SobelEdgeLoss,
    WaveletSubbandOrthoLoss,
    DWT2D
)
from utils import psnr, ssim, select_training_device


def collate_fn(batch):
    noisy = torch.stack([b[0] for b in batch])
    clean = torch.stack([b[1] for b in batch])
    return noisy, clean


def random_crop_pair(noisy, clean, patch_size):
    """Crop one aligned training patch without changing the stored dataset."""
    if patch_size <= 0:
        return noisy, clean
    height, width = noisy.shape[-2:]
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"Configured patch_size={patch_size} exceeds input size "
            f"{height}x{width}."
        )
    top = torch.randint(0, height - patch_size + 1, ()).item()
    left = torch.randint(0, width - patch_size + 1, ()).item()
    return (
        noisy[..., top:top + patch_size, left:left + patch_size],
        clean[..., top:top + patch_size, left:left + patch_size],
    )


def backward_step(loss, optimizer, scaler, max_grad_norm):
    if not torch.isfinite(loss.detach()).item():
        return False
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]['params'], max_grad_norm
        )
        if not torch.isfinite(grad_norm).item():
            optimizer.zero_grad(set_to_none=True)
            return False
        scaler.step(optimizer)
    else:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]['params'], max_grad_norm
        )
        if not torch.isfinite(grad_norm).item():
            optimizer.zero_grad(set_to_none=True)
            return False
        optimizer.step()
    return True


def train_wave_comp(config_path='configs/config.yaml', max_batches=None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = select_training_device()
    epochs = cfg['training']['epochs']
    print(f"=== Training Wave-CompGAN on [{device}] for exactly {epochs} epochs ===")
    patch_size = cfg['model'].get('patch_size', 0)
    amp_enabled = bool(cfg['training'].get('amp', True)) and device.type != 'cpu'
    amp_dtype_name = cfg['training'].get('amp_dtype', 'float16')
    amp_dtype = getattr(torch, amp_dtype_name, None)
    if amp_dtype is None:
        amp_dtype = torch.float16
    if amp_enabled and amp_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("training.amp_dtype must be 'float16' or 'bfloat16'.")
    print(
        f"Training settings: batch_size={cfg['training']['batch_size']}, "
        f"patch_size={patch_size}, AMP={amp_enabled}"
    )
    max_grad_norm = float(cfg['training'].get('grad_clip_norm', 1.0))

    pairs_dir = cfg['data']['pairs_dir']
    if not os.path.exists(pairs_dir):
        pairs_dir = 'essentials/pairs'

    ds = CTPairDataset(pairs_dir)
    n = len(ds)
    tr_n = int(n * cfg['data']['train_split'])
    val_n = int(n * cfg['data']['val_split'])
    test_n = n - tr_n - val_n
    train_set, val_set, test_set = random_split(ds, [tr_n, val_n, test_n])

    loader_kwargs = {
        'num_workers': cfg['training'].get('num_workers', 0),
        'pin_memory': cfg['training'].get('pin_memory', False),
    }
    train_loader = DataLoader(
        train_set,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        **loader_kwargs,
    )

    # 1. Instantiate Generator & Dual-Domain Discriminators
    G = WaveCompGenerator(in_channels=1, base_features=cfg['model']['base_features']).to(device)
    D_spatial = PatchDiscriminator(in_ch=1).to(device)
    D_wavelet = WaveletSpectrumDiscriminator(in_ch=3).to(device) # Discriminates LH, HL, HH subbands

    # 2. Optimizers
    lr = cfg['training']['lr']
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_Ds = torch.optim.Adam(D_spatial.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_Dw = torch.optim.Adam(D_wavelet.parameters(), lr=lr, betas=(0.5, 0.999))

    # 3. Novel Objective Functions
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    sobel_loss_fn = SobelEdgeLoss().to(device)
    ortho_loss_fn = WaveletSubbandOrthoLoss().to(device)
    dwt_tool = DWT2D().to(device)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled and device.type == "cuda",
    )

    save_dir = cfg['training']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join('runs', 'wave_comp_gan'))

    best_psnr = 0.0

    for ep in range(epochs):
        G.train()
        D_spatial.train()
        D_wavelet.train()

        print(f"\n--- Epoch {ep+1}/{epochs} ---")
        for i, (noisy, clean) in enumerate(train_loader):
            if max_batches and i >= max_batches:
                break
            noisy, clean = random_crop_pair(noisy, clean, patch_size)
            noisy, clean = noisy.to(device), clean.to(device)

            # Generator Forward
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                pred_clean, pred_noise = G(noisy)
                recon = pred_clean + pred_noise

                _, real_lh, real_hl, real_hh = dwt_tool(clean)
                real_hf = torch.cat([real_lh, real_hl, real_hh], dim=1)
                _, fake_lh, fake_hl, fake_hh = dwt_tool(pred_clean)
                fake_hf = torch.cat([fake_lh, fake_hl, fake_hh], dim=1)

                out_real_s = D_spatial(clean)
                out_fake_s = D_spatial(recon.detach())
                loss_ds = bce(out_real_s, torch.ones_like(out_real_s)) + bce(
                    out_fake_s, torch.zeros_like(out_fake_s)
                )
            if not backward_step(loss_ds, opt_Ds, scaler, max_grad_norm):
                print(f"  [Batch {i+1}] Skipped non-finite spatial discriminator loss")
                continue

            # --- B. Update Wavelet Spectrum Discriminator ---
            opt_Dw.zero_grad()
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                out_real_w = D_wavelet(real_hf.detach())
                out_fake_w = D_wavelet(fake_hf.detach())
                loss_dw = bce(out_real_w, torch.ones_like(out_real_w)) + bce(
                    out_fake_w, torch.zeros_like(out_fake_w)
                )
            if not backward_step(loss_dw, opt_Dw, scaler, max_grad_norm):
                print(f"  [Batch {i+1}] Skipped non-finite wavelet discriminator loss")
                continue

            # --- C. Update Wave-Comp Generator ---
            opt_G.zero_grad()
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                adv_spatial = bce(D_spatial(recon), torch.ones_like(out_fake_s))
                adv_wavelet = bce(D_wavelet(fake_hf), torch.ones_like(out_fake_w))
                loss_adv = adv_spatial + adv_wavelet
                loss_content = l1(pred_clean, clean)
                loss_noise = l1(pred_noise, noisy - clean)
                loss_edge = sobel_loss_fn(pred_clean, clean)
                loss_ortho = ortho_loss_fn(pred_clean, pred_noise)
                loss_g = (
                    0.1 * loss_adv +
                    10.0 * loss_content +
                    5.0 * loss_noise +
                    2.0 * loss_edge +
                    1.0 * loss_ortho
                )
            if not backward_step(loss_g, opt_G, scaler, max_grad_norm):
                print(f"  [Batch {i+1}] Skipped non-finite generator loss")
                continue
            if scaler.is_enabled():
                scaler.update()

            if i % 10 == 0 or max_batches is not None:
                print(
                    f"  [Batch {i+1}/{len(train_loader)}] G: {loss_g.item():.4f} "
                    f"| Content: {loss_content.item():.4f} | Noise: {loss_noise.item():.4f} "
                    f"| Edge: {loss_edge.item():.4f} | Ortho: {loss_ortho.item():.4f}"
                )

        # Validation Pass
        G.eval()
        val_psnr, val_ssim, n_val = 0.0, 0.0, 0
        with torch.no_grad():
            for j, (noisy, clean) in enumerate(val_loader):
                if max_batches and j >= max_batches:
                    break
                noisy, clean = noisy.to(device), clean.to(device)
                pred_c, _ = G(noisy)
                if not torch.isfinite(pred_c).all():
                    val_psnr, val_ssim = float("nan"), float("nan")
                    break
                pc_np = pred_c.squeeze().cpu().numpy()
                c_np = clean.squeeze().cpu().numpy()
                val_psnr += psnr(pc_np, c_np)
                val_ssim += ssim(pc_np, c_np)
                n_val += 1

        val_psnr /= max(1, n_val)
        val_ssim /= max(1, n_val)
        print(f"Validation [Epoch {ep+1}]: PSNR = {val_psnr:.2f} dB, SSIM = {val_ssim:.4f}")

        torch.save(
            {
                'epoch': ep + 1,
                'G_state': G.state_dict(),
                'best_psnr': best_psnr,
                'val_ssim': val_ssim,
            },
            os.path.join(save_dir, 'wave_comp_latest.pth.tar'),
        )

        is_best = np.isfinite(val_psnr) and val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save(
                {
                    'epoch': ep + 1,
                    'G_state': G.state_dict(),
                    'best_psnr': best_psnr,
                    'val_ssim': val_ssim
                },
                os.path.join(save_dir, 'wave_comp_best.pth.tar')
            )
            print(f"  [*] Saved New Best Checkpoint -> wave_comp_best.pth.tar (PSNR: {best_psnr:.2f} dB)")

    writer.close()
    print("=== Training Complete ===")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--max_batches', type=int, default=None, help='Limit batches per epoch for quick test run')
    args = parser.parse_args()
    train_wave_comp(args.config, max_batches=args.max_batches)
