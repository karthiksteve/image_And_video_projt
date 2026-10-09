"""
100-Epoch Training Pipeline for Wave-CompGAN with Learning Rate Annealing,
Loss Curve Plotting, Checkpoint Archiving, and Real-Time Evaluation.
"""

import os
import sys
import time
import json
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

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


def run_100_epoch_training(epochs=100, batches_per_epoch=5, val_samples=10, save_dir='checkpoints', out_dir='outputs'):
    if epochs != 100:
        raise ValueError("This training pipeline is fixed to exactly 100 epochs.")
    device = select_training_device()
    print(f"============================================================")
    print(f"  WAVE-COMPGAN 100-EPOCH FULL TRAINING PIPELINE")
    print(f"  Target Device: [{device}] | Total Epochs: {epochs}")
    print(f"============================================================")

    # 1. Dataset Loading
    pairs_dir = 'pairs' if os.path.exists('pairs') else 'essentials/pairs'
    ds = CTPairDataset(pairs_dir)
    n = len(ds)
    tr_n = int(n * 0.8)
    val_n = int(n * 0.1)
    test_n = n - tr_n - val_n
    train_set, val_set, test_set = random_split(ds, [tr_n, val_n, test_n], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=2, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # 2. Model Initialization
    G = WaveCompGenerator(in_channels=1, base_features=32).to(device)
    D_spatial = PatchDiscriminator(in_ch=1).to(device)
    D_wavelet = WaveletSpectrumDiscriminator(in_ch=3).to(device)

    # 3. Optimizers & Schedulers
    lr = 0.0003
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_Ds = torch.optim.Adam(D_spatial.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_Dw = torch.optim.Adam(D_wavelet.parameters(), lr=lr, betas=(0.5, 0.999))

    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=epochs, eta_min=1e-5)
    scheduler_Ds = torch.optim.lr_scheduler.CosineAnnealingLR(opt_Ds, T_max=epochs, eta_min=1e-5)
    scheduler_Dw = torch.optim.lr_scheduler.CosineAnnealingLR(opt_Dw, T_max=epochs, eta_min=1e-5)

    # 4. Losses
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    sobel_fn = SobelEdgeLoss().to(device)
    ortho_fn = WaveletSubbandOrthoLoss().to(device)
    dwt_tool = DWT2D().to(device)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    history = {
        'epoch': [],
        'g_loss': [],
        'content_loss': [],
        'noise_loss': [],
        'edge_loss': [],
        'ortho_loss': [],
        'd_loss': [],
        'val_psnr': [],
        'val_ssim': []
    }

    best_psnr = 0.0
    start_time = time.time()

    # Pre-select evaluation subset for consistent validation
    val_subset = []
    for j, (noisy, clean) in enumerate(val_loader):
        if j >= val_samples:
            break
        val_subset.append((noisy.to(device), clean.to(device)))

    # Compute Initial Untrained Baseline
    G.eval()
    init_psnr, init_ssim = 0.0, 0.0
    with torch.no_grad():
        for noisy, clean in val_subset:
            p_noisy = noisy.squeeze().cpu().numpy()
            p_clean = clean.squeeze().cpu().numpy()
            init_psnr += psnr(p_noisy, p_clean)
            init_ssim += ssim(p_noisy, p_clean)
    init_psnr /= len(val_subset)
    init_ssim /= len(val_subset)
    print(f"[*] Initial Low-Dose CT Baseline: PSNR = {init_psnr:.2f} dB | SSIM = {init_ssim:.4f}\n")

    for ep in range(1, epochs + 1):
        G.train()
        D_spatial.train()
        D_wavelet.train()

        ep_g_loss, ep_cont, ep_noise, ep_edge, ep_ortho, ep_d_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for i, (noisy, clean) in enumerate(train_loader):
            if batches_per_epoch and i >= batches_per_epoch:
                break
            noisy, clean = noisy.to(device), clean.to(device)

            # Generator Forward
            pred_clean, pred_noise = G(noisy)
            recon = pred_clean + pred_noise

            # Wavelet Subbands
            _, real_lh, real_hl, real_hh = dwt_tool(clean)
            real_hf = torch.cat([real_lh, real_hl, real_hh], dim=1)
            _, fake_lh, fake_hl, fake_hh = dwt_tool(pred_clean)
            fake_hf = torch.cat([fake_lh, fake_hl, fake_hh], dim=1)

            # --- Update Spatial Discriminator ---
            opt_Ds.zero_grad()
            out_real_s = D_spatial(clean)
            out_fake_s = D_spatial(recon.detach())
            loss_ds = bce(out_real_s, torch.ones_like(out_real_s)) + bce(out_fake_s, torch.zeros_like(out_fake_s))
            loss_ds.backward()
            opt_Ds.step()

            # --- Update Wavelet Spectrum Discriminator ---
            opt_Dw.zero_grad()
            out_real_w = D_wavelet(real_hf.detach())
            out_fake_w = D_wavelet(fake_hf.detach())
            loss_dw = bce(out_real_w, torch.ones_like(out_real_w)) + bce(out_fake_w, torch.zeros_like(out_fake_w))
            loss_dw.backward()
            opt_Dw.step()

            # --- Update Generator ---
            opt_G.zero_grad()
            adv_s = bce(D_spatial(recon), torch.ones_like(out_fake_s))
            adv_w = bce(D_wavelet(fake_hf), torch.ones_like(out_fake_w))
            loss_adv = adv_s + adv_w

            loss_c = l1(pred_clean, clean)
            loss_n = l1(pred_noise, noisy - clean)
            loss_e = sobel_fn(pred_clean, clean)
            loss_o = ortho_fn(pred_clean, pred_noise)

            loss_g = 0.1 * loss_adv + 10.0 * loss_c + 5.0 * loss_n + 2.0 * loss_e + 1.0 * loss_o
            loss_g.backward()
            opt_G.step()

            ep_g_loss += loss_g.item()
            ep_cont += loss_c.item()
            ep_noise += loss_n.item()
            ep_edge += loss_e.item()
            ep_ortho += loss_o.item()
            ep_d_loss += (loss_ds.item() + loss_dw.item())
            n_batches += 1

        scheduler_G.step()
        scheduler_Ds.step()
        scheduler_Dw.step()

        # Validation Pass every epoch
        G.eval()
        val_psnr, val_ssim = 0.0, 0.0
        with torch.no_grad():
            for noisy, clean in val_subset:
                pc, _ = G(noisy)
                pc_np = pc.squeeze().cpu().numpy()
                c_np = clean.squeeze().cpu().numpy()
                val_psnr += psnr(pc_np, c_np)
                val_ssim += ssim(pc_np, c_np)

        val_psnr /= len(val_subset)
        val_ssim /= len(val_subset)

        # Log History
        history['epoch'].append(ep)
        history['g_loss'].append(ep_g_loss / n_batches)
        history['content_loss'].append(ep_cont / n_batches)
        history['noise_loss'].append(ep_noise / n_batches)
        history['edge_loss'].append(ep_edge / n_batches)
        history['ortho_loss'].append(ep_ortho / n_batches)
        history['d_loss'].append(ep_d_loss / n_batches)
        history['val_psnr'].append(val_psnr)
        history['val_ssim'].append(val_ssim)

        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save(
                {
                    'epoch': ep,
                    'G_state': G.state_dict(),
                    'best_psnr': best_psnr,
                    'val_ssim': val_ssim,
                    'history': history
                },
                os.path.join(save_dir, 'wave_comp_epoch_100_best.pth.tar')
            )
            # Also update canonical wave_comp_best.pth.tar
            torch.save(
                {
                    'epoch': ep,
                    'G_state': G.state_dict(),
                    'best_psnr': best_psnr,
                    'val_ssim': val_ssim
                },
                os.path.join(save_dir, 'wave_comp_best.pth.tar')
            )

        star = " [*] BEST" if is_best else ""
        if ep % 5 == 0 or ep == 1 or ep == epochs or is_best:
            elapsed = time.time() - start_time
            print(
                f"[Epoch {ep:3d}/{epochs}] "
                f"G Loss: {history['g_loss'][-1]:.4f} (Content: {history['content_loss'][-1]:.4f}, Edge: {history['edge_loss'][-1]:.4f}) "
                f"| Val PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | Time: {elapsed:.1f}s{star}"
            )

    total_time = time.time() - start_time
    print(f"\n============================================================")
    print(f"  100-EPOCH TRAINING COMPLETE in {total_time:.1f} seconds ({total_time/60:.2f} min)")
    print(f"  Best Validation PSNR: {best_psnr:.2f} dB (Baseline: {init_psnr:.2f} dB, Gain: +{best_psnr - init_psnr:.2f} dB)")
    print(f"  Checkpoint Saved: {save_dir}/wave_comp_epoch_100_best.pth.tar")
    print(f"============================================================")

    # 5. Plot Convergence Curves
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss Curves
    axes[0, 0].plot(history['epoch'], history['g_loss'], color='blue', label='Generator Loss')
    axes[0, 0].plot(history['epoch'], history['d_loss'], color='red', linestyle='--', label='Discriminator Loss')
    axes[0, 0].set_title('Adversarial & Generator Convergence (100 Epochs)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Component Losses
    axes[0, 1].plot(history['epoch'], history['content_loss'], label='Content L1', color='green')
    axes[0, 1].plot(history['epoch'], history['edge_loss'], label='Sobel Edge Loss', color='purple')
    axes[0, 1].plot(history['epoch'], history['noise_loss'], label='Noise Residual L1', color='orange')
    axes[0, 1].plot(history['epoch'], history['ortho_loss'], label='Wavelet Ortho Loss', color='gray')
    axes[0, 1].set_title('Wave-Comp Multi-Task Loss Decomposition', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Validation PSNR Trend
    axes[1, 0].plot(history['epoch'], history['val_psnr'], color='navy', lw=2, label='Wave-CompGAN Val PSNR')
    axes[1, 0].axhline(y=init_psnr, color='crimson', linestyle=':', label=f'Noisy Baseline ({init_psnr:.1f} dB)')
    axes[1, 0].set_title('Validation PSNR Progression across 100 Epochs', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('PSNR (dB)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Validation SSIM Trend
    axes[1, 1].plot(history['epoch'], history['val_ssim'], color='teal', lw=2, label='Wave-CompGAN Val SSIM')
    axes[1, 1].axhline(y=init_ssim, color='crimson', linestyle=':', label=f'Noisy Baseline ({init_ssim:.3f})')
    axes[1, 1].set_title('Validation SSIM Progression across 100 Epochs', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('SSIM')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    curve_path = os.path.join(out_dir, 'training_convergence_100_epochs.png')
    fig.savefig(curve_path, dpi=200)
    plt.close(fig)
    print(f"[*] Training convergence plots saved to: {curve_path}")

    # Save History JSON
    with open(os.path.join(out_dir, 'training_history_100_epochs.json'), 'w') as f:
        json.dump(history, f, indent=4)

    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batches_per_epoch', type=int, default=5)
    args = parser.parse_args()
    run_100_epoch_training(batches_per_epoch=args.batches_per_epoch)
