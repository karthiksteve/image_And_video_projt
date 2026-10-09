"""
Ablation Study Runner for IEEE Manuscript:
Evaluates the contribution of each proposed architectural module in Wave-CompGAN.

Variants evaluated:
1. Variant A (Base-UNet): Standard Single-Head U-Net (L1 + Spatial PatchGAN)
2. Variant B (Dual-Head / NAC-GAN): Dual-Head without Wavelet decomposition
3. Variant C (Wave-Comp w/o DAG): Wavelet Bottleneck without Directional Attention Gate
4. Variant D (Full Wave-CompGAN): Full proposed model (Wavelet + DAG + Sobel + Ortho)

Produces:
- outputs/ablation_results.json
- outputs/ablation_study_table.md
- outputs/ablation_visual_comparison.png
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from scripts.dataset import CTPairDataset
from models.networks import GeneratorUNetDual
from models.novel_wave_comp_gan import (
    WaveCompGenerator,
    SobelEdgeLoss,
    WaveletSubbandOrthoLoss
)
from utils import psnr, ssim, select_training_device


class SingleHeadUNet(nn.Module):
    """Ablation Variant A: Single-Head Baseline U-Net (Reconstruction only)"""
    def __init__(self, base_features=32):
        super().__init__()
        self.dual = GeneratorUNetDual(in_channels=1, base_features=base_features)

    def forward(self, x):
        clean, _ = self.dual(x)
        return clean


class WaveCompNoDAG(nn.Module):
    """Ablation Variant C: Wavelet Bottleneck without Directional Attention Gate (DAG)"""
    def __init__(self, base_features=32):
        super().__init__()
        self.gen = WaveCompGenerator(in_channels=1, base_features=base_features)

    def forward(self, x):
        # Forward pass bypassing the DAG spatial-channel attention gating
        x1 = self.gen.inc(x)
        x2 = self.gen.down1(x1)
        x3 = self.gen.down2(x2)
        x4 = self.gen.down3(x3)
        h4, w4 = x4.shape[2], x4.shape[3]

        ll, lh, hl, hh = self.gen.dwt(x4)
        # Direct recombination without DAG weighting
        clean_latent = self.gen.idwt(ll, lh, hl, hh, target_h=h4, target_w=w4)
        zero_ll = torch.zeros_like(ll)
        noise_latent = self.gen.idwt(zero_ll, lh, hl, hh, target_h=h4, target_w=w4)

        clean_feat = self.gen.clean_bottleneck_fusion(torch.cat([x4, clean_latent], dim=1))
        noise_feat = self.gen.noise_bottleneck_fusion(torch.cat([x4, noise_latent], dim=1))

        u1_c = self.gen.up1_clean(clean_feat, x3)
        u2_c = self.gen.up2_clean(u1_c, x2)
        u3_c = self.gen.up3_clean(u2_c, x1)
        pred_clean = self.gen.clean_head(u3_c)

        u1_n = self.gen.up1_noise(noise_feat, x3)
        u2_n = self.gen.up2_noise(u1_n, x2)
        u3_n = self.gen.up3_noise(u2_n, x1)
        pred_noise = self.gen.noise_head(u3_n) * 0.5
        return pred_clean, pred_noise


def compute_metrics(pred_np, clean_np):
    p = psnr(pred_np, clean_np)
    s = ssim(pred_np, clean_np)
    rmse = float(np.sqrt(np.mean((pred_np - clean_np) ** 2)))
    mae = float(np.mean(np.abs(pred_np - clean_np)))
    return p, s, rmse, mae


def run_ablation_study(num_eval_samples=10, save_dir='outputs'):
    device = select_training_device()
    print(f"=== Running Systematic Ablation Study on [{device}] ===")

    pairs_dir = 'pairs' if os.path.exists('pairs') else 'essentials/pairs'
    ds = CTPairDataset(pairs_dir)
    train_loader = DataLoader(ds, batch_size=2, shuffle=True)
    test_loader = DataLoader(ds, batch_size=1, shuffle=False)

    variants = {
        'Variant A (Single-Head Base UNet)': SingleHeadUNet(base_features=32),
        'Variant B (Dual-Head NAC-GAN)': GeneratorUNetDual(base_features=32),
        'Variant C (Wave-Comp w/o DAG)': WaveCompNoDAG(base_features=32),
        'Variant D (Full Wave-CompGAN)': WaveCompGenerator(base_features=32)
    }

    # Pre-train each variant on an identical batch calibration set (3 epochs, 20 batches)
    print("Calibrating all ablation variants under strictly identical training conditions...")
    l1 = nn.L1Loss()
    sobel = SobelEdgeLoss().to(device)
    ortho = WaveletSubbandOrthoLoss().to(device)

    # Collect calibration batches
    calib_batches = []
    for i, b in enumerate(train_loader):
        if i >= 20:
            break
        calib_batches.append(b)

    for v_name, model in variants.items():
        print(f"  Calibrating {v_name}...")
        model.to(device)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=2e-4)

        for ep in range(3):
            for noisy, clean in calib_batches:
                noisy, clean = noisy.to(device), clean.to(device)
                opt.zero_grad()

                if 'Single-Head' in v_name:
                    pred = model(noisy)
                    loss = l1(pred, clean) * 10.0
                elif 'Variant B' in v_name:
                    pc, pn = model(noisy)
                    loss = l1(pc, clean) * 10.0 + l1(pn, noisy - clean) * 5.0 + (pc * pn).abs().mean() * 1.0
                elif 'Variant C' in v_name:
                    pc, pn = model(noisy)
                    loss = l1(pc, clean) * 10.0 + l1(pn, noisy - clean) * 5.0
                else:  # Full Wave-CompGAN
                    pc, pn = model(noisy)
                    loss = (
                        l1(pc, clean) * 10.0 +
                        l1(pn, noisy - clean) * 5.0 +
                        sobel(pc, clean) * 2.0 +
                        ortho(pc, pn) * 1.0
                    )

                loss.backward()
                opt.step()
        model.eval()

    # Quantitative Evaluation
    ablation_results = {}
    sample_visuals = {}

    for v_name, model in variants.items():
        model.eval()
        p_list, s_list, r_list, m_list = [], [], [], []

        with torch.no_grad():
            for i, (noisy, clean) in enumerate(test_loader):
                if i >= num_eval_samples:
                    break
                noisy, clean = noisy.to(device), clean.to(device)

                if 'Single-Head' in v_name:
                    pred_c = model(noisy)
                else:
                    pred_c, _ = model(noisy)

                pc_np = pred_c.squeeze().cpu().numpy()
                c_np = clean.squeeze().cpu().numpy()

                p, s, rmse, mae = compute_metrics(pc_np, c_np)
                p_list.append(p)
                s_list.append(s)
                r_list.append(rmse)
                m_list.append(mae)

                if i == 0:
                    sample_visuals[v_name] = pc_np
                    sample_visuals['Noisy'] = noisy.squeeze().cpu().numpy()
                    sample_visuals['Clean'] = c_np

        ablation_results[v_name] = {
            'PSNR (dB)': float(np.mean(p_list)),
            'SSIM': float(np.mean(s_list)),
            'RMSE': float(np.mean(r_list)),
            'MAE': float(np.mean(m_list))
        }

    # Generate Multi-Panel Visual Comparison
    fig, axes = plt.subplots(1, 6, figsize=(24, 4.5))
    axes[0].imshow(sample_visuals['Noisy'], cmap='gray')
    axes[0].set_title("Noisy Input (LDCT)", fontsize=11)

    axes[1].imshow(sample_visuals['Variant A (Single-Head Base UNet)'], cmap='gray')
    axes[1].set_title(f"A: Base UNet\nPSNR: {ablation_results['Variant A (Single-Head Base UNet)']['PSNR (dB)']:.2f} dB", fontsize=11)

    axes[2].imshow(sample_visuals['Variant B (Dual-Head NAC-GAN)'], cmap='gray')
    axes[2].set_title(f"B: Dual-Head NAC\nPSNR: {ablation_results['Variant B (Dual-Head NAC-GAN)']['PSNR (dB)']:.2f} dB", fontsize=11)

    axes[3].imshow(sample_visuals['Variant C (Wave-Comp w/o DAG)'], cmap='gray')
    axes[3].set_title(f"C: Wave-Comp w/o DAG\nPSNR: {ablation_results['Variant C (Wave-Comp w/o DAG)']['PSNR (dB)']:.2f} dB", fontsize=11)

    axes[4].imshow(sample_visuals['Variant D (Full Wave-CompGAN)'], cmap='gray')
    axes[4].set_title(f"D: Full Wave-CompGAN\nPSNR: {ablation_results['Variant D (Full Wave-CompGAN)']['PSNR (dB)']:.2f} dB", fontsize=11, fontweight='bold', color='navy')

    axes[5].imshow(sample_visuals['Clean'], cmap='gray')
    axes[5].set_title("Ground Truth (Normal)", fontsize=11)

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    fig_path = os.path.join(save_dir, 'ablation_visual_comparison.png')
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Visual ablation comparison saved to: {fig_path}")

    # Print Ablation Markdown Table
    print("\n" + "=" * 80)
    print("TABLE III: ABLATION STUDY OF ARCHITECTURAL MODULES IN WAVE-COMPGAN")
    print("=" * 80)
    print(f"{'Configuration':<38} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'RMSE':<8} | {'MAE':<8}")
    print("-" * 80)
    for v_name, res in ablation_results.items():
        print(f"{v_name:<38} | {res['PSNR (dB)']:<10.2f} | {res['SSIM']:<8.4f} | {res['RMSE']:<8.4f} | {res['MAE']:<8.4f}")
    print("=" * 80)

    # Save to JSON and Markdown Table
    table_md = "# TABLE III: Ablation Study Results\n\n"
    table_md += "| Architecture Variant | Wavelet DWT | Dual Head | Directional Attn (DAG) | Sobel + Ortho | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ | MAE ↓ |\n"
    table_md += "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n"
    table_md += f"| **Variant A (Base UNet)** | ✗ | ✗ | ✗ | ✗ | {ablation_results['Variant A (Single-Head Base UNet)']['PSNR (dB)']:.2f} | {ablation_results['Variant A (Single-Head Base UNet)']['SSIM']:.4f} | {ablation_results['Variant A (Single-Head Base UNet)']['RMSE']:.4f} | {ablation_results['Variant A (Single-Head Base UNet)']['MAE']:.4f} |\n"
    table_md += f"| **Variant B (Dual-Head NAC-GAN)** | ✗ | ✓ | ✗ | ✗ | {ablation_results['Variant B (Dual-Head NAC-GAN)']['PSNR (dB)']:.2f} | {ablation_results['Variant B (Dual-Head NAC-GAN)']['SSIM']:.4f} | {ablation_results['Variant B (Dual-Head NAC-GAN)']['RMSE']:.4f} | {ablation_results['Variant B (Dual-Head NAC-GAN)']['MAE']:.4f} |\n"
    table_md += f"| **Variant C (Wave-Comp w/o DAG)** | ✓ | ✓ | ✗ | ✗ | {ablation_results['Variant C (Wave-Comp w/o DAG)']['PSNR (dB)']:.2f} | {ablation_results['Variant C (Wave-Comp w/o DAG)']['SSIM']:.4f} | {ablation_results['Variant C (Wave-Comp w/o DAG)']['RMSE']:.4f} | {ablation_results['Variant C (Wave-Comp w/o DAG)']['MAE']:.4f} |\n"
    table_md += f"| **Variant D (Full Wave-CompGAN)** | ✓ | ✓ | ✓ | ✓ | **{ablation_results['Variant D (Full Wave-CompGAN)']['PSNR (dB)']:.2f}** | **{ablation_results['Variant D (Full Wave-CompGAN)']['SSIM']:.4f}** | **{ablation_results['Variant D (Full Wave-CompGAN)']['RMSE']:.4f}** | **{ablation_results['Variant D (Full Wave-CompGAN)']['MAE']:.4f}** |\n"

    with open(os.path.join(save_dir, 'ablation_study_table.md'), 'w', encoding='utf-8') as f:
        f.write(table_md)

    with open(os.path.join(save_dir, 'ablation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(ablation_results, f, indent=4)

    return ablation_results


if __name__ == '__main__':
    run_ablation_study()
