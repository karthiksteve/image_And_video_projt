import argparse
import yaml
import os
import torch
from torch.utils.data import DataLoader
from scripts.dataset import CTPairDataset
from models.networks import GeneratorUNetDual
from utils import psnr, ssim, select_training_device


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(config, checkpoint=None, num_samples=10, save_dir='outputs'):
    device = select_training_device()
    
    pairs_dir = config['data']['pairs_dir']
    if not os.path.exists(pairs_dir):
        if os.path.exists('essentials/pairs'):
            pairs_dir = 'essentials/pairs'
    
    ds = CTPairDataset(pairs_dir)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    G = GeneratorUNetDual(in_channels=1, base_features=config['model']['base_features']).to(device)

    # Auto-resolve checkpoint if None
    if not checkpoint:
        for cand in ['checkpoints/best.pth.tar', 'essentials/checkpoints/best.pth.tar', 'checkpoints/checkpoint_epoch_0.pth.tar']:
            if os.path.exists(cand):
                checkpoint = cand
                break

    if checkpoint and os.path.exists(checkpoint):
        print(f"Loading checkpoint: {checkpoint}")
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        G.load_state_dict(ck['G_state'])
    else:
        print("Warning: No checkpoint found or provided! Evaluating with uninitialized weights.")

    G.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    base_psnr = 0.0
    base_ssim = 0.0
    n = 0
    os.makedirs(save_dir, exist_ok=True)
    
    import matplotlib.pyplot as plt
    max_count = len(loader) if (num_samples is None or num_samples <= 0) else min(num_samples, len(loader))
    print(f"Evaluating {max_count} / {len(loader)} samples...")

    with torch.no_grad():
        for i, (noisy, clean) in enumerate(loader):
            if i >= max_count:
                break
            noisy = noisy.to(device); clean = clean.to(device)
            pred_clean, pred_noise = G(noisy)
            
            p_noisy = noisy.squeeze().cpu().numpy()
            p_clean = clean.squeeze().cpu().numpy()
            p_pred = pred_clean.squeeze().cpu().numpy()
            p_noise = pred_noise.squeeze().cpu().numpy()
            
            # Baseline metrics (Noisy vs Clean)
            b_psnr = psnr(p_noisy, p_clean)
            b_ssim = ssim(p_noisy, p_clean)
            base_psnr += b_psnr
            base_ssim += b_ssim

            # Denoised metrics (Pred vs Clean)
            d_psnr = psnr(p_pred, p_clean)
            d_ssim = ssim(p_pred, p_clean)
            total_psnr += d_psnr
            total_ssim += d_ssim

            # Save 4-panel visual comparison: Noisy, Denoised, Clean GT, Predicted Noise
            fig, ax = plt.subplots(1, 4, figsize=(16, 4))
            ax[0].imshow(p_noisy, cmap='gray')
            ax[0].set_title(f"Noisy Input\nPSNR: {b_psnr:.2f} dB, SSIM: {b_ssim:.3f}")
            ax[1].imshow(p_pred, cmap='gray')
            ax[1].set_title(f"Denoised Output\nPSNR: {d_psnr:.2f} dB, SSIM: {d_ssim:.3f}")
            ax[2].imshow(p_clean, cmap='gray')
            ax[2].set_title("Ground Truth (Clean)")
            ax[3].imshow(p_noise, cmap='gray')
            ax[3].set_title("Predicted Noise Residual")
            for a in ax:
                a.axis('off')
            plt.tight_layout()
            out_img_path = os.path.join(save_dir, f'comparison_{i+1:02d}.png')
            fig.savefig(out_img_path, dpi=150)
            plt.close(fig)
            n += 1

    avg_base_psnr = base_psnr / max(1, n)
    avg_base_ssim = base_ssim / max(1, n)
    avg_psnr = total_psnr / max(1, n)
    avg_ssim = total_ssim / max(1, n)

    print("-" * 50)
    print(f"Results across {n} sample(s):")
    print(f"  Noisy Baseline : PSNR = {avg_base_psnr:.2f} dB | SSIM = {avg_base_ssim:.4f}")
    print(f"  Denoised Output: PSNR = {avg_psnr:.2f} dB | SSIM = {avg_ssim:.4f}")
    print(f"  Gain           : +{avg_psnr - avg_base_psnr:.2f} dB PSNR | +{avg_ssim - avg_base_ssim:.4f} SSIM")
    print(f"  Comparison images saved to: {save_dir}/")
    print("-" * 50)

    # Save summary report
    report_path = os.path.join(save_dir, 'evaluation_summary.txt')
    with open(report_path, 'w') as f:
        f.write("Evaluation Summary\n")
        f.write(f"Checkpoint: {checkpoint}\n")
        f.write(f"Samples evaluated: {n}\n")
        f.write(f"Baseline (Noisy): PSNR={avg_base_psnr:.2f} dB, SSIM={avg_base_ssim:.4f}\n")
        f.write(f"Denoised Output:  PSNR={avg_psnr:.2f} dB, SSIM={avg_ssim:.4f}\n")
        f.write(f"Improvement:      +{avg_psnr - avg_base_psnr:.2f} dB PSNR, +{avg_ssim - avg_base_ssim:.4f} SSIM\n")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/config.yaml')
    p.add_argument('--ckpt', default=None)
    p.add_argument('--num_samples', type=int, default=10, help='Number of samples to evaluate (use -1 for all)')
    p.add_argument('--output_dir', default='outputs', help='Output directory for comparisons')
    args = p.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg, args.ckpt, num_samples=args.num_samples, save_dir=args.output_dir)
