# Project Review: Noise-Aware Complementary GAN for Low-Dose CT Denoising

Date: 2025-11-13

## 1. Scope & Goal
Implement and evaluate a GAN-based denoising framework combining:
- Dual-head UNet generator (clean reconstruction + noise residual head)
- Local PatchGAN discriminator (texture fidelity)
- Global discriminator (whole-image realism)
- Complementary losses: adversarial (local/global), L1 reconstruction, L1 residual, orthogonality penalty (planned)

## 2. What Is Completed
- Repository scaffold (data handling, models, training, evaluation scripts)
- HDF5 -> PNG conversion; 3,684 clean slices extracted to `images/`
- Partial noisy/clean pair generation: 1,040 NPZ pairs in `pairs/`
- Flattened directory structure for clarity: `images/`, `pairs/`, `checkpoints/`, `outputs/`
- Training & evaluation scripts unified via `configs/config.yaml`
- Intel Arc (GPU) fallback handled: currently CPU training
- Metrics implemented: PSNR, SSIM
- Resume-friendly preprocessing (skip existing, optional no compression)

## 3. Current Dataset Status
- Clean PNGs: 3,684
- Paired noisy/clean NPZs: 1,040 (need remaining ~2,644 for full coverage OR switch to on-the-fly noise generation)
- Noise mode used: simple Gaussian (σ=0.05). More realistic Poisson + Gaussian planned.

## 4. Demonstration Plan (Minimal)
1. Environment setup & dependency install
2. Optional completion of NPZ preprocessing (can be deferred for demo)
3. Short training run (e.g., 3–5 epochs) to produce baseline PSNR/SSIM
4. Evaluation script to generate comparison outputs
5. Present checkpoint + sample denoised images

## 5. Immediate Action Items
| Priority | Action | Command / Note |
|----------|--------|----------------|
| High | Run short training | `python train.py --config configs/config.yaml` |
| High | Evaluate best model | `python evaluate.py --config configs/config.yaml --checkpoint checkpoints/best.pt` |
| Medium | Complete preprocessing | `python scripts/preprocess.py --raw_dir images --out_dir pairs --mode simple --noise_level 0.05 --skip_existing --no_compress` |
| Medium | Add orthogonality loss term | Modify `train.py` & `models/networks.py` (planned) |
| Low | TorchScript export | Add export script (`export_torchscript.py`) |
| Low | On-the-fly noise option | Refactor `dataset.py` for dynamic noise |

## 6. Model & Loss Recap
- Generator outputs: clean_recon, noise_map
- Potential complementary constraint: encourage low correlation between clean_recon error and predicted noise_map
- Loss structure (current): `adv_local + adv_global + λ1*L1(clean,noisy_target) + λ2*L1(noise_map, (noisy - clean))`
- Planned addition: `λ3 * orthogonality_penalty`

## 7. Sample Metrics (Placeholder)
(Replace once training re-run post restructuring.)
- Epoch 1 (demo earlier subset): PSNR ≈ 20.6, SSIM ≈ 0.55 (illustrative; not final)

## 8. Risks / Next Enhancements
- Incomplete NPZ pairs may limit generalization
- CPU-only training is slower; acquiring proper GPU backend would accelerate convergence
- Current noise simulation simplistic; domain-specific physics could improve realism
- Need ablation to prove benefit of dual-head + complementary residual modeling

## 9. Reproducibility Notes
- Deterministic seeds recommended in `train.py` (random, numpy, torch)
- Version pinning via `requirements.txt`
- Checkpoints saved per epoch + best validation metric

## 10. Recommended Near-Term Deliverables (Professor-Facing)
1. Slides: Architecture diagram + data flow
2. Table: Completed vs Pending tasks
3. Qualitative panel: Noisy vs Denoised vs Ground Truth for 5 slices
4. Quantitative metrics: PSNR/SSIM for validation set across first 5 epochs
5. Roadmap: Realistic noise, full dataset pairing, orthogonality loss, extended training

---
Prepared for review. Update placeholder metrics once a fresh run completes.
