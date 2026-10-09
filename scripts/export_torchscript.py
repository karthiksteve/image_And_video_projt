"""Export the trained Generator to TorchScript for portable inference.
Usage:
  python scripts/export_torchscript.py --ckpt checkpoints/best.pth.tar --out checkpoints/generator_scripted.pt
"""
import argparse
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.networks import GeneratorUNetDual
import yaml
from utils import select_training_device


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/config.yaml')
    p.add_argument('--ckpt', required=True, help='Path to best checkpoint (best.pth.tar)')
    p.add_argument('--out', default='checkpoints/generator_scripted.pt')
    args = p.parse_args()

    cfg = load_config(args.config)
    device = select_training_device()
    G = GeneratorUNetDual(in_channels=1, base_features=cfg['model']['base_features']).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(ck['G_state'])
    G.eval()

    # Example input (1, 1, patch_size, patch_size) using patch_size from config or 256 fallback
    patch_size = cfg['model'].get('patch_size', 256)
    example = torch.randn(1, 1, patch_size, patch_size, device=device)

    with torch.no_grad():
        scripted = torch.jit.trace(G, example)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    scripted.save(args.out)
    print(f'TorchScript model saved to {args.out}')


if __name__ == '__main__':
    main()
