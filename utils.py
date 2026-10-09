import math
import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim


def select_training_device():
    """Select the best available training accelerator in project priority order."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        properties = torch.cuda.get_device_properties(device)
        backend = "AMD ROCm" if torch.version.hip else "NVIDIA CUDA"
        print(
            f"Using {backend}: {properties.name} | "
            f"CUDA/ROCm cores (multiprocessors): {properties.multi_processor_count} | "
            f"VRAM: {properties.total_memory / (1024 ** 3):.2f} GB"
        )
        return device

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu")
        try:
            name = torch.xpu.get_device_name(0)
        except RuntimeError:
            name = "Intel Arc/XPU device"
        print(f"Using Intel Arc XPU: {name}")
        return device

    print("No supported CUDA/ROCm or Intel Arc XPU device found; using CPU.")
    return torch.device("cpu")


def psnr(a, b, data_range=1.0):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return compare_psnr(a, b, data_range=data_range)


def ssim(a, b, data_range=1.0):
    return compare_ssim(a, b, data_range=data_range)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        bestf = filename.replace('.pth.tar', '_best.pth.tar')
        torch.save(state, bestf)
