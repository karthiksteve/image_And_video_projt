"""
Novel Architecture: Wavelet-Domain Complementary GAN (Wave-CompGAN)
for Low-Dose CT Denoising with High-Frequency Directional Attention.

Key Innovations:
1. 2D Discrete Wavelet Transform (DWT/IDWT) for exact subband decomposition:
   - LL: Low-frequency structural anatomical base
   - LH: Horizontal high-frequency edges
   - HL: Vertical high-frequency edges
   - HH: Diagonal high-frequency edges & stochastic noise
2. Directional High-Frequency Attention Gate (DAG) to disentangle directional CT streak artifacts from genuine clinical edges.
3. Dual-Head Generator: Decoupled clean anatomical reconstruction and noise residual mapping with frequency-space complementary binding.
4. Flexible resolution support for non-power-of-two medical CT slices (e.g. 362x362, 512x512).
5. Frequency-Domain Subband Cosine Orthogonality Loss.
6. Sobel-Gradient Edge Preservation Loss.
7. Dual-Domain Discriminator (Spatial PatchGAN + Wavelet Spectrum Discriminator).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Exact 2D Haar Wavelet Transform & Inverse Wavelet Transform
# ==============================================================================

class DWT2D(nn.Module):
    """
    2D Discrete Haar Wavelet Transform.
    Decomposes (B, C, H, W) -> 4 subbands each of shape (B, C, ceil(H/2), ceil(W/2)).
    Returns (LL, LH, HL, HH).
    """
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        self.register_buffer('filters', filters)

    def forward(self, x):
        b, c, h, w = x.shape
        pad_h = (2 - h % 2) % 2
        pad_w = (2 - w % 2) % 2
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        weight = self.filters.repeat(c, 1, 1, 1)
        sub = F.conv2d(x, weight, stride=2, groups=c)
        ll = sub[:, 0::4, :, :]
        lh = sub[:, 1::4, :, :]
        hl = sub[:, 2::4, :, :]
        hh = sub[:, 3::4, :, :]
        return ll, lh, hl, hh


class IDWT2D(nn.Module):
    """
    2D Inverse Discrete Haar Wavelet Transform.
    Recombines (LL, LH, HL, HH) each of shape (B, C, H, W) -> (B, C, 2H, 2W).
    """
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filters', filters)

    def forward(self, ll, lh, hl, hh, target_h=None, target_w=None):
        b, c, h, w = ll.shape
        sub = torch.empty(b, 4 * c, h, w, device=ll.device, dtype=ll.dtype)
        sub[:, 0::4, :, :] = ll
        sub[:, 1::4, :, :] = lh
        sub[:, 2::4, :, :] = hl
        sub[:, 3::4, :, :] = hh
        weight = self.filters.repeat(c, 1, 1, 1)
        out = F.conv_transpose2d(sub, weight, stride=2, groups=c)
        if target_h is not None and target_w is not None:
            out = out[:, :, :target_h, :target_w]
        return out


# ==============================================================================
# 2. Directional High-Frequency Attention Gate (DAG)
# ==============================================================================

class DirectionalAttentionGate(nn.Module):
    """
    Directional Cross-Attention Gate across LH, HL, HH subbands.
    Learns to discern directional quantum streak artifacts from continuous anatomical edges.
    """
    def __init__(self, channels):
        super().__init__()
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, 3, kernel_size=1),
            nn.Sigmoid()
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 3, max(8, channels // 2), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, channels // 2), channels * 3, 1),
            nn.Sigmoid()
        )

    def forward(self, lh, hl, hh):
        hf_concat = torch.cat([lh, hl, hh], dim=1)  # (B, 3*C, H, W)
        ch_weight = self.channel_attn(hf_concat)
        hf_weighted = hf_concat * ch_weight
        
        sp_weights = self.spatial_attn(hf_weighted)
        w_lh = sp_weights[:, 0:1, :, :]
        w_hl = sp_weights[:, 1:2, :, :]
        w_hh = sp_weights[:, 2:3, :, :]
        
        # Clean anatomical edges
        clean_lh = lh * w_lh
        clean_hl = hl * w_hl
        clean_hh = hh * w_hh
        
        # Extracted noise streak residual
        noise_lh = lh * (1 - w_lh)
        noise_hl = hl * (1 - w_hl)
        noise_hh = hh * (1 - w_hh)
        
        return (clean_lh, clean_hl, clean_hh), (noise_lh, noise_hl, noise_hh)


# ==============================================================================
# 3. Wave-CompGAN Dual-Head Generator Architecture
# ==============================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """Upsampling block with dynamic padding to support arbitrary CT image resolutions."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        if diffX != 0 or diffY != 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class WaveCompGenerator(nn.Module):
    """
    Wave-CompGAN Generator:
    - Multi-scale Encoder
    - Wavelet Directional Bottleneck Disentanglement
    - Clean Decoder (Anatomy-preserving)
    - Noise Decoder (High-frequency residual tracking)
    """
    def __init__(self, in_channels=1, base_features=32):
        super().__init__()
        self.dwt = DWT2D()
        self.idwt = IDWT2D()
        
        # Encoder
        self.inc = DoubleConv(in_channels, base_features)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_features, base_features * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_features * 2, base_features * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_features * 4, base_features * 8))

        # Wavelet bottleneck decomposition (acts on base_features * 8 = 256 channels)
        self.dag = DirectionalAttentionGate(base_features * 8)
        self.clean_bottleneck_fusion = nn.Conv2d(base_features * 8 * 2, base_features * 8, 1)
        self.noise_bottleneck_fusion = nn.Conv2d(base_features * 8 * 2, base_features * 8, 1)

        # Clean Decoder
        self.up1_clean = Up(base_features * 8, base_features * 4)
        self.up2_clean = Up(base_features * 4, base_features * 2)
        self.up3_clean = Up(base_features * 2, base_features)
        self.clean_head = nn.Sequential(
            nn.Conv2d(base_features, base_features // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_features // 2, 1, 1),
            nn.Sigmoid()
        )

        # Noise Decoder
        self.up1_noise = Up(base_features * 8, base_features * 4)
        self.up2_noise = Up(base_features * 4, base_features * 2)
        self.up3_noise = Up(base_features * 2, base_features)
        self.noise_head = nn.Sequential(
            nn.Conv2d(base_features, base_features // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_features // 2, 1, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder forward
        x1 = self.inc(x)             # B, base, H, W
        x2 = self.down1(x1)          # B, base*2, H/2, W/2
        x3 = self.down2(x2)          # B, base*4, H/4, W/4
        x4 = self.down3(x3)          # B, base*8, H/8, W/8

        h4, w4 = x4.shape[2], x4.shape[3]

        # Wavelet-guided decomposition at bottleneck
        ll, lh, hl, hh = self.dwt(x4)

        # Directional Attention Gating on high-frequency subbands
        (c_lh, c_hl, c_hh), (n_lh, n_hl, n_hh) = self.dag(lh, hl, hh)

        # Reconstruct clean representation (contains structural LL + filtered edges)
        clean_latent = self.idwt(ll, c_lh, c_hl, c_hh, target_h=h4, target_w=w4)
        # For noise, suppress LL (structural anatomy) and reconstruct pure high-frequency residuals
        zero_ll = torch.zeros_like(ll)
        noise_latent = self.idwt(zero_ll, n_lh, n_hl, n_hh, target_h=h4, target_w=w4)

        # Fused bottleneck features
        clean_feat = self.clean_bottleneck_fusion(torch.cat([x4, clean_latent], dim=1))
        noise_feat = self.noise_bottleneck_fusion(torch.cat([x4, noise_latent], dim=1))

        # Clean Decoder Path
        u1_c = self.up1_clean(clean_feat, x3)
        u2_c = self.up2_clean(u1_c, x2)
        u3_c = self.up3_clean(u2_c, x1)
        pred_clean = self.clean_head(u3_c)

        # Noise Decoder Path
        u1_n = self.up1_noise(noise_feat, x3)
        u2_n = self.up2_noise(u1_n, x2)
        u3_n = self.up3_noise(u2_n, x1)
        pred_noise = self.noise_head(u3_n) * 0.5   # Scaled residual

        return pred_clean, pred_noise


# ==============================================================================
# 4. Multi-Domain Discriminator (Spatial PatchGAN + Wavelet Spectrum)
# ==============================================================================

class WaveletSpectrumDiscriminator(nn.Module):
    """
    Evaluates generated images directly in the Wavelet Domain (LH, HL, HH subbands),
    preventing over-smoothing and ensuring authentic CT noise distribution.
    """
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, 1, 4, stride=1, padding=1)
        )

    def forward(self, x):
        return self.net(x)


# ==============================================================================
# 5. Specialized Novel Losses for Low-Dose CT
# ==============================================================================

class SobelEdgeLoss(nn.Module):
    """
    Calculates gradient difference using 3x3 Sobel filters along X and Y axes.
    Preserves diagnostic anatomical boundaries (bone-soft tissue interfaces).
    """
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).unsqueeze(0).unsqueeze(0)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def forward(self, pred, target):
        grad_pred_x = F.conv2d(pred, self.kx, padding=1)
        grad_pred_y = F.conv2d(pred, self.ky, padding=1)
        grad_tgt_x = F.conv2d(target, self.kx, padding=1)
        grad_tgt_y = F.conv2d(target, self.ky, padding=1)
        loss = F.l1_loss(grad_pred_x, grad_tgt_x) + F.l1_loss(grad_pred_y, grad_tgt_y)
        return loss


class WaveletSubbandOrthoLoss(nn.Module):
    """
    Enforces statistical cosine orthogonality between reconstructed clean edges
    and estimated noise residual in the high-frequency wavelet subband domain.
    """
    def __init__(self):
        super().__init__()
        self.dwt = DWT2D()

    def forward(self, pred_clean, pred_noise):
        _, c_lh, c_hl, c_hh = self.dwt(pred_clean)
        _, n_lh, n_hl, n_hh = self.dwt(pred_noise)
        
        clean_hf = torch.cat([c_lh, c_hl, c_hh], dim=1).reshape(pred_clean.shape[0], -1)
        noise_hf = torch.cat([n_lh, n_hl, n_hh], dim=1).reshape(pred_noise.shape[0], -1)
        
        cos_sim = F.cosine_similarity(clean_hf, noise_hf, dim=1).abs().mean()
        return cos_sim
