"""
Benchmark Baseline Models for Low-Dose CT Denoising:
1. DnCNN (Zhang et al., IEEE TIP 2017) - Residual Learning Denoiser
2. RED-CNN (Chen et al., IEEE TMI 2017) - Residual Encoder-Decoder CNN (Clinical Gold Standard)
"""

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """
    DnCNN: Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising
    Zhang et al., IEEE Transactions on Image Processing, 2017.
    """
    def __init__(self, in_channels=1, num_layers=10, num_features=64):
        super().__init__()
        layers = []
        # First layer: Conv + ReLU
        layers.append(nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1, bias=False))
        layers.append(nn.ReLU(inplace=True))
        
        # Middle layers: Conv + BatchNorm + ReLU
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(num_features))
            layers.append(nn.ReLU(inplace=True))
            
        # Last layer: Conv (predicts noise residual)
        layers.append(nn.Conv2d(num_features, in_channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        # Predicts noise residual, subtracts from input to get clean reconstruction
        noise_residual = self.dncnn(x)
        clean = x - noise_residual
        return torch.clamp(clean, 0.0, 1.0)


class REDCNN(nn.Module):
    """
    RED-CNN: Low-dose CT with a residual encoder-decoder convolutional neural network
    Chen et al., IEEE Transactions on Medical Imaging, 2017.
    Architecture: 5 Conv encoder layers + 5 Deconv decoder layers with symmetric shortcut connections.
    """
    def __init__(self, in_channels=1, num_features=64):
        super().__init__()
        # Encoder
        self.conv1 = nn.Conv2d(in_channels, num_features, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.conv5 = nn.Conv2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        
        # Decoder (Transposed Convolutions / Deconvolutions)
        self.deconv1 = nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.deconv2 = nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.deconv3 = nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.deconv4 = nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=1, padding=2)
        self.deconv5 = nn.ConvTranspose2d(num_features, in_channels, kernel_size=5, stride=1, padding=2)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Encoder
        c1 = self.relu(self.conv1(x))
        c2 = self.relu(self.conv2(c1))
        c3 = self.relu(self.conv3(c2))
        c4 = self.relu(self.conv4(c3))
        c5 = self.relu(self.conv5(c4))
        
        # Decoder with residual shortcuts
        d1 = self.relu(self.deconv1(c5) + c4)
        d2 = self.relu(self.deconv2(d1))
        d3 = self.relu(self.deconv3(d2) + c2)
        d4 = self.relu(self.deconv4(d3))
        d5 = self.deconv5(d4) + x # Global residual connection
        
        return torch.clamp(self.relu(d5), 0.0, 1.0)
