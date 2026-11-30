#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIACNet: Composite Improved Attention Convolutional Network for MI-EEG.

Based on: Liao et al. (2025) "A composite improved attention convolutional
network for motor imagery EEG classification" Frontiers in Neuroscience.
DOI: 10.3389/fnins.2025.1543508

Architecture per paper (Table 1 hyperparameters):
- CV1 branch: F1=16 temporal filters, KC1=32 kernel, D=2 depth mult
- CV2 branch: F3=32 temporal filters, KC3=64 kernel, D=2 depth mult
- Both: avg pool size=8, dropout=0.3, ELU activation
- IAT block: reduction ratio=8, stochastic pooling + avg/max
- TC block: 2 residual blocks, KT=4 kernel, 32 filters, dropout=0.3
- Multi-level concatenation: IAT_out + TC_out + CV2_out -> FC -> softmax

Adaptations for this codebase (declared explicitly):
1. Input sampling: 128 Hz (vs paper's 250 Hz), 2s window = 256 samples
   (paper uses 4s trials at 250 Hz = 1000 samples).
2. Temporal pooling reduces 256 -> 32 -> 4 (vs paper's ~1000 -> 125 -> 16).
3. TC block receptive field (19) exceeds our sequence length (4);
   dilated convs operate with heavy padding - noted as limitation.
4. Spatial attention 7x7 kernel on (1, 4) spatial dims uses padding='same'.
5. Stochastic pooling implemented as differentiable approximation during
   training (multinomial sampling), deterministic (argmax) at eval.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with max-norm constraint on weights (per EEGNet)."""
    def __init__(self, *args, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(
            self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class StochasticPooling2d(nn.Module):
    """Stochastic pooling (Zeiler & Fergus, 2013) for 2D feature maps.

    During training: samples locations proportionally to activation values.
    During eval: uses argmax (deterministic) for stability.
    """
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size
        self.padding = padding

    def forward(self, x):
        # x: (B, C, H, W)
        if not self.training:
            # Deterministic max pooling at eval
            return F.max_pool2d(x, self.kernel_size, self.stride, self.padding)

        # Training: stochastic pooling
        B, C, H, W = x.shape
        kh, kw = (self.kernel_size, self.kernel_size) if isinstance(self.kernel_size, int) else self.kernel_size
        sh, sw = (self.stride, self.stride) if isinstance(self.stride, int) else self.stride

        # Unfold to get pooling regions
        x_unfold = F.unfold(x, kernel_size=(kh, kw), stride=(sh, sw), padding=self.padding)
        # x_unfold: (B, C*kh*kw, L) where L = H_out * W_out

        # Reshape to (B, C, kh*kw, L)
        x_unfold = x_unfold.view(B, C, kh * kw, -1)

        # Compute probabilities proportional to activations (ReLU to ensure non-negative)
        x_relu = F.relu(x_unfold)
        probs = x_relu / (x_relu.sum(dim=2, keepdim=True) + 1e-8)

        # Sample indices from multinomial
        # For efficiency, sample one index per (B, C, L)
        sampled_idx = torch.multinomial(probs.view(-1, kh * kw), 1).view(B, C, -1)

        # Gather sampled values
        out = torch.gather(x_unfold, 2, sampled_idx.unsqueeze(2)).squeeze(2)

        # Reshape to (B, C, H_out, W_out)
        H_out = (H + 2 * self.padding - kh) // sh + 1
        W_out = (W + 2 * self.padding - kw) // sw + 1
        out = out.view(B, C, H_out, W_out)
        return out


def stochastic_pool_global(x, dim=(-2, -1)):
    """Global stochastic pooling over spatial dims (H, W) -> (B, C, 1, 1)."""
    if not x.requires_grad or not torch.is_grad_enabled():
        return x.mean(dim=dim, keepdim=True)  # fallback to avg pool

    B, C, H, W = x.shape
    x_flat = x.view(B, C, H * W)
    # Use softmax with temperature for more stable probabilities
    # Add small epsilon to avoid all-zero issues
    x_shifted = x_flat - x_flat.max(dim=2, keepdim=True).values
    probs = F.softmax(x_shifted / 0.1, dim=2)  # temperature=0.1 for sharper distribution
    # multinomial expects 2D input (N, K) or 1D (K,)
    # Reshape to (B*C, H*W) then sample
    probs_2d = probs.view(B * C, H * W)
    sampled_idx = torch.multinomial(probs_2d, 1)  # (B*C, 1)
    out = torch.gather(x_flat.view(B * C, H * W), 1, sampled_idx).view(B, C, 1, 1)
    return out


class ImprovedCBAM(nn.Module):
    """Improved CBAM (IAT block) with avg, max, and stochastic pooling.

    Channel attention: three global poolings -> MLP (reduction ratio r) -> sigmoid
    Spatial attention: three spatial poolings (per channel) -> concat -> 7x7 conv -> sigmoid
    """
    def __init__(self, channels, reduction_ratio=8):
        super().__init__()
        self.channels = channels
        self.reduction_ratio = reduction_ratio
        hidden = max(1, channels // reduction_ratio)

        # Channel attention MLP (shared across three pooling types)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

        # Spatial attention: 3 pooled maps (avg, max, stochastic) -> 7x7 conv
        self.spatial_conv = nn.Conv2d(3, 1, kernel_size=7, padding=3, bias=False)

        # Pooling modules
        self.avg_pool_global = nn.AdaptiveAvgPool2d(1)
        self.max_pool_global = nn.AdaptiveMaxPool2d(1)
        # Stochastic pooling uses custom function

        # For spatial pooling across channels, we use adaptive pooling
        # Note: we don't use avg_pool_spatial/max_pool_spatial as 7x7
        # because the paper says "across each channel" -> per channel pooling
        # but then concatenates them. We'll use per-channel spatial pooling.

    def forward(self, x):
        # x: (B, C, H, W)
        # --- Channel Attention ---
        # Three global pooling strategies
        f_avg = self.avg_pool_global(x)      # (B, C, 1, 1)
        f_max = self.max_pool_global(x)      # (B, C, 1, 1)
        f_sto = stochastic_pool_global(x)    # (B, C, 1, 1)

        # MLP on each
        ca_avg = self.mlp(f_avg)
        ca_max = self.mlp(f_max)
        ca_sto = self.mlp(f_sto)

        # Sum and sigmoid
        mc = torch.sigmoid(ca_avg + ca_max + ca_sto)  # (B, C, 1, 1)

        # Apply channel attention
        f_prime = x * mc

        # --- Spatial Attention ---
        # Pool across channels for each spatial location
        # Input: (B, C, H, W) -> pool over C -> (B, 1, H, W) each
        sa_avg = f_prime.mean(dim=1, keepdim=True)   # (B, 1, H, W)
        sa_max = f_prime.max(dim=1, keepdim=True)[0]  # (B, 1, H, W)
        # Stochastic pooling across channel dimension
        # For each spatial location (h,w), sample from C channels
        B, C, H, W = f_prime.shape
        # Reshape to (B, H*W, C) and apply stochastic pooling per spatial location
        f_prime_spatial = f_prime.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        # Apply softmax over channels for each spatial location
        x_shifted = f_prime_spatial - f_prime_spatial.max(dim=2, keepdim=True).values
        probs = F.softmax(x_shifted / 0.1, dim=2)  # (B, H*W, C)
        # Sample one channel per spatial location
        sampled_idx = torch.multinomial(probs.view(B * H * W, C), 1)  # (B*H*W, 1)
        # Gather sampled values
        sampled_vals = torch.gather(f_prime_spatial.view(B * H * W, C), 1, sampled_idx)
        sa_sto = sampled_vals.view(B, H, W, 1).permute(0, 3, 1, 2)  # (B, 1, H, W)

        # Concatenate three spatial attention maps
        sa_concat = torch.cat([sa_avg, sa_max, sa_sto], dim=1)  # (B, 3, H, W)

        # 7x7 conv + sigmoid
        ms = torch.sigmoid(self.spatial_conv(sa_concat))  # (B, 1, H, W)

        # Apply spatial attention
        f_double_prime = f_prime * ms

        return f_double_prime


class ResidualBlockTCN(nn.Module):
    """Residual block for TCN: two dilated causal conv layers + skip connection."""
    def __init__(self, channels, kernel_size, dilation, dropout=0.3):
        super().__init__()
        padding = (kernel_size - 1) * dilation  # causal padding
        self.conv1 = nn.Conv2d(channels, channels, (1, kernel_size),
                               padding=(0, padding), dilation=(1, dilation),
                               bias=False, groups=channels)  # depthwise
        self.bn1 = nn.BatchNorm2d(channels, momentum=0.01, eps=0.001)
        self.conv2 = nn.Conv2d(channels, channels, (1, kernel_size),
                               padding=(0, padding), dilation=(1, dilation),
                               bias=False, groups=channels)  # depthwise
        self.bn2 = nn.BatchNorm2d(channels, momentum=0.01, eps=0.001)
        self.dropout = nn.Dropout(dropout)
        self.elu = nn.ELU(inplace=True)

    def forward(self, x):
        # x: (B, C, 1, T) - treat as (B, C, H=1, W=T)
        residual = x
        out = self.conv1(x)
        # Remove future padding (causal)
        if out.size(-1) > x.size(-1):
            out = out[..., :x.size(-1)]
        out = self.bn1(out)
        out = self.elu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        if out.size(-1) > x.size(-1):
            out = out[..., :x.size(-1)]
        out = self.bn2(out)
        out = self.elu(out)
        out = self.dropout(out)

        return out + residual


class TCBlock(nn.Module):
    """Temporal Convolutional Block with 2 residual blocks, dilated convs.

    Paper: KT=4, L=2 residual blocks, 32 filters, dropout=0.3.
    Dilations: 1, 2 for first block; 4, 8 for second block (exponential).
    """
    def __init__(self, in_channels, out_channels=32, kernel_size=4,
                 n_residual_blocks=2, dropout=0.3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Project input to out_channels if needed
        self.project = None
        if in_channels != out_channels:
            self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)

        # Residual blocks with increasing dilation
        self.res_blocks = nn.ModuleList()
        for i in range(n_residual_blocks):
            for d in [1, 2]:  # two layers per block, dilations 1,2 then 4,8
                dilation = (2 ** i) * d
                self.res_blocks.append(
                    ResidualBlockTCN(out_channels, kernel_size, dilation, dropout)
                )

    def forward(self, x):
        # x: (B, C, 1, T)
        if self.project is not None:
            x = self.project(x)
        for block in self.res_blocks:
            x = block(x)
        return x


class CVBranch(nn.Module):
    """Single CV branch (CV1 or CV2) following paper's EEGNet-inspired design.

    Layers:
    1. Temporal conv: F filters, kernel (1, KC), padding='same'
    2. Depthwise conv: F*D filters, kernel (C, 1), groups=F
    3. BN + ELU + AvgPool(1, 8) + Dropout
    4. Temporal conv: F2 filters, kernel (1, 16), padding='same'
    5. BN + ELU + AvgPool(1, 8) + Dropout
    """
    def __init__(self, in_channels, n_times, F_temporal, KC, D, F_out,
                 pool_size=8, dropout=0.3):
        super().__init__()
        self.in_channels = in_channels
        self.n_times = n_times

        # Layer 1: Temporal convolution
        self.temporal1 = nn.Conv2d(1, F_temporal, (1, KC),
                                    padding='same', bias=False)
        self.bn1 = nn.BatchNorm2d(F_temporal, momentum=0.01, eps=0.001)

        # Layer 2: Depthwise spatial convolution
        self.depthwise = Conv2dWithConstraint(
            F_temporal, F_temporal * D, (in_channels, 1),
            groups=F_temporal, bias=False, padding='valid', max_norm=1.0)
        self.bn2 = nn.BatchNorm2d(F_temporal * D, momentum=0.01, eps=0.001)

        self.pool1 = nn.AvgPool2d((1, pool_size), stride=(1, pool_size))
        self.dropout1 = nn.Dropout(dropout)

        # Layer 3: Temporal convolution (replaces separable conv with regular 2D)
        self.temporal2 = nn.Conv2d(F_temporal * D, F_out, (1, 16),
                                    padding='same', bias=False)
        self.bn3 = nn.BatchNorm2d(F_out, momentum=0.01, eps=0.001)

        self.pool2 = nn.AvgPool2d((1, pool_size), stride=(1, pool_size))
        self.dropout2 = nn.Dropout(dropout)

        self.elu = nn.ELU(inplace=True)

    def forward(self, x):
        # x: (B, 1, C, T) - EEGNet format
        out = self.temporal1(x)
        out = self.bn1(out)

        out = self.depthwise(out)
        out = self.bn2(out)
        out = self.elu(out)
        out = self.pool1(out)
        out = self.dropout1(out)

        out = self.temporal2(out)
        out = self.bn3(out)
        out = self.elu(out)
        out = self.pool2(out)
        out = self.dropout2(out)

        return out  # (B, F_out, 1, T_reduced)


class CIACNet(nn.Module):
    """CIACNet: Composite Improved Attention Convolutional Network.

    Flow:
    Input -> CV1 -> IAT -> F_IAT
         -> CV2 -> F_CV2
         F_IAT -> TC -> F_TC
    Concat [F_IAT, F_TC, F_CV2] -> FC -> Softmax
    """
    def __init__(self, n_channels=3, n_times=256, n_classes=2,
                 # CV1 params
                 F1=16, KC1=32, D=2, F2=32,
                 # CV2 params
                 F3=32, KC3=64, F4=64,
                 # Common CV params
                 pool_size=8, dropout=0.3,
                 # IAT params
                 iat_reduction=8,
                 # TC params
                 tc_channels=32, tc_kernel=4, tc_blocks=2, tc_dropout=0.3):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes

        # CV1 branch
        self.cv1 = CVBranch(n_channels, n_times, F1, KC1, D, F2,
                            pool_size, dropout)

        # CV2 branch
        self.cv2 = CVBranch(n_channels, n_times, F3, KC3, D, F4,
                            pool_size, dropout)

        # IAT block (applied to CV1 output)
        self.iat = ImprovedCBAM(F2, reduction_ratio=iat_reduction)

        # TC block (applied to IAT output)
        self.tc = TCBlock(F2, tc_channels, tc_kernel, tc_blocks, tc_dropout)

        # Compute feature dimensions after each branch
        # For n_times=256, pool_size=8 x2: 256 -> 32 -> 4
        self._cv_out_times = ((n_times // pool_size) // pool_size)

        # CV1/IAT/TC output: (B, F2/tc_channels, 1, cv_out_times)
        # CV2 output: (B, F4, 1, cv_out_times)

        # Flattened feature sizes
        feat_iat = F2 * self._cv_out_times
        feat_tc = tc_channels * self._cv_out_times
        feat_cv2 = F4 * self._cv_out_times
        total_feat = feat_iat + feat_tc + feat_cv2

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(total_feat, n_classes),
        )

    def forward(self, x):
        # Accept (B, C, T) or (B, 1, C, T)
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)

        # CV1 branch
        f_cv1 = self.cv1(x)  # (B, F2, 1, T_out)

        # CV2 branch
        f_cv2 = self.cv2(x)  # (B, F4, 1, T_out)

        # IAT on CV1 output
        f_iat = self.iat(f_cv1)  # (B, F2, 1, T_out)

        # TC on IAT output
        f_tc = self.tc(f_iat)  # (B, tc_channels, 1, T_out)

        # Multi-level concatenation
        # Flatten spatial dims (1, T_out) into feature dim
        f_iat_flat = f_iat.flatten(1)  # (B, F2 * T_out)
        f_tc_flat = f_tc.flatten(1)    # (B, tc_channels * T_out)
        f_cv2_flat = f_cv2.flatten(1)  # (B, F4 * T_out)

        combined = torch.cat([f_iat_flat, f_tc_flat, f_cv2_flat], dim=1)

        return self.classifier(combined)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config: dict, n_channels=None, n_times=None, n_classes=None):
    """Build CIACNet from config dict."""
    m = config["model"]
    return CIACNet(
        n_channels=n_channels or m["n_channels"],
        n_times=n_times or m["n_times"],
        n_classes=n_classes or m["n_classes"],
        F1=m["F1"], KC1=m["KC1"], D=m["D"], F2=m["F2"],
        F3=m["F3"], KC3=m["KC3"], F4=m["F4"],
        pool_size=m["pool_size"], dropout=m["dropout"],
        iat_reduction=m["iat_reduction"],
        tc_channels=m["tc_channels"], tc_kernel=m["tc_kernel"],
        tc_blocks=m["tc_blocks"], tc_dropout=m["tc_dropout"],
    )


if __name__ == "__main__":
    # Quick sanity check
    model = CIACNet(n_channels=3, n_times=256, n_classes=2)
    x = torch.randn(2, 3, 256)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Parameters: {count_parameters(model):,}")