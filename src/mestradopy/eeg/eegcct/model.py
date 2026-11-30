#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EEGCCT model implementation.

Based on the original implementation from:
https://github.com/aikesha/EEGCCT/blob/main/model/cct.py

Paper: "Compact Convolutional Transformer for Subject-Independent Motor Imagery
EEG-based BCIs" - Scientific Reports 14, 25775 (2024)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Multi-head attention module."""

    def __init__(self, dim: int, num_heads: int, attn_dropout: float = 0.0):
        super().__init__()

        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(attn_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    """MLP block with LayerNorm and GELU activation."""

    def __init__(self, dim: int, mlp_size: int, mlp_dropout: float = 0.1):
        super().__init__()

        self.layer_norm = nn.LayerNorm(normalized_shape=dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_size),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_size, dim),
            nn.Dropout(mlp_dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.mlp(x)
        return x


class EncoderLayer(nn.Module):
    """Transformer encoder layer with attention and MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_size: int,
                 attn_dropout: float, mlp_dropout: float):
        super().__init__()

        self.msa = Attention(dim=dim, num_heads=num_heads,
                             attn_dropout=attn_dropout)

        self.mlp = MLP(dim=dim, mlp_size=mlp_size,
                       mlp_dropout=mlp_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.msa(x) + x
        x = self.mlp(x) + x
        return x


class Tokenizer(nn.Module):
    """Convolutional tokenizer to extract tokens from EEG data.

    Adapted from CCT: https://github.com/SHI-Labs/Compact-Transformers
    """

    def __init__(self,
                 kernel_sizes: list,
                 stride: tuple,
                 padding: tuple,
                 pooling_kernel_size: tuple,
                 pooling_stride: tuple,
                 pooling_padding: tuple,
                 n_conv_layers: int,
                 n_input_channels: int,
                 n_output_channels: int,
                 in_planes: int,
                 activation: Optional[nn.Module],
                 max_pool: bool,
                 conv_bias: bool):
        super().__init__()

        n_filter_list = [n_input_channels] + \
                        [in_planes for _ in range(n_conv_layers - 1)] + \
                        [n_output_channels]

        self.conv_layers = nn.Sequential(
            *[nn.Sequential(
                nn.Conv2d(n_filter_list[i], n_filter_list[i + 1],
                          kernel_size=kernel_sizes[i],
                          stride=stride,
                          padding=padding, bias=conv_bias),
                nn.Identity() if activation is None else activation(),
                nn.AvgPool2d(kernel_size=pooling_kernel_size,
                             stride=pooling_stride,
                             padding=pooling_padding) if max_pool else nn.Identity()
            )
                for i in range(n_conv_layers)
            ])

        self.flattener = nn.Flatten(2, 3)

    def sequence_length(self, n_channels: int = 1, height: int = 3, width: int = 256) -> int:
        """Compute sequence length for given input dimensions."""
        return self.forward(torch.zeros((1, n_channels, height, width))).shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, N, D)
        return self.flattener(self.conv_layers(x)).transpose(-2, -1)


class Transformer(nn.Module):
    """Transformer encoder with positional embeddings and attention pooling."""

    def __init__(self, dim: int, num_layers: int,
                 num_heads: int, num_classes: int,
                 attn_dropout: float, dropout: float,
                 mlp_size: int, positional_embedding: str,
                 sequence_length: Optional[int] = None):
        super().__init__()

        positional_embedding = positional_embedding if \
            positional_embedding in ['sine', 'learnable', 'none'] else 'sine'
        self.dim = dim
        self.sequence_length = sequence_length

        assert sequence_length is not None or positional_embedding == 'none', \
            f"Positional embedding is set to {positional_embedding} and" \
            f" the sequence length was not specified."

        self.attention_pool = nn.Linear(self.dim, 1)

        if positional_embedding != 'none':
            if positional_embedding == 'learnable':
                self.positional_emb = nn.Parameter(torch.zeros(1, sequence_length, dim),
                                                   requires_grad=True)
            else:
                self.positional_emb = nn.Parameter(self.sinusoidal_embedding(sequence_length, dim),
                                                   requires_grad=False)
        else:
            self.positional_emb = None

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            EncoderLayer(dim=dim, num_heads=num_heads, mlp_size=mlp_size,
                         attn_dropout=attn_dropout, mlp_dropout=dropout)
            for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)

        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.positional_emb is not None:
            x = x + self.positional_emb

        x = self.dropout(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        # Attention pooling
        attn_weights = F.softmax(self.attention_pool(x), dim=1)  # (B, N, 1)
        x = torch.matmul(attn_weights.transpose(-1, -2), x).squeeze(-2)  # (B, D)
        x = self.fc(x)
        return x

    @staticmethod
    def sinusoidal_embedding(n_channels: int, dim: int) -> torch.Tensor:
        pe = torch.FloatTensor([[p / (10000 ** (2 * (i // 2) / dim)) for i in range(dim)]
                                for p in range(n_channels)])
        pe[:, 0::2] = torch.sin(pe[:, 0::2])
        pe[:, 1::2] = torch.cos(pe[:, 1::2])
        return pe.unsqueeze(0)


class CCT(nn.Module):
    """Compact Convolutional Transformer (CCT) for EEG classification.

    This is the base CCT architecture adapted for EEG data.
    """

    def __init__(self,
                 kernel_sizes: list,
                 stride: tuple,
                 padding: tuple,
                 pooling_kernel_size: tuple,
                 pooling_stride: tuple,
                 pooling_padding: tuple,
                 n_conv_layers: int,
                 n_input_channels: int,
                 in_planes: int,
                 activation: Optional[nn.Module],
                 max_pool: bool,
                 conv_bias: bool,
                 dim: int,
                 num_layers: int,
                 num_heads: int,
                 num_classes: int,
                 attn_dropout: float,
                 dropout: float,
                 mlp_size: int,
                 positional_emb: str):
        super().__init__()

        self.tokenizer = Tokenizer(
            kernel_sizes=kernel_sizes, stride=stride, padding=padding,
            pooling_kernel_size=pooling_kernel_size,
            pooling_stride=pooling_stride,
            pooling_padding=pooling_padding,
            n_conv_layers=n_conv_layers,
            n_input_channels=n_input_channels,
            n_output_channels=dim,
            in_planes=in_planes,
            activation=activation,
            max_pool=max_pool,
            conv_bias=conv_bias)

        self.transformer = Transformer(
            dim=dim, num_layers=num_layers,
            num_heads=num_heads, num_classes=num_classes,
            attn_dropout=attn_dropout, dropout=dropout,
            mlp_size=mlp_size, positional_embedding=positional_emb,
            sequence_length=self.tokenizer.sequence_length(
                n_channels=n_input_channels, height=3, width=256))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> add channel dim -> (B, 1, C, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.tokenizer(x)
        x = self.transformer(x)
        return x


@dataclass
class EEGCCTConfig:
    """Configuration for EEGCCT model adapted for BCIC IV 2b (3 channels, 256 samples @ 128Hz)."""

    # Tokenizer (convolutional front-end)
    kernel_sizes: list = None
    stride: tuple = (1, 1)
    padding: tuple = (0, 0)
    pooling_kernel_size: tuple = (3, 3)
    pooling_stride: tuple = (1, 1)
    pooling_padding: tuple = (0, 0)
    n_conv_layers: int = 2
    n_input_channels: int = 1
    in_planes: int = 64
    activation: Optional[type] = None  # None = no activation (as in original)
    max_pool: bool = False
    conv_bias: bool = False

    # Transformer
    dim: int = 64
    num_layers: int = 3
    num_heads: int = 4
    num_classes: int = 2
    attn_dropout: float = 0.1
    dropout: float = 0.1
    mlp_size: int = 64
    positional_emb: str = "learnable"  # "sine", "learnable", or "none"

    def __post_init__(self):
        if self.kernel_sizes is None:
            # For 3 channels x 256 time points:
            # First conv: temporal kernel (3, 1) to capture cross-channel spatial info
            # Second conv: temporal kernel (1, 24) to capture temporal features
            self.kernel_sizes = [(3, 1), (1, 24)]

    def create_model(self) -> CCT:
        """Create CCT model from config."""
        act = None if self.activation is None else self.activation()
        return CCT(
            kernel_sizes=self.kernel_sizes,
            stride=self.stride,
            padding=self.padding,
            pooling_kernel_size=self.pooling_kernel_size,
            pooling_stride=self.pooling_stride,
            pooling_padding=self.pooling_padding,
            n_conv_layers=self.n_conv_layers,
            n_input_channels=self.n_input_channels,
            in_planes=self.in_planes,
            activation=act,
            max_pool=self.max_pool,
            conv_bias=self.conv_bias,
            dim=self.dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            num_classes=self.num_classes,
            attn_dropout=self.attn_dropout,
            dropout=self.dropout,
            mlp_size=self.mlp_size,
            positional_emb=self.positional_emb
        )


def count_parameters(model: nn.Module) -> dict:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def freeze_encoder(model: CCT, freeze_tokenizer: bool = True, freeze_transformer: bool = True):
    """Freeze encoder parts for fine-tuning."""
    if freeze_tokenizer:
        for p in model.tokenizer.parameters():
            p.requires_grad = False
    if freeze_transformer:
        for p in model.transformer.parameters():
            # Keep the final classifier trainable
            if p is not model.transformer.fc.weight and p is not model.transformer.fc.bias:
                p.requires_grad = False


def unfreeze_classifier(model: CCT):
    """Ensure classifier is trainable."""
    for p in model.transformer.fc.parameters():
        p.requires_grad = True


def get_trainable_params(model: nn.Module) -> list:
    """Get list of trainable parameter names."""
    return [name for name, p in model.named_parameters() if p.requires_grad]