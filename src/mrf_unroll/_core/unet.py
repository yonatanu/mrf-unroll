"""Step-conditioned 3D U-Net shared by the released checkpoints."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StepEmbedding(nn.Module):
    def __init__(self, steps, channels):
        super().__init__()
        embedding = torch.empty(steps, channels)
        nn.init.orthogonal_(embedding)
        self.pe = nn.Parameter(embedding.mul_(math.sqrt(channels)))

    def forward(self, step):
        return self.pe[step]


class AdaGroupNorm3D(nn.Module):
    def __init__(self, channels, groups, embedding_dim):
        super().__init__()
        self.groups = groups
        self.linear = nn.Linear(embedding_dim, 2 * channels)

    def forward(self, x, embedding):
        normalized = F.group_norm(x, self.groups)
        scale, shift = self.linear(embedding)[:, :, None, None, None].chunk(2, dim=1)
        return normalized * (1 + scale) + shift


class ResBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels, groups, embedding_dim):
        super().__init__()
        self.in_norm = AdaGroupNorm3D(in_channels, groups, embedding_dim)
        self.out_norm = AdaGroupNorm3D(out_channels, groups, embedding_dim)
        self.in_conv = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.out_conv = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.skip_conv = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1)
        )

    def forward(self, x, embedding):
        h = self.in_conv(F.silu(self.in_norm(x, embedding)))
        h = self.out_conv(F.silu(self.out_norm(h, embedding)))
        return self.skip_conv(x) + h


class SelfAttention3D(nn.Module):
    def __init__(self, channels, heads, groups, embedding_dim):
        super().__init__()
        self.norm = AdaGroupNorm3D(channels, groups, embedding_dim)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.out_proj = nn.Conv3d(channels, channels, 1)

    def forward(self, x, embedding):
        tokens = self.norm(x, embedding).flatten(2).transpose(1, 2)
        attended, _ = self.attn(tokens, tokens, tokens)
        return x + self.out_proj(attended.transpose(1, 2).reshape_as(x))


class UNet3D(nn.Module):
    """Denoise the real and imaginary channels of five complex coefficients."""

    def __init__(self, config):
        super().__init__()
        channels = config["base_channels"]
        groups = config["groups"]
        embedding_dim = 4 * channels

        def grouped_width(width):
            return groups * max(1, round(width / groups))

        widths = [
            grouped_width(channels * config["feature_multiplier"] ** level)
            for level in range(config["num_layers"])
        ]
        center = grouped_width(widths[-1] * config["bottleneck_factor"])

        self.input_conv = nn.Conv3d(10, channels, 3, padding=1)
        self.pos_enc = StepEmbedding(7, channels)
        self.step_mlp = nn.Sequential(
            nn.Linear(channels, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
        )

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        previous = channels
        for width in widths:
            self.encoders.append(ResBlock3d(previous, width, groups, embedding_dim))
            self.pools.append(nn.Conv3d(width, width, 3, stride=2, padding=1))
            previous = width

        self.bottleneck = ResBlock3d(previous, center, groups, embedding_dim)
        self.bottleneck_attns = nn.ModuleList()
        self.bottleneck_resblocks = nn.ModuleList()
        for _ in range(config["attn_num_blocks"]):
            self.bottleneck_attns.append(
                SelfAttention3D(center, config["attn_num_heads"], groups, embedding_dim)
            )
            self.bottleneck_resblocks.append(
                ResBlock3d(center, center, groups, embedding_dim)
            )

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        previous = center
        for width in reversed(widths):
            self.ups.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                    nn.Conv3d(previous, width, 3, padding=1),
                )
            )
            self.decoders.append(ResBlock3d(2 * width, width, groups, embedding_dim))
            previous = width
        self.final_conv = nn.Conv3d(channels, 10, 1)

    def forward(self, x, step_idx):
        embedding = self.step_mlp(self.pos_enc(step_idx))
        h = self.input_conv(x)
        skips = []
        for encoder, downsample in zip(self.encoders, self.pools):
            h = encoder(h, embedding)
            skips.append(h)
            h = downsample(h)

        h = self.bottleneck(h, embedding)
        for attention, block in zip(self.bottleneck_attns, self.bottleneck_resblocks):
            h = block(attention(h, embedding), embedding)

        for upsample, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            h = upsample(h)
            if h.shape[-3:] != skip.shape[-3:]:
                h = F.interpolate(
                    h, size=skip.shape[-3:], mode="trilinear", align_corners=False
                )
            h = decoder(torch.cat([h, skip], dim=1), embedding)
        return self.final_conv(h) + x
