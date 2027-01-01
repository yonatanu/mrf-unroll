"""Inference with the shared, step-conditioned U-Net."""

import torch

from .misc import channels_to_complex, complex_to_channels
from .tiling import tiled_apply
from .unet import UNet3D


class Denoiser(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = UNet3D(config["unet"])
        self.denoiser_bfloat16 = config.get("denoiser_bfloat16", False)
        self.tile_size = config.get("tile_size")
        self.overlap = config.get("tile_overlap", 0)

    @staticmethod
    def phasor(x):
        first = x[:, :1]
        return torch.where(first == 0, 1, first.conj() / first.abs().clamp_min(1e-30))

    def _forward_bfloat16(self, volume, step):
        # Match training's reduction order before rounding the U-Net input to bfloat16.
        phase = self.phasor(volume)
        channels = complex_to_channels(volume * phase, dim=1)
        mean = channels.mean(dim=(1, 2, 3, 4), keepdim=True)
        channels.sub_(mean)
        std = channels.std(dim=(1, 2, 3, 4), keepdim=True).clamp_min_(1e-10)
        channels.div_(std)

        def denoise(tile):
            return self.model(tile, step_idx=step)

        with torch.autocast(channels.device.type, dtype=torch.bfloat16):
            if self.tile_size:
                out = tiled_apply(denoise, channels, self.tile_size, self.overlap)
            else:
                out = denoise(channels)
        return (
            channels_to_complex(out.float().mul(std).add_(mean), dim=1) * phase.conj()
        )[0]

    def forward(self, image, step):
        volume = image.unsqueeze(0)
        if self.denoiser_bfloat16:
            return self._forward_bfloat16(volume, step)
        # Combine slab moments so global normalization requires only a slab of scratch.
        means, variances, counts = [], [], []
        for slab in volume.split(16, dim=2):
            rotated = torch.view_as_real(slab * self.phasor(slab))
            variance, mean = torch.var_mean(rotated, correction=0)
            n = rotated.numel()
            means.append(mean.double())
            variances.append(variance.double())
            counts.append(n)
        count = sum(counts)
        weights = volume.real.new_tensor(counts, dtype=torch.float64)
        means = torch.stack(means)
        mean = (weights * means).sum() / count
        variance = (
            weights * (torch.stack(variances) + (means - mean).square())
        ).sum() / (count - 1)
        std = variance.sqrt().float().clamp_min(1e-10)
        mean = mean.float()
        del rotated

        def denoise(tile):
            phase = self.phasor(tile)
            channels = complex_to_channels(tile * phase, dim=1)
            channels.sub_(mean).div_(std)
            out = self.model(channels, step_idx=step).float()
            return channels_to_complex(out.mul(std).add_(mean), dim=1) * phase.conj()

        if self.tile_size:
            return tiled_apply(denoise, volume, self.tile_size, self.overlap)[0]
        return denoise(volume)[0]


class UnrolledModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.denoiser = Denoiser(config)
        self.register_buffer("step_sizes", torch.empty(5))
        self.register_buffer("initial_step", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def forward(self, operator, adjoint, scale):
        steps = torch.arange(len(self.step_sizes) + 1, device=adjoint.device)
        image = self.denoiser(adjoint * scale, steps[:1])
        for step, size in enumerate(self.step_sizes.tolist(), start=1):
            gradient = operator.H(operator(image))
            gradient.sub_(adjoint)
            image.add_(gradient, alpha=-size)
            del gradient
            image = self.denoiser(image, steps[step : step + 1])
        return image
