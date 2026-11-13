"""Small time-conditioned U-Net and cosine DDPM / deterministic DDIM equations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.mlp = nn.Sequential(nn.Linear(width, width*4), nn.SiLU(), nn.Linear(width*4, width*4))

    def forward(self, times):
        frequency = torch.exp(-math.log(10000) * torch.arange(self.width//2, device=times.device) / (self.width//2-1))
        phase = times.float()[:, None] * frequency[None]
        return self.mlp(torch.cat((phase.sin(), phase.cos()), dim=1))


class Residual(nn.Module):
    def __init__(self, source, target, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, source), nn.SiLU(), nn.Conv2d(source, target, 3, padding=1))
        self.time = nn.Linear(time_width, target)
        self.second = nn.Sequential(nn.GroupNorm(8, target), nn.SiLU(), nn.Conv2d(target, target, 3, padding=1))
        self.skip = nn.Conv2d(source, target, 1) if source != target else nn.Identity()

    def forward(self, image, time):
        hidden = self.first(image) + self.time(F.silu(time))[:, :, None, None]
        return self.skip(image) + self.second(hidden)


class DiffractionUNet(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError('channels must be a positive multiple of 8')
        self.time = TimeEmbedding(channels)
        self.input = nn.Conv2d(1, channels, 3, padding=1)
        self.down1 = Residual(channels, channels, channels*4)
        self.down2 = Residual(channels, channels*2, channels*4)
        self.down3 = Residual(channels*2, channels*4, channels*4)
        self.middle = Residual(channels*4, channels*4, channels*4)
        self.up2 = Residual(channels*6, channels*2, channels*4)
        self.up1 = Residual(channels*3, channels, channels*4)
        self.output = nn.Sequential(nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 1, 3, padding=1))

    def forward(self, image, times):
        time = self.time(times)
        first = self.down1(self.input(image), time)
        second = self.down2(F.avg_pool2d(first, 2), time)
        third = self.down3(F.avg_pool2d(second, 2), time)
        middle = self.middle(third, time)
        hidden = self.up2(torch.cat((F.interpolate(middle, size=second.shape[-2:], mode='nearest'), second), 1), time)
        hidden = self.up1(torch.cat((F.interpolate(hidden, size=first.shape[-2:], mode='nearest'), first), 1), time)
        return self.output(hidden)


class DiffusionSchedule:
    def __init__(self, timesteps=1000, device='cpu'):
        if timesteps < 2:
            raise ValueError('timesteps must be at least 2')
        values = torch.linspace(0, timesteps, timesteps+1, dtype=torch.float64, device=device)
        cumulative = torch.cos(((values / timesteps + 0.008) / 1.008) * math.pi/2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, 0.999)
        self.alpha_bar = torch.cumprod(1-betas, 0).float()
        self.timesteps = timesteps

    def add_noise(self, clean, times, noise):
        alpha = self.alpha_bar[times][:, None, None, None]
        return alpha.sqrt() * clean + (1-alpha).sqrt() * noise

    @torch.no_grad()
    def translate(self, model, clean, *, strength=0.25, steps=50, generator=None):
        if not 0 <= strength <= 1 or steps < 1:
            raise ValueError('strength must lie in [0, 1] and sampling steps must be positive')
        if strength == 0:
            return clean.clone()
        start = max(0, math.ceil(strength * self.timesteps)-1)
        sequence = torch.linspace(start, 0, min(steps, start+1), device=clean.device).long().unique_consecutive()
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        times = torch.full((len(clean),), start, device=clean.device, dtype=torch.long)
        image = self.add_noise(clean, times, noise)
        for index, time in enumerate(sequence):
            times.fill_(int(time))
            predicted_noise = model(image, times)
            alpha = self.alpha_bar[time]
            predicted_clean = ((image - (1-alpha).sqrt()*predicted_noise) / alpha.sqrt()).clamp(-1, 1)
            previous = self.alpha_bar[sequence[index+1]] if index+1 < len(sequence) else torch.ones_like(alpha)
            image = previous.sqrt()*predicted_clean + (1-previous).sqrt()*predicted_noise
        return image.clamp(-1, 1)


def model_config(settings):
    """Architecture metadata used by both training and checkpoint inference."""
    architecture = settings.get('architecture', 'small')
    result = {'architecture': architecture, 'channels': settings.get('channels', 32)}
    if architecture == 'attention_unet':
        for key, default in (('channel_multipliers', [1, 2, 3, 4]), ('res_blocks', 2),
                             ('attention_levels', [3]), ('attention_heads', 8), ('dropout', 0.1)):
            result[key] = settings.get(key, default)
    elif architecture != 'small':
        raise ValueError(f'Unknown diffusion architecture: {architecture}')
    return result


def build_model(settings, *, gradient_checkpointing=False):
    spec = model_config(settings)
    architecture = spec.pop('architecture')
    if architecture == 'small':
        return DiffractionUNet(**spec)
    from models.diffusion_large import AttentionDiffractionUNet
    return AttentionDiffractionUNet(**spec, gradient_checkpointing=gradient_checkpointing)
