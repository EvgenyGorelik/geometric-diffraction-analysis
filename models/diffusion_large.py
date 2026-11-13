"""Multiscale diffusion U-Net with FiLM residual blocks and spatial attention."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.diffusion import TimeEmbedding


class ConditionedResidual(nn.Module):
    def __init__(self, source, target, time_width, dropout):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, source), nn.SiLU(), nn.Conv2d(source, target, 3, padding=1))
        self.affine = nn.Sequential(nn.SiLU(), nn.Linear(time_width, 2*target))
        self.norm = nn.GroupNorm(8, target)
        self.second = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Conv2d(target, target, 3, padding=1))
        self.skip = nn.Conv2d(source, target, 1) if source != target else nn.Identity()
        nn.init.zeros_(self.second[-1].weight)
        nn.init.zeros_(self.second[-1].bias)

    def forward(self, image, time):
        hidden = self.first(image)
        scale, shift = self.affine(time)[:, :, None, None].chunk(2, dim=1)
        return self.skip(image) + self.second(self.norm(hidden)*(1+scale)+shift)


class SpatialAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        if channels % heads:
            raise ValueError('Attention channels must be divisible by attention_heads')
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, 3*channels, 1)
        self.output = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image):
        batch, channels, height, width = image.shape
        tokens = self.norm(image).flatten(2)
        q, k, v = self.qkv(tokens).reshape(batch, 3, self.heads, channels//self.heads, height*width).unbind(1)
        attended = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        attended = attended.transpose(-1, -2).reshape(batch, channels, height*width)
        return image + self.output(attended).reshape_as(image)


class Stage(nn.Module):
    def __init__(self, source, target, time_width, dropout, attention, heads):
        super().__init__()
        self.residual = ConditionedResidual(source, target, time_width, dropout)
        self.attention = SpatialAttention(target, heads) if attention else nn.Identity()

    def forward(self, image, time):
        return self.attention(self.residual(image, time))


class AttentionDiffractionUNet(nn.Module):
    def __init__(self, channels=128, channel_multipliers=(1, 2, 3, 4), res_blocks=2,
                 attention_levels=(3,), attention_heads=8, dropout=0.1, gradient_checkpointing=False):
        super().__init__()
        for key, value in (('channels', channels), ('res_blocks', res_blocks), ('attention_heads', attention_heads)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if channels < 8 or channels % 8 or not channel_multipliers:
            raise ValueError('Use channels divisible by 8, positive res_blocks and nonempty channel_multipliers')
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in channel_multipliers):
            raise ValueError('channel_multipliers must contain positive integers')
        if not 0 <= dropout < 1 or attention_heads < 1:
            raise ValueError('dropout must lie in [0,1); attention_heads must be positive')
        if any(level < 0 or level >= len(channel_multipliers) for level in attention_levels):
            raise ValueError('attention_levels must reference an existing resolution level')
        self.gradient_checkpointing = gradient_checkpointing
        self.time = TimeEmbedding(channels)
        self.input = nn.Conv2d(1, channels, 3, padding=1)
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skip_channels = [channels]
        current = channels
        for level, multiplier in enumerate(channel_multipliers):
            blocks = nn.ModuleList()
            for _ in range(res_blocks):
                blocks.append(Stage(current, channels*multiplier, channels*4, dropout,
                                    level in attention_levels, attention_heads))
                current = channels*multiplier
                skip_channels.append(current)
            self.down.append(blocks)
            if level < len(channel_multipliers)-1:
                self.downsample.append(nn.Conv2d(current, current, 3, stride=2, padding=1))
                skip_channels.append(current)
        self.middle1 = Stage(current, current, channels*4, dropout, True, attention_heads)
        self.middle2 = Stage(current, current, channels*4, dropout, False, attention_heads)
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level in reversed(range(len(channel_multipliers))):
            blocks = nn.ModuleList()
            for _ in range(res_blocks+1):
                blocks.append(Stage(current+skip_channels.pop(), channels*channel_multipliers[level],
                                    channels*4, dropout, level in attention_levels, attention_heads))
                current = channels*channel_multipliers[level]
            self.up.append(blocks)
            if level:
                self.upsample.append(nn.Conv2d(current, current, 3, padding=1))
        self.output = nn.Sequential(nn.GroupNorm(8, current), nn.SiLU(), nn.Conv2d(current, 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def block(self, module, image, time):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, image, time, use_reentrant=False)
        return module(image, time)

    def forward(self, image, times):
        time = self.time(times)
        hidden = self.input(image)
        skips = [hidden]
        for level, blocks in enumerate(self.down):
            for block in blocks:
                hidden = self.block(block, hidden, time)
                skips.append(hidden)
            if level < len(self.downsample):
                hidden = self.downsample[level](hidden)
                skips.append(hidden)
        hidden = self.block(self.middle2, self.block(self.middle1, hidden, time), time)
        for level, blocks in enumerate(self.up):
            for block in blocks:
                skip = skips.pop()
                if hidden.shape[-2:] != skip.shape[-2:]:
                    hidden = F.interpolate(hidden, size=skip.shape[-2:], mode='nearest')
                hidden = self.block(block, torch.cat((hidden, skip), 1), time)
            if level < len(self.upsample):
                hidden = self.upsample[level](F.interpolate(hidden, size=skips[-1].shape[-2:], mode='nearest'))
        return self.output(hidden)
