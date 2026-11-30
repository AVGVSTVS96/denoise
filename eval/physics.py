"""Noise metadata from flat RGGB blocks and seven inference-time conditioning planes."""

import torch
import torch.nn.functional as F


def estimate(packed):
    """Per-plane shot slope and read variance plus chroma/green correlations, N x 10."""
    n, _, h, w = packed.shape
    side = min(8, h, w)
    blocks = packed.unfold(2, side, side).unfold(3, side, side)
    blocks = blocks[:, :, :: max(1, h // 256), :: max(1, w // 256)].flatten(2, 3)
    light = blocks.mean((-1, -2))
    residual = (blocks[..., 1:, 1:] - blocks[..., :-1, 1:] - blocks[..., 1:, :-1] + blocks[..., :-1, :-1]) / 2
    haar = residual.flatten(-2)
    centered_haar = haar - haar.median(-1, keepdim=True).values
    var = (centered_haar.abs().median(-1).values / 0.67449).square()
    rough = ((blocks.std((-1, -2), unbiased=False).square() - var).clamp_min(0) / (light.abs() + 0.01)).mean(1)
    idx = rough.topk(max(1, round(0.15 * rough.size(1))), largest=False).indices
    select = idx[:, None].expand(n, 4, -1)
    light, var = light.gather(2, select), var.gather(2, select)
    centered = light - light.mean(2, keepdim=True)
    shot = ((centered * var).mean(2) / centered.square().mean(2).clamp_min(1e-8)).clamp_min(0)
    read = (var - shot[:, :, None] * light).median(2).values.clamp_min(1e-10)
    res = residual.gather(2, select[..., None, None].expand(-1, -1, -1, *residual.shape[-2:])).flatten(2)
    unit = F.normalize(res - res.mean(2, keepdim=True), dim=2)
    corr = lambda i, j: (unit[:, i] * unit[:, j]).sum(1)
    return torch.cat([shot, read, torch.stack([(corr(0, 1) + corr(3, 2)) / 2, corr(1, 2)], 1)], 1)


def settled(packed, metadata=None, training=False):
    """The ten numbers the maps are made from, metadata where it is valid and estimated elsewhere, and
    whether all ten were known. The estimate's medians and shape-bound sampling are not ONNX ops, so
    an exported network takes these two as inputs."""
    estimated = estimate(packed.float())
    known = torch.zeros_like(estimated[:, :1], dtype=torch.bool)
    if metadata is not None:
        metadata = torch.as_tensor(metadata, device=packed.device, dtype=torch.float32).reshape(-1, 10)
        valid = metadata.isfinite().expand_as(estimated).clone()
        valid[:, :8] &= metadata[:, :8] >= 0
        if training:
            valid &= torch.rand_like(estimated[:, :1]) >= 0.25
        known = valid.all(1, keepdim=True)
        estimated = torch.where(valid, metadata, estimated)
    return estimated, known


def mapped(packed, numbers, known, training=False):
    shot, read, cooking = numbers.split((4, 4, 2), 1)
    mean = F.avg_pool2d(packed.float(), 5, 1, 2, count_include_pad=False).clamp_min(0)
    sigma = (shot[..., None, None] * mean + read[..., None, None] + 1e-8).sqrt()
    stops = (sigma / 0.01).log2()
    if training:
        stops = stops + torch.empty_like(stops[:, :, :1, :1]).uniform_(-0.25, 0.25)
    extra = torch.cat([cooking, known.float()], 1)[..., None, None].expand(-1, -1, *mean.shape[-2:])
    return torch.cat([stops.clamp(-4, 4) / 4, extra], 1)


def maps(packed, metadata=None, training=False):
    return mapped(packed, *settled(packed, metadata, training), training)


def from_profile(profile, gain, device):
    """One cameras.json row, read noise stored as a standard deviation."""
    shot = torch.as_tensor(profile["shot"], device=device).expand(4) * gain
    read = (torch.as_tensor(profile["read"], device=device).expand(4) * gain).square()
    cooking = shot.new_tensor([sum(profile.get("beside", [float("nan")] * 2)) / 2, profile.get("g1g2", float("nan"))])
    return torch.cat([shot, read, cooking])[None]
