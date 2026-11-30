"""Frozen-base texture synthesis. Only pooled residual statistics reach the learned body."""

import math

import torch
import torch.nn.functional as F
from torch import nn

import train_raw
import verify_raw as vr

# isort: split
# train_raw imports evaluate, which adds the checkpoint-compatible NAFNet source to sys.path.
from nafnet import NAFNet, NAFNetConfig

LAGS = (
    (0, 0),
    *((0, dx) for dx in range(1, 6)),
    *((dy, dx) for dy in range(1, 6) for dx in range(-5, 6) if dy * dy + dx * dx <= 25),
)
BELLS = (8, 20)


STEP, NEAR, FRAME, EVIDENCE = 0.18, 9, 5, 7.0


def framed(mask):
    return F.pad(mask[..., FRAME:-FRAME, FRAME:-FRAME], (FRAME,) * 4)


def calm(x0, gain):
    soft = vr.blur(train_raw.tone(x0 * gain).mean(1), 1.4)[:, None]
    edge = (F.max_pool2d(soft, 5, 1, 2) + F.max_pool2d(-soft, 5, 1, 2) > STEP).float()
    return framed(1 - F.max_pool2d(edge, NEAR, 1, NEAR // 2)[:, 0])


def pooled_acf(u, still):
    """Sensor-pixel lags and Gaussian sigmas, sampled at packed cell centres."""
    # Separable strided filters avoid materializing 82 full-resolution blurred maps.
    u = u * still
    products = torch.stack([still, *(u * torch.roll(u, lag, (-2, -1)) for lag in LAGS)], 1)
    b, c, h, w = products.shape
    src = products.reshape(b * c, 1, h, w)
    maps = []
    for sigma in BELLS:
        reach = 3 * sigma
        ticks = torch.arange(-reach, reach + 2, device=u.device, dtype=u.dtype) - 0.5
        taps = torch.softmax(-ticks.square() / (2 * sigma**2), 0)
        across = F.conv2d(src, taps.view(1, 1, 1, -1), stride=(1, 2), padding=(0, reach))
        down = F.conv2d(across, taps.view(1, 1, -1, 1), stride=(2, 1), padding=(reach, 0))
        m, c0, lagged = down.reshape(b, c, h // 2, w // 2).split((1, 1, 40), 1)
        maps.append((lagged / c0.clamp_min(0.25 * m + 1e-3), c0 / m.clamp_min(1e-3), m))
    return maps


def white_null(like):
    spread = like.new_tensor([1 / (math.sqrt(4 * math.pi) * s) for s in BELLS])
    return like.new_zeros(80), spread.repeat_interleave(40)


def fit_null(unit):
    bells = pooled_acf(unit, framed(torch.ones_like(unit)))
    interior = torch.cat([rho[..., 33:-33, 33:-33] for rho, _, _ in bells], 1)
    if min(interior.shape[-2:]) < 16:
        raise ValueError("calibration field must be at least 164 sensor pixels across")
    return interior.mean((0, 2, 3)), interior.std((0, 2, 3)).clamp_min(1e-6)


@torch.no_grad()
def features(x0, raw, cameras, nulls, z, gains, jitter=False):
    if len(nulls) != len(x0):
        raise ValueError("each image needs its camera noise ACF and null spread")
    signal = vr.pack(vr.mosaic(x0))
    if z.shape != signal.shape:
        raise ValueError("z must supply four independent packed noise planes per image")
    residual = vr.pack(raw) - signal
    units, snrs = [], []
    for x, r, camera in zip(signal, residual, cameras, strict=True):
        level = x.new_empty(()).uniform_(0.9, 1.1) if jitter else 1
        units.append(vr.unpack(camera.whitener(x)(r) / level))
        snrs.append(torch.log((x.clamp_min(1e-8) / (camera.sigma(x) * level)).clamp_min(1e-8)))
    mean, std = (torch.stack(v).to(x0) for v in zip(*nulls, strict=True))
    return described(x0, torch.stack(units), torch.stack(snrs), mean, std, z, gains)


def conditioning(x0, raw, shot, read, root, mean, std, z, gains):
    """features() from tensors alone, so one ONNX graph holds it: packed raw planes (N, 4, H/2, W/2), each
    image's shot and read (N, 4), whitening root (N, 4, 4, Noise.root()), null mean and spread (N, 80)."""
    signal = torch.stack([x0[:, 0, 0::2, 0::2], x0[:, 1, 0::2, 1::2], x0[:, 1, 1::2, 0::2], x0[:, 2, 1::2, 1::2]], 1)
    sigma = (shot[..., None, None] * signal.clamp_min(0) + read[..., None, None]).clamp_min(1e-12).sqrt()
    white = (root[..., None, None] * ((raw - signal) / sigma)[:, None]).sum(2)
    snrs = torch.log((signal.clamp_min(1e-8) / sigma).clamp_min(1e-8))
    return described(x0, F.pixel_shuffle(white, 2)[:, 0], snrs, mean, std, z, gains)


def described(x0, units, snrs, mean, std, z, gains):
    stats = []
    for i, (rho, var, m) in enumerate(pooled_acf(units, calm(x0, gains))):
        slots = slice(40 * i, 40 * (i + 1))
        s = ((rho - mean[:, slots, None, None]) / std[:, slots, None, None] * m.sqrt()).clamp(-30, 30)
        stats.extend(((var.clamp_min(1e-3).log() / 0.25).clamp(-4, 4), s))
    return torch.cat([F.pixel_unshuffle(train_raw.tone(x0 * gains), 2), snrs, *stats, z], 1)


def evidence_gate(planes, evidence=EVIDENCE):
    planes = planes.detach()
    z = (planes[:, 58:98].square().mean(1, keepdim=True) - 1) * math.sqrt(20)
    return z, torch.sigmoid(z - evidence) * (planes[:, 57:58] + 2.5).clamp(0, 1)


class TexDetailerV2(NAFNet):
    """Inputs: packed features, linear RGB base, scalar dial. Sensor size divisible by eight."""

    def __init__(self, evidence=EVIDENCE):
        super().__init__(NAFNetConfig(48, (2, 2), 4, (2, 2)), img_channel=102)
        del self.ending
        train_raw.localised(self, 33)
        self.fine_head = nn.Sequential(
            nn.Conv2d(49, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1, bias=False)
        )
        nn.init.zeros_(self.fine_head[-1].weight)
        self.evidence = evidence
        self.scales = nn.ParameterList([nn.Parameter(torch.zeros(1, c, 1, 1)) for c in (96, 96, 48, 48)])

    def forward(self, planes, x0, alpha):
        return self.forward_with_gate(planes, x0, alpha)[0]

    def forward_with_gate(self, planes, x0, alpha):
        _, packed = evidence_gate(planes, self.evidence)
        gate = F.interpolate(packed, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.intro(planes)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for level, (decoder, up, skip) in enumerate(zip(self.decoders, self.ups, reversed(skips))):
            x = up(x) + skip
            for index, block in enumerate(decoder):
                slot = 2 * level + index
                z = planes[:, 98 + slot : 99 + slot]
                if level == 0:
                    z = z[..., ::2, ::2]
                x = block(x) + self.scales[slot] * z
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        z_full = F.pixel_shuffle(planes[:, 98:102], 2)
        raw_detail = self.fine_head(torch.cat((up, z_full), 1))
        if raw_detail.dtype != x0.dtype:
            raw_detail = raw_detail.to(x0.dtype)
        # Removing a constant leaves the high-pass unchanged and makes constant fields exactly zero
        # even when the normalized Gaussian taps sum to slightly more than one in floating point.
        centered = raw_detail - raw_detail[..., :1, :1]
        detail = centered - vr.blur(centered[:, 0], 2.0)[:, None]
        ratio = 0.35 * detail.tanh()
        return x0 * (1 + alpha * gate * ratio), packed
