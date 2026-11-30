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


def pooled_acf(u):
    """Sensor-pixel lags and Gaussian sigmas, sampled at packed cell centres."""
    # Separable strided filters avoid materializing 82 full-resolution blurred maps.
    products = torch.stack([u * torch.roll(u, lag, (-2, -1)) for lag in LAGS], 1)
    b, c, h, w = products.shape
    src = products.reshape(b * c, 1, h, w)
    maps = []
    for sigma in BELLS:
        reach = 3 * sigma
        ticks = torch.arange(-reach, reach + 2, device=u.device, dtype=u.dtype) - 0.5
        taps = torch.softmax(-ticks.square() / (2 * sigma**2), 0)
        across = F.conv2d(F.pad(src, (reach, reach, 0, 0), mode="replicate"), taps.view(1, 1, 1, -1), stride=(1, 2))
        down = F.conv2d(F.pad(across, (0, 0, reach, reach), mode="replicate"), taps.view(1, 1, -1, 1), stride=(2, 1))
        maps.append(down.reshape(b, c, h // 2, w // 2))
    return torch.cat(maps, 1)


def white_null(like):
    """Independent Gaussian camera after whitening (Isserlis variance for lag zero)."""
    mean = like.new_zeros(2, len(LAGS))
    mean[:, 0] = 1
    spread = like.new_tensor([1 / (math.sqrt(4 * math.pi) * s) for s in BELLS])[:, None]
    return mean.flatten(), (spread * (1 + mean).sqrt()).flatten()


def fit_null(unit):
    """Calibrate with separate whitened pure-noise fields, excluding filter boundaries."""
    interior = pooled_acf(unit)[..., 33:-33, 33:-33]
    if min(interior.shape[-2:]) < 16:
        raise ValueError("calibration field must be at least 164 sensor pixels across")
    return interior.mean((0, 2, 3)), interior.std((0, 2, 3)).clamp_min(1e-6)


@torch.no_grad()
def features(x0, raw, cameras, nulls, z, jitter=False):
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
    mean, std = (torch.stack(v).to(x0)[:, :, None, None] for v in zip(*nulls, strict=True))
    stats = (pooled_acf(torch.stack(units)) - mean) / std
    return torch.cat([F.pixel_unshuffle(train_raw.tone(x0), 2), torch.stack(snrs), stats, z], 1)


def haar(ll, detail):
    h, v, d = detail.split(1, 1)
    return F.pixel_shuffle(torch.cat((ll + h + v + d, ll - h + v - d, ll + h - v - d, ll - h - v + d), 1) * 0.5, 2)


def haar_idwt_ll0(fine, coarse):
    return haar(haar(torch.zeros_like(coarse[:, :1]), coarse), fine)


class TexDetailerV2(NAFNet):
    """Inputs: packed features, linear RGB base, scalar dial. Sensor size divisible by eight."""

    def __init__(self):
        super().__init__(NAFNetConfig(48, (2, 2), 4, (2, 2)), img_channel=102)
        del self.ending
        train_raw.localised(self, 33)
        self.heads = nn.ModuleList([nn.Conv2d(c, 3, 1) for c in (96, 48)])
        self.gate_features = nn.Sequential(
            nn.Conv2d(98, 32, 1), nn.AvgPool2d(5, 1, 2, count_include_pad=False), nn.ReLU()
        )
        self.gate_logit = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.gate_logit.weight)
        nn.init.constant_(self.gate_logit.bias, -3.0)
        self.scales = nn.ParameterList([nn.Parameter(torch.zeros(1, c, 1, 1)) for c in (96, 96, 48, 48)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, planes, x0, alpha):
        return self.forward_with_gate(planes, x0, alpha)[0]

    def forward_with_gate(self, planes, x0, alpha):
        # Standardization amplifies the wider bell in proportion to its sigma.
        # Put both bells on the same scale for gate localization near boundaries.
        wide = 16 + len(LAGS)
        conditioning = torch.cat((planes[:, :wide], planes[:, wide:98] * (BELLS[0] / BELLS[1])), 1)
        logits = self.gate_logit(self.gate_features(conditioning))
        if logits.dtype != x0.dtype:
            logits = logits.to(x0.dtype)
        gate = F.interpolate(logits, scale_factor=2, mode="bilinear", align_corners=False).sigmoid()
        x = self.intro(planes)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle_blks(x)
        details = []
        for level, (decoder, up, skip, head) in enumerate(zip(self.decoders, self.ups, reversed(skips), self.heads)):
            x = up(x) + skip
            for index, block in enumerate(decoder):
                slot = 2 * level + index
                z = planes[:, 98 + slot : 99 + slot]
                if level == 0:
                    z = z[..., ::2, ::2]
                x = block(x) + self.scales[slot] * z
            details.append(head(x))
        detail = haar_idwt_ll0(details[1], details[0])
        # Preserve sub-percent changes around 1 in the mixed-precision training path.
        if detail.dtype != x0.dtype:
            detail = detail.to(x0.dtype)
        ratio = 0.35 * detail.tanh()
        return x0 * (1 + alpha * (gate * ratio)), logits.sigmoid()
