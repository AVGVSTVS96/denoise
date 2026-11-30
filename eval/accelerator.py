"""Sensor cooking on packed RGGB, in linear camera units.

Each accelerator.json row describes one measured camera and ISO. The fitted vector
contains red/blue chroma strengths, diagonal/axial green strengths, green range
width and tail compression, pre-cook R/G/B innovation scales, effective R/B balance
multipliers and the green signal-transfer correction. One row applies to a whole crop.
"""

import torch
import torch.nn.functional as F


def shifted(x, dy, dx):
    h, w = x.shape[-2:]
    return F.pad(x, (1, 1, 1, 1), mode="replicate")[..., 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]


def bilateral(center, neighbors, sigma, width, strength):
    delta = torch.stack(neighbors) - center
    weights = torch.exp(-0.5 * (delta / (width * sigma).clamp_min(1e-7)).square())
    return center + strength * (delta * weights).sum(0) / (1 + weights.sum(0))


def cook(raw, sigma, wb, parameters):
    """raw/sigma N,4,H,W; wb N,2 red/blue gains; parameters N,6."""
    red, g1, g2, blue = raw.split(1, 1)
    sr, s1, s2, sb = sigma.split(1, 1)
    wr, wb = wb.view(-1, 2, 1, 1).split(1, 1)
    cr, cb, diag, axial, width, compression = parameters.view(-1, 6, 1, 1).split(1, 1)
    gr = (g1 + shifted(g1, 0, -1) + g2 + shifted(g2, -1, 0)) / 4
    gb = (g1 + shifted(g1, 1, 0) + g2 + shifted(g2, 0, 1)) / 4
    axis = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def chroma(color, guide, gain, std, strength):
        diff = gain * color - guide
        neighbors = [shifted(diff, y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y]
        return (guide + bilateral(diff, neighbors, gain * std + (s1 + s2) / 4, 3.0, strength)) / gain

    def green(center, other, direction, std):
        neighbors = [shifted(other, y, x) for y in (0, -direction) for x in (0, direction)]
        scale = std * (1 + 0.3 / (1 + center.clamp_min(0) / (8 * std + 1e-8)))
        same = [shifted(center, y, x) for y, x in axis]
        smooth = bilateral(center, neighbors, scale, width, diag)
        smooth = smooth + bilateral(center, same, scale, width, axial) - center
        # Compress isolated innovations around a local mean, gated off at scene edges.
        near = torch.stack(neighbors + same)
        mean = near.mean(0)
        residual = smooth - mean
        gate = torch.exp(-near.var(0, unbiased=False) / (8 * scale.square() + 1e-12))
        limited = 2 * scale * torch.tanh(residual / (2 * scale + 1e-8))
        return smooth + compression * gate * (limited - residual)

    return torch.cat(
        [chroma(red, gr, wr, sr, cr), green(g1, g2, 1, s1), green(g2, g1, -1, s2), chroma(blue, gb, wb, sb, cb)], 1
    )


def sensor_response(scene, innovation, sigma, wb, parameters):
    """Separate the fitted green signal response from the correlation of the innovations.

    scene is the simulator's latent exposure. It never enters the conditioning network.
    The flat-field cook is fitted first. A bounded noiseless quincunx correction accounts
    for signal attenuation that the residual covariance alone cannot identify.
    """
    scale = parameters[:, [6, 7, 7, 8], None, None]
    std = sigma * scale
    raw = scene + innovation * scale
    result = cook(raw, std, wb * parameters[:, 9:11], parameters[:, :6])
    green = scene[:, 1:3]
    other = green.flip(1)
    # G1 is northeast of G2 in the same packed cell.
    diagonal = [
        torch.cat([shifted(other[:, :1], -y, x), shifted(other[:, 1:], y, -x)], 1) for y in (0, 1) for x in (0, 1)
    ]
    smoothed = bilateral(green, diagonal, sigma[:, 1:3], 2.0, parameters[:, 11:12, None, None])
    # Apply less innovation shrinkage in bright regions and near strong green edges.
    mean = F.avg_pool2d(green, 3, 1, 1, count_include_pad=False)
    contrast = ((green - mean) / (std[:, 1:3] + 1e-7)).square()
    keep = (0.82 + 0.36 / (1 + mean.clamp_min(0) / (8 * std[:, 1:3] + 1e-7))) / (1 + contrast / 16)
    out_green = raw[:, 1:3] + keep * (result[:, 1:3] - raw[:, 1:3]) + (smoothed - green)
    return torch.cat([result[:, :1], out_green, result[:, 3:]], 1)


def sample(clean, rows, wb, parameters, noise_fn):
    """Draw innovations with the pre-cooking variance then cook signal and noise together."""
    noisy = noise_fn(clean, rows)
    packed = F.pixel_unshuffle(noisy[:, None], 2)
    mean = F.pixel_unshuffle(clean[:, None], 2)
    sigma = (
        (mean.clamp_min(0) * rows["shot"][..., None, None] + rows["read"][..., None, None].square())
        .clamp_min(1e-12)
        .sqrt()
    )
    return F.pixel_shuffle(sensor_response(mean, packed - mean, sigma, wb, parameters), 2)[:, 0]
