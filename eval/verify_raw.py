"""Propose and verify: generative detail kept only where the raw signs it off (fable-master-breakthrough §4.1).

A detail pattern d added over a window is tested against the whitened raw residual r0 = W(y - mosaic(x0)):

    t = <W mosaic(d), r0> / |W mosaic(d)|,   Normal(|W mosaic(d)|, 1) if d is in the scene, Normal(0, 1) if not.

y is the noisy linear Bayer mosaic (RGGB), x0 the Stage-1 clean linear camera RGB at the mosaic's size,
and W the noise whitener: one over each site's sigma from the calibrated shot and read levels, then the
inverse root of the camera's cross-colour noise correlation inside a 2x2 cell (R-G1, B-G2, G1-G2 and the
rest). Without it a camera that cooks its raw, the Ricohs' +0.2 red-green, reads as evidence.

fuse() takes K proposals, generative pictures of the scene in linear camera RGB (to_linear() brings a
developed picture back), keeps each one's fine band over x0, Delta_k, and adds every Delta_k moved by one
pixel each way, SHIFTS: for a periodic texture the prior supplies the pattern and the raw picks its
phase. In Hann windows of BLOCK px, half overlapping, it fits the mix of those patterns that best
explains r0, a ridge least squares with every coefficient held in [0, HIGHEST]. The evidence t of a
window is held out: the mix is fitted on one checkerboard half of the window's cells and tested on the
other, so a window of pure noise gives t ~ Normal(0, 1) however many patterns there are. Testing each
half on the other's fit and adding the two would not: on noise the two fits chase the same projection
and the halves' t correlate by about 0.8. One half costs a square root of two of the separation.

Four levels, one dial:

    precise    x0, every pixel measured
    natural    plus the fitted mix where t > TAU: detail the raw confirms
    natural+   plus, where the residual holds more fine-band energy than noise and nothing was confirmed,
               the first proposal's detail at the strength of that excess: statistics measured, positions not
    creative   x0 plus the first proposal's whole fine band: imagined

and the evidence map, t blended over the windows, per pixel.

    uv run verify_raw.py chart --iso 12800 --base r22-big \\
        --proposals out/chart-12800-r22-big--c0.npy out/chart-12800-r22-big--c2.npy --out cards/

scores Track A's proposals on the GR IIIx chart against Fable's six decision numbers (score()), for the
unguarded proposals and for natural, and writes scores.json, scores.md and a card per cut.
"""

import argparse
import dataclasses
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

SHIFTS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
BLOCK, TAU, HIGHEST, RIDGE, BAND, ITERATIONS = 32, 3.0, 1.25, 4.0, 2.0, 300
GAMMA = 2.2


def mosaic(rgb):
    """Camera RGB (..., 3, H, W) sampled as an RGGB sensor samples it, (..., H, W)."""
    out = rgb[..., 1, :, :].clone()
    out[..., 0::2, 0::2] = rgb[..., 0, 0::2, 0::2]
    out[..., 1::2, 1::2] = rgb[..., 2, 1::2, 1::2]
    return out


def pack(m):
    """A mosaic (..., H, W) as its R, G1, G2, B planes (..., 4, H / 2, W / 2)."""
    return torch.stack([m[..., 0::2, 0::2], m[..., 0::2, 1::2], m[..., 1::2, 0::2], m[..., 1::2, 1::2]], -3)


def blur(x, sigma):
    reach = max(1, int(3 * sigma + 0.5))
    taps = torch.arange(-reach, reach + 1, dtype=x.dtype, device=x.device)
    bell = torch.exp(-(taps**2) / (2 * sigma**2))
    bell = bell / bell.sum()
    shape = x.shape
    h, w = shape[-2:]
    flat = F.pad(x.reshape(-1, 1, h, w), (reach,) * 4, mode="reflect")
    across = sum(weight * flat[..., :, k : k + w] for k, weight in enumerate(bell))
    down = sum(weight * across[..., k : k + h, :] for k, weight in enumerate(bell))
    return down.reshape(shape)


def highpass(x, sigma=BAND):
    return x - blur(x, sigma)


def shifted(x, dy, dx):
    """x (..., H, W) moved dy down and dx across, its edge repeated into what opens up."""
    h, w = x.shape[-2:]
    padded = F.pad(x.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="replicate").reshape(*x.shape[:-2], h + 2, w + 2)
    return padded[..., 1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]


@dataclasses.dataclass
class Noise:
    """A frame's noise: variance shot * signal + read at each of the R, G1, G2, B sites, and the
    correlation (4, 4) of the noise of a 2x2 cell's four sites."""

    shot: torch.Tensor
    read: torch.Tensor
    correlation: torch.Tensor

    @classmethod
    def from_row(cls, row, gain=1.0, correlations=None):
        """A cameras.json row (read noise as a standard deviation, beside = R-G1 and B-G2, g1g2), or an
        accelerator.json one (its noise), for a frame scaled by gain. correlations (R-G1, B-G2, G1-G2)
        stand in for what the row has."""
        noise = row.get("noise", row)
        shot = torch.as_tensor(noise["shot"], dtype=torch.float32).expand(4) * gain
        read = (torch.as_tensor(noise["read"], dtype=torch.float32).expand(4) * gain).square()
        rg, bg = row.get("beside", (0.0, 0.0))
        g1g2 = row.get("g1g2", 0.0)
        if correlations is not None:
            rg, bg, g1g2 = correlations
        return cls(shot, read, correlation((rg, bg, g1g2)))

    @classmethod
    def measured(cls, noisy, clean, cell=8):
        """The noise of mosaics (..., H, W) against their clean twins: each site's shot and read by a line
        through block variance against block level, and the correlation of the noise over each sigma."""
        residual, level = pack(noisy - clean), pack(clean)
        blocks = (
            lambda planes: planes.unfold(-2, cell, cell)
            .unfold(-2, cell, cell)
            .transpose(0, -5)
            .reshape(4, -1, cell * cell)
        )
        r, s = blocks(residual), blocks(level)
        variance, mean = r.var(-1), s.mean(-1)
        design = torch.stack([mean, torch.ones_like(mean)], -1)
        fit = torch.linalg.lstsq(design, variance[..., None]).solution[..., 0]
        noise = cls(fit[:, 0].clamp_min(0), fit[:, 1].clamp_min(1e-12), torch.eye(4))
        z = (residual / noise.sigma(level)).transpose(0, -3).reshape(4, -1)
        noise.correlation = torch.corrcoef(z)
        return noise

    def sigma(self, signal):
        """Each site's noise sigma at a signal, packed (..., 4, h, w)."""
        view = lambda values: values.to(signal).view(4, 1, 1)
        return (view(self.shot) * signal.clamp_min(0) + view(self.read)).clamp_min(1e-12).sqrt()

    def whitener(self, signal, colour=True):
        """W at a signal, packed (..., 4, h, w): planes over each site's sigma, then through the inverse root
        of the correlation, so this noise comes out Normal(0, 1), each sample on its own. colour=False
        leaves the correlation out, the whitener a camera's cooking fools."""
        sigma, root = self.sigma(signal), self.root(signal, colour)
        return lambda planes: torch.einsum("ij,...jhw->...ihw", root, planes / sigma)

    def root(self, like, colour=True):
        """The inverse root of the correlation (4, 4) that whitener() mixes the sites by."""
        values, vectors = torch.linalg.eigh(self.correlation.to(like) if colour else torch.eye(4).to(like))
        return vectors @ torch.diag(values.clamp_min(1e-6).rsqrt()) @ vectors.T


def correlation(pairs):
    """The correlation (4, 4) of R, G1, G2, B noise from (R-G1, B-G2, G1-G2), the rest nothing."""
    rg, bg, g1g2 = pairs
    c = torch.eye(4)
    c[0, 1] = c[1, 0] = rg
    c[3, 2] = c[2, 3] = bg
    c[1, 2] = c[2, 1] = g1g2
    return c


def correlated_noise(signal, noise, generator=None):
    """Noise drawn as Noise says for a mosaic (H, W) at signal, cell by cell: what a cooked raw holds."""
    planes = pack(signal)
    z = torch.randn(planes.shape, generator=generator)
    chol = torch.linalg.cholesky(noise.correlation)
    return unpack(torch.einsum("ij,jhw->ihw", chol, z) * noise.sigma(planes))


def unpack(planes):
    h, w = planes.shape[-2:]
    out = planes.new_empty(*planes.shape[:-3], 2 * h, 2 * w)
    out[..., 0::2, 0::2], out[..., 0::2, 1::2], out[..., 1::2, 0::2], out[..., 1::2, 1::2] = planes.unbind(-3)
    return out


def to_linear(picture, wb, matrix, exposure=1.0, like=None):
    """Developed pictures (K, 3, H, W) back to linear camera RGB: 8-bit or 0 to 1, gamma GAMMA, after
    the colour matrix, white balance and exposure a picture of the chart gets. With like, x0, each
    colour is scaled so its coarse part meets x0's, which takes up a proposal's brightness drift."""
    shown = picture.float() / (255 if picture.dtype == torch.uint8 else 1)
    light = shown.clamp(0, 1) ** GAMMA / exposure
    camera = torch.einsum("ij,kjhw->kihw", torch.linalg.inv(torch.as_tensor(matrix).float()), light)
    camera = camera / torch.as_tensor(wb).float().view(1, 3, 1, 1)
    if like is None:
        return camera
    coarse, target = blur(camera, 8.0), blur(like, 8.0)
    gain = (coarse * target).sum((-1, -2), keepdim=True) / (coarse * coarse).sum((-1, -2), keepdim=True).clamp_min(
        1e-12
    )
    return camera * gain


def bounded_ridge(gram, target, ridge=RIDGE, highest=HIGHEST, iterations=ITERATIONS):
    """argmin of c G c / 2 - h c + ridge |c|^2 / 2 with each c in [0, highest], windows at once: G (L, J, J), h (L, J)."""
    system = gram + ridge * torch.eye(gram.shape[-1], dtype=gram.dtype)
    step = 1 / torch.linalg.eigvalsh(system)[:, -1:].clamp_min(1e-9)
    c = previous = momentum = torch.zeros_like(target)
    pace = 1.0
    for _ in range(iterations):
        c = (momentum - step * (torch.einsum("lij,lj->li", system, momentum) - target)).clamp(0, highest)
        later = (1 + (1 + 4 * pace**2) ** 0.5) / 2
        momentum, previous, pace = c + (pace - 1) / later * (c - previous), c, later
    return c


def windows_of(planes, side, hop):
    """Planes (C, h, w) as windows (L, C, side * side), and the grid's shape."""
    unfolded = F.unfold(planes[None], side, stride=hop)[0]
    rows = (planes.shape[-2] - side) // hop + 1
    return unfolded.view(planes.shape[0], side * side, -1).permute(2, 0, 1), (rows, unfolded.shape[-1] // rows)


def blended(values, side, hop, size, window):
    """Per-window values (L, C) laid back as maps (C, h, w): each window's value under its Hann
    window, over the sum of the windows."""
    columns = values.T[:, None, :] * window.view(1, -1, 1)
    total = F.fold(columns.reshape(-1, side * side, values.shape[0]), size, side, stride=hop)
    weight = F.fold(window.view(1, -1, 1).expand(1, -1, values.shape[0]), size, side, stride=hop)
    return total[:, 0] / weight[:, 0].clamp_min(1e-9)


def fuse(
    y, x0, proposals, noise, block=BLOCK, tau=TAU, highest=HIGHEST, ridge=RIDGE, band=BAND, shifts=SHIFTS, colour=True
):
    """The dial's four levels (3, H, W each) and the evidence of K proposals (K, 3, H, W) against a
    noisy mosaic y (H, W) and the Stage-1 picture x0 (3, H, W), all linear camera RGB on y's scale.

    In the result: levels; t, the evidence per pixel (H, W); gate, how much natural adds there (H, W);
    and per window, of the grid's shape: windows_t, the held-out t; matched, each proposal's
    plain matched filter as it was drawn (L, K); coefficients (L, K * len(shifts)), fitted over the
    whole window; excess, the residual's fine-band energy over the noise's, less 1.
    """
    y, x0, proposals = y.double(), x0.double(), proposals.double()
    delta = highpass(proposals - x0, band)
    basis = torch.stack([shifted(d, dy, dx) for d in delta for dy, dx in shifts])
    m0 = pack(mosaic(x0))
    white = noise.whitener(m0, colour)
    residual = white(pack(y) - m0)
    patterns = white(pack(mosaic(basis)))
    side, hop = block // 2, block // 4
    h, w = residual.shape[-2:]
    pad = (hop, hop + (-(w - side) % hop), hop, hop + (-(h - side) % hop))
    padded = lambda planes: F.pad(planes, pad)
    inside = padded(torch.ones(1, h, w, dtype=y.dtype))
    cells = torch.arange(h)[:, None] + torch.arange(w)
    half = padded((cells % 2 == 0).to(y.dtype)[None])
    hann = torch.hann_window(side, periodic=True, dtype=y.dtype)
    window = torch.outer(hann, hann).flatten()

    r, grid = windows_of(padded(residual), side, hop)
    b = windows_of(padded(patterns).flatten(0, 1), side, hop)[0].unflatten(1, (len(basis), 4))
    valid = windows_of(inside, side, hop)[0][:, 0]
    first = windows_of(half, side, hop)[0][:, 0] * valid
    weights = {"all": window * valid, "a": window * first, "b": window * (valid - first)}
    r, b = r.flatten(1), b.flatten(2)
    expand = lambda weight: weight.repeat(1, 4)
    gram = lambda weight, power=1: torch.einsum("ljs,lks->ljk", b * expand(weight)[:, None] ** power, b)
    aimed = lambda weight: torch.einsum("ljs,ls->lj", b, expand(weight) * r)

    coefficients = bounded_ridge(gram(weights["all"]), aimed(weights["all"]), ridge, highest)
    zero = torch.zeros(len(basis), dtype=y.dtype)
    zero[[k * len(shifts) + shifts.index((0, 0)) for k in range(len(proposals))]] = 1

    c = bounded_ridge(gram(weights["a"]), aimed(weights["a"]), ridge, highest)
    c = torch.where(c.abs().sum(1, keepdim=True) > 0, c, zero)
    spread = torch.einsum("lj,ljk,lk->l", c, gram(weights["b"], 2), c).clamp_min(1e-30).sqrt()
    windows_t = torch.einsum("lj,lj->l", c, aimed(weights["b"])) / spread
    plain = gram(weights["all"], 2).diagonal(dim1=1, dim2=2)
    at = zero.bool()
    matched = aimed(weights["all"])[:, at] / plain[:, at].clamp_min(1e-30).sqrt()

    unit = torch.zeros(1, 1, 15, 15, dtype=y.dtype)
    unit[..., 7, 7] = 1
    kernel = highpass(unit, band / 2)
    kappa = kernel.square().sum()
    alike = F.conv2d(kernel, kernel, padding=14).square().sum() / kappa**2
    banded = lambda planes: windows_of(padded(highpass(planes, band / 2)), side, hop)[0].flatten(1)
    every = expand(weights["all"])
    energy = lambda fine: (every * fine.square()).sum(1) / every.sum(1).clamp_min(1e-9)
    excess = energy(banded(residual)) / kappa - 1
    spread = (2 * alike * (every**2).sum(1)) ** 0.5 / every.sum(1).clamp_min(1e-9)
    measured = excess / spread > tau
    strength = energy(banded(patterns[shifts.index((0, 0))])) / kappa
    confirmed = (windows_t > tau).to(y.dtype)
    texture = (excess.clamp_min(0) / strength.clamp_min(1e-12)).sqrt().clamp(max=1) * measured * (1 - confirmed)

    size = (h + pad[2] + pad[3], w + pad[0] + pad[1])
    lay = lambda values: blended(values, side, hop, size, window)[:, pad[2] : pad[2] + h, pad[0] : pad[0] + w]
    full = lambda maps: F.interpolate(maps[None], scale_factor=2, mode="bilinear", align_corners=False)[0]
    fields = full(
        lay(torch.cat([coefficients * confirmed[:, None], windows_t[:, None], confirmed[:, None], texture[:, None]], 1))
    )
    mix, t_map, gate, drawn = fields[: len(basis)], fields[-3], fields[-2], fields[-1]
    natural = x0 + torch.einsum("jhw,jchw->chw", mix, basis)
    levels = {
        "precise": x0,
        "natural": natural,
        "natural+": natural + drawn * delta[0],
        "creative": x0 + delta[0],
    }
    return {
        "levels": {name: level.float() for name, level in levels.items()},
        "t": t_map.float(),
        "gate": gate.float(),
        "windows_t": windows_t.float().view(grid),
        "matched": matched.float().view(*grid, -1),
        "coefficients": coefficients.float().view(*grid, -1),
        "excess": excess.float().view(grid),
    }


def split(y, x0, noise, seed=0):
    """A noisy mosaic y (H, W) as two halves whose noise is independent (fable-stage2 §2.1): z drawn as
    the camera's noise at the level of a first-pass picture x0 (3, H, W), y_a = y + z proposes and
    y_b = y - z verifies. Each half holds twice the noise variance, the Noise returned third."""
    z = correlated_noise(mosaic(x0.float()).clamp_min(0), noise, torch.Generator().manual_seed(seed))
    return y + z.to(y), y - z.to(y), Noise(noise.shot * 2, noise.read * 2, noise.correlation)


def fuse_twofold(halves, x0, a, b, **options):
    """fuse() both ways over split(): a = (x0_a, proposals_a) made from y_a alone is verified against
    y_b, and b from y_b against y_a. Each level's change over its half's picture is averaged onto x0,
    the picture of the whole frame. t is the two folds' held-out t added over root 2, Normal(0, 1)
    where nothing is there; gate averages how much natural adds in each."""
    y_a, y_b, doubled = halves
    folds = (fuse(y_b, *a, doubled, **options), fuse(y_a, *b, doubled, **options))
    starts = (a[0].float(), b[0].float())
    levels = {
        name: x0.float() + sum(fold["levels"][name] - start for fold, start in zip(folds, starts)) / 2
        for name in folds[0]["levels"]
    }
    return {
        "levels": levels,
        "t": (folds[0]["t"] + folds[1]["t"]) / 2**0.5,
        "gate": (folds[0]["gate"] + folds[1]["gate"]) / 2,
        "windows_t": (folds[0]["windows_t"] + folds[1]["windows_t"]) / 2**0.5,
        "folds": folds,
    }


def luma_fine(picture):
    """The finest band of pictures' (..., 3, H, W, 0 to 1) brightness in 8-bit levels, as the visual audit cuts it."""
    luma = (picture * picture.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(-3) * 255
    return luma - blur(luma, 1.0)


def kept(result, truth):
    """The share of the truth's finest band a result holds in phase, pictures (3, H, W)."""
    made, real = luma_fine(result), luma_fine(truth)
    return ((made * real).sum() / (real * real).sum().clamp_min(1e-12)).item()


#: The chart cuts Track A is scored on: name, kind, window, left, top, all 128 px.
CUTS = (
    ("autumn-leaf fabric", "cloth", 18, 320, 96),
    ("burlap weave", "cloth", 15, 128, 96),
    ("beige damask", "cloth", 7, 160, 128),
    ("white gauze", "cloth", 29, 288, 224),
    ("white embossed cloth", "invisible", 15, 160, 320),
    ("grey wall 2", "flat", 31, 128, 128),
    ("grey wall 1", "flat", 22, 256, 128),
    ("dark card", "dark", 21, 256, 64),
)
SIDE = 128
#: What each of A1 to A6 has to be, fable-master-breakthrough §6.
PASS = {"A1": 0.05, "A2_energy": (0.8, 1.1), "A2_dists": 0.2, "A3": 0.10, "A4": 0.25, "A5": 1.25, "A6": 0.01}


def score(pictures, clean, noisy, ours="ours"):
    """Fable's six numbers for every picture against ours, on CUTS. pictures {name: {window: (3, H, W)}}
    are developed, 0 to 1, as are clean and noisy {window: (3, H, W)}; natural, when it is among them,
    is also what A4 asks of: the share of each other picture's added fine-band energy it keeps.

    A1, flat grain change over ours (OCR drift is score.py --ocr's); A2, the fine-band energy over the
    clean frame's and how much smaller DISTS against clean is than ours; A3, kept over ours; A4; A5,
    dark grain over ours; A6, leak rho over every window of the flat and dark cuts, less ours.
    """
    import quality

    dists = quality.dists_model("cpu")
    cut = lambda picture, w, x, y: picture[..., y : y + SIDE, x : x + SIDE]
    rows = {}
    for name, by_window in pictures.items():
        row = {"cuts": {}}
        for label, kind, w, x, y in CUTS:
            if w not in by_window:
                continue
            made, truth, given = (cut(p[w], w, x, y) for p in (by_window, clean, noisy))
            fine = luma_fine(made)
            entry = {
                "grain": fine.square().mean().sqrt().item(),
                "energy": (fine.square().mean() / luma_fine(truth).square().mean()).item(),
                "kept": kept(made, truth),
            }
            with torch.no_grad():
                entry["dists"] = dists(made[None].float(), truth[None].float()).item()
            entry["leak"] = quality.leak_windows(made[None], truth[None], given[None], window=16)[0].mean().item()
            if name.startswith("kandinsky") and "natural" in pictures and w in pictures["natural"]:
                added = luma_fine(made) - luma_fine(cut(pictures[ours][w], w, x, y))
                kept_back = luma_fine(cut(pictures["natural"][w], w, x, y)) - luma_fine(cut(pictures[ours][w], w, x, y))
                entry["added"], entry["survived"] = added.square().sum().item(), (kept_back * added).sum().item()
            row["cuts"][label] = entry | {"kind": kind}
        rows[name] = row
    base = rows[ours]["cuts"]
    for name, row in rows.items():
        cuts = row["cuts"]
        over = lambda kinds, field, how: [
            how(cuts[c][field], base[c][field]) for c in cuts if cuts[c]["kind"] in kinds and c in base
        ]
        mean = lambda values: float(np.mean(values)) if values else None
        a = {
            "A1": max(over(("flat",), "grain", lambda m, o: m - o), default=None),
            "A2_energy": mean([cuts[c]["energy"] for c in cuts if cuts[c]["kind"] == "cloth"]),
            "A2_dists": mean(over(("cloth",), "dists", lambda m, o: 1 - m / o)),
            "A3": mean(over(("cloth",), "kept", lambda m, o: m - o)),
            "A5": max(over(("dark",), "grain", lambda m, o: m / o), default=None),
            "A6": mean(over(("flat", "dark"), "leak", lambda m, o: m - o)),
        }
        cloth = [cuts[c] for c in cuts if cuts[c]["kind"] == "cloth" and "added" in cuts[c]]
        if cloth:
            a["A4"] = sum(c["survived"] for c in cloth) / max(sum(c["added"] for c in cloth), 1e-12)
        row["A"] = a
        row["pass"] = {
            "A1": a["A1"] is not None and a["A1"] <= PASS["A1"],
            "A2": a["A2_energy"] is not None
            and PASS["A2_energy"][0] <= a["A2_energy"] <= PASS["A2_energy"][1]
            and a["A2_dists"] >= PASS["A2_dists"],
            "A3": a["A3"] is not None and a["A3"] >= PASS["A3"],
            "A4": a.get("A4") is not None and a["A4"] >= PASS["A4"],
            "A5": a["A5"] is not None and a["A5"] <= PASS["A5"],
            "A6": a["A6"] is not None and a["A6"] <= PASS["A6"],
        }
    return rows


def table(rows):
    keys = ("A1", "A2_energy", "A2_dists", "A3", "A4", "A5", "A6")
    show = lambda v: "—" if v is None else f"{v:+.3f}"
    lines = ["| picture | " + " | ".join(keys) + " | pass |", "|---" * (len(keys) + 2) + "|"]
    for name, row in rows.items():
        passed = ", ".join(k for k, v in row["pass"].items() if v) or "none"
        lines.append(f"| {name} | " + " | ".join(show(row["A"].get(k)) for k in keys) + f" | {passed} |")
    return "\n".join(lines)


def card(path, label, panels):
    """One row of 3x crops, each with its name above it: pictures (3, h, w) 0 to 1, or a t-map (h, w)."""
    from PIL import Image, ImageDraw

    tiles = []
    for name, panel in panels.items():
        if panel.dim() == 2:
            t = (panel.clamp(-2, 8) + 2) / 10
            panel = torch.stack([t, (1 - (t - 0.5).abs() * 2).clamp(0, 1), 1 - t])
        array = (panel.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        tile = Image.fromarray(array).resize((array.shape[1] * 3, array.shape[0] * 3), Image.NEAREST)
        framed = Image.new("RGB", (tile.width, tile.height + 22), "white")
        framed.paste(tile, (0, 22))
        ImageDraw.Draw(framed).text((4, 4), name, fill="black")
        tiles.append(framed)
    sheet = Image.new("RGB", (sum(t.width + 6 for t in tiles), tiles[0].height + 24), "white")
    ImageDraw.Draw(sheet).text((4, 4), label, fill="black")
    for at, tile in enumerate(tiles):
        sheet.paste(tile, (at * (tile.width + 6), 24))
    sheet.save(path)


def chart(args):
    """Score Track A's proposals for one ISO and base on the GR IIIx chart (score()), fused and not."""
    torch.Tensor.cuda = lambda self, *_, **__: self
    import bench_raw

    frames, isos, _, wb, matrix, twins, *_ = bench_raw.windows("gr3x")
    k = isos.index(args.iso)
    exposure = (0.108 / bench_raw.develop(frames[0], wb, matrix).median()).item()
    shown = lambda camera: (torch.einsum("ij,...jhw->...ihw", matrix, camera * wb.view(3, 1, 1)) * exposure).clamp(
        0, 1
    ) ** (1 / GAMMA)
    linear = lambda picture, like=None: to_linear(picture, wb, matrix, exposure, like)
    kandinsky = pathlib.Path(args.kandinsky)
    order = args.windows or json.loads((kandinsky / "in/chart-windows.json").read_text())["windows"]
    wanted = sorted({w for _, _, w, _, _ in CUTS} & set(order))
    stacks = {pathlib.Path(p).stem.split("--")[-1]: np.load(kandinsky / p, mmap_mode="r") for p in args.proposals}
    base = np.load(pathlib.Path(args.cache) / f"gr3x-{args.iso}-{args.base}.npy", mmap_mode="r")
    as_picture = lambda array: torch.from_numpy(np.asarray(array)).permute(2, 0, 1)
    noise = Noise.measured(frames[1 + k][wanted], twins[k][wanted])
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pictures = {"ours": {}, **{f"kandinsky-{name}": {} for name in stacks}, "natural": {}, "natural+": {}}
    clean, noisy, evidence = {}, {}, {}
    for w in wanted:
        x0 = linear(as_picture(base[w])[None])[0]
        proposals = torch.cat([linear(as_picture(s[order.index(w)])[None], x0) for s in stacks.values()])
        fused = fuse(frames[1 + k][w], x0, proposals, noise, block=args.block, tau=args.tau)
        pictures["ours"][w] = shown(x0)
        for name, s in stacks.items():
            pictures[f"kandinsky-{name}"][w] = as_picture(s[order.index(w)]).float() / 255
        pictures["natural"][w] = shown(fused["levels"]["natural"])
        pictures["natural+"][w] = shown(fused["levels"]["natural+"])
        clean[w], noisy[w] = (
            shown(bench_raw.bilinear(twins[k][w : w + 1])[0]),
            shown(bench_raw.bilinear(frames[1 + k][w : w + 1])[0]),
        )
        evidence[w] = fused
        print(
            f"window {w}: confirmed {(fused['windows_t'] > args.tau).float().mean().item():.3f} of windows, "
            f"t mean {fused['windows_t'].mean().item():+.2f}",
            flush=True,
        )
    rows = score(pictures, clean, noisy)
    for label, _, w, x, y in CUTS:
        if w not in evidence:
            continue
        cut = lambda p: p[..., y : y + SIDE, x : x + SIDE]
        panels = {"clean": cut(clean[w]), "noisy": cut(noisy[w])} | {n: cut(p[w]) for n, p in pictures.items()}
        card(
            out / f"{args.iso}-{args.base}-{label.replace(' ', '-')}.png",
            f"{label}, ISO {args.iso}, base {args.base}",
            panels | {"evidence t": cut(evidence[w]["t"])},
        )
    (out / "scores.json").write_text(
        json.dumps(
            {"iso": args.iso, "base": args.base, "noise": dataclasses.asdict(noise), "rows": rows},
            default=lambda v: v.tolist(),
            indent=1,
        )
    )
    (out / "scores.md").write_text(f"# Track A on the chart, ISO {args.iso}, base {args.base}\n\n{table(rows)}\n")
    print(table(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("chart", help="Fable's A1-A6 for Track A's proposals on the GR IIIx chart")
    one.add_argument("--iso", type=int, default=12800)
    one.add_argument("--base", default="r22-big", help="the Stage-1 model whose chart pictures are x0")
    one.add_argument("--proposals", nargs="+", required=True, help="Track A output stacks, relative to --kandinsky")
    one.add_argument("--windows", type=int, nargs="*", help="the chart windows the stacks hold, in order")
    one.add_argument("--kandinsky", default="/srv/sn850x/bassim/denoise/v2-research/kandinsky-eval")
    one.add_argument("--cache", default="/srv/sn850x/bassim/denoise/v2-research/visual-audit/cache")
    one.add_argument("--block", type=int, default=BLOCK)
    one.add_argument("--tau", type=float, default=TAU)
    one.add_argument("--out", required=True)
    args = parser.parse_args()
    chart(args)


if __name__ == "__main__":
    main()
