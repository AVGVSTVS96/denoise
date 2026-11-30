"""Experiment 1 of fable-stage2-texture-breakthrough §5: the split verifier with no training.

Every frame is split (verify_raw.split) and the base renders y, y_a and y_b. Arms:

    X  the base sharpened, through the split verifier: is the null honest (real flat windows over tau <= 2%)
    T  the true picture (SYN): how much power is left (cloth kept >= 0.75 at ISO 12,800)
    W  cross-fitted Wiener: the 4x4 cross-plane excess spectrum measured on one half's residual
       shrinks the other half's, then the other way (fabric kept >= 0.30, damask +0.05)
    S  texture shaped by the evidence (§2.5): the two halves' residual excess spectrum with the
       camera's own noise spectrum taken out, phases drawn, amplitude fitted on SYN windows that are
       not scored, and off where the whole frame's residual shows a deficit, which is where the base
       already passes noise because it already holds the detail
    K, K2  Kandinsky proposals made on x0_a and x0_b (export writes them), through the split verifier

    CUDA_VISIBLE_DEVICES= uv run split_eval.py run --weights .../v2-s1-pilot/joint.pth --name v2-s1-pilot
    uv run split_eval.py export --weights .../v2-s1-crisp/joint.pth --name v2-s1-crisp
    uv run split_eval.py run --weights ... --name v2-s1-crisp --arms X T W S K K2 --k-views c4 c2 --k2-views x2c4

SYN is the chart's base-ISO frame with noise drawn at the measured levels, so truth and noise are
exact; REAL is the real frame against its resampled twin.
"""

import argparse
import dataclasses
import functools
import json
import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

import noise_acf
import verify_raw as vr

RESEARCH = pathlib.Path("/srv/sn850x/bassim/denoise/v2-research")
OUT = RESEARCH / "exp1-split"
CUTS = vr.CUTS + (("print-on-weave", "cloth", 6, 270, 270),)
WINDOWS = sorted({w for *_, w, _, _ in CUTS})
CLOTH = ("autumn-leaf fabric", "burlap weave", "beige damask", "white gauze")
FLATS = (31, 22, 21)
ISOS = (12800, 25600)
INNER = 96


def on_cpu():
    """bench_raw and train_raw put everything on the GPU; without one, leave it where it is."""
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *_, **__: self
        torch.nn.Module.cuda = lambda self, *_, **__: self


class Chart:
    """The GR IIIx chart's windows: the clean frame, each ISO's noisy frame and its twin."""

    def __init__(self, camera="gr3x"):
        import bench_raw

        self.name = camera
        self.frames, self.isos, self.means, self.wb, self.matrix, self.twins, *_ = bench_raw.windows(camera)
        self.bilinear = bench_raw.bilinear
        self.exposure = (0.108 / bench_raw.develop(self.frames[0], self.wb, self.matrix).median()).item()
        self.measured = {}

    def at(self, iso):
        return self.isos.index(iso)

    def mean(self, iso):
        return self.means[self.at(iso)]

    def noise(self, iso):
        if iso not in self.measured:
            k = self.at(iso)
            self.measured[iso] = vr.Noise.measured(self.frames[1 + k][list(FLATS)], self.twins[k][list(FLATS)])
        return self.measured[iso]

    def real(self, iso, windows):
        return self.frames[1 + self.at(iso)][list(windows)]

    def twin(self, iso, windows):
        return self.twins[self.at(iso)][list(windows)]

    def truth(self, iso, windows):
        k, ws = self.at(iso), list(windows)
        clean = self.frames[0][ws]
        return clean * (self.twins[k][ws].mean((-1, -2), keepdim=True) / clean.mean((-1, -2), keepdim=True))

    def syn(self, iso, windows, seed=7):
        generator = torch.Generator().manual_seed(seed + iso)
        truth = self.truth(iso, windows)
        return truth + torch.stack([vr.correlated_noise(t.clamp_min(0), self.noise(iso), generator) for t in truth])

    def shown(self, camera):
        """Linear camera RGB (..., 3, H, W) developed as the audit develops the chart, 0 to 1."""
        light = torch.einsum("ij,...jhw->...ihw", self.matrix.to(camera), camera * self.wb.to(camera).view(3, 1, 1))
        return (light * self.exposure).clamp(0, 1) ** (1 / vr.GAMMA)

    def linear(self, picture, like=None):
        return vr.to_linear(picture, self.wb, self.matrix, self.exposure, like)


class Base:
    """A Stage-1 model's pictures of mosaics, camera RGB (N, 3, H, W), cached on /srv by key."""

    def __init__(self, weights, name, cache):
        self.weights, self.name, self.cache = weights, name, pathlib.Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    @functools.cached_property
    def clean_up(self):
        import train_raw

        return train_raw.cleaner(train_raw.trained(self.weights))

    def render(self, key, mosaics, mean):
        path = self.cache / f"{self.name}-{key}.npy"
        if path.exists():
            return torch.from_numpy(np.load(path))
        with torch.no_grad():
            made = torch.cat([self.clean_up(m[None].float(), mean).float().cpu() for m in mosaics])
        np.save(path, made.numpy())
        return made


@dataclasses.dataclass
class Frames:
    """One ISO's windows, SYN or REAL, with everything the arms share."""

    kind: str
    iso: int
    windows: list
    y: torch.Tensor
    reference: torch.Tensor
    x0: torch.Tensor
    halves: list
    x0_a: torch.Tensor
    x0_b: torch.Tensor
    noise: vr.Noise
    camera: list


def prepare(chart, base, iso, kind, windows):
    """y, its reference (truth or twin), the base on y, the split halves and the base on each, and
    the camera's noise autocorrelation: noise_acf's for a real frame, none for drawn noise."""
    noise = chart.noise(iso)
    y = chart.syn(iso, windows) if kind == "SYN" else chart.real(iso, windows)
    reference = chart.truth(iso, windows) if kind == "SYN" else chart.twin(iso, windows)
    tag = f"{iso}-{kind}-w{'.'.join(map(str, windows))}"
    x0 = base.render(f"{tag}-full", y, chart.mean(iso))
    halves = [vr.split(y[i], x0[i], noise, seed=iso + w) for i, w in enumerate(windows)]
    x0_a = base.render(f"{tag}-a", torch.stack([h[0] for h in halves]), chart.mean(iso))
    x0_b = base.render(f"{tag}-b", torch.stack([h[1] for h in halves]), chart.mean(iso))
    camera = noise_acf.camera_row(chart.name, iso) if kind == "REAL" else [0.0] * (len(noise_acf.LAGS) + 1)
    return Frames(kind, iso, list(windows), y, reference, x0, halves, x0_a, x0_b, noise, camera)


def sharpen(x0):
    """Arm X's proposals: two unsharp masks of a base, a pure function of it."""
    return torch.stack([x0 + (x0 - vr.blur(x0, 1.0)), x0 + (x0 - vr.blur(x0, 2.0))])


def over_cut(windows_t, x, y):
    """The verifier windows lying wholly inside a 128 px cut at (x, y)."""
    hop, side = vr.BLOCK // 4, vr.SIDE // 2
    rows = [i for i in range(windows_t.shape[0]) if y // 2 <= i * hop - hop and i * hop + hop <= y // 2 + side]
    cols = [j for j in range(windows_t.shape[1]) if x // 2 <= j * hop - hop and j * hop + hop <= x // 2 + side]
    return windows_t[rows][:, cols].flatten()


def residual(y, x, noise):
    """The whitened packed residual (4, h, w) of y against a picture x, and x's packed mosaic."""
    m0 = vr.pack(vr.mosaic(x.double()))
    return noise.whitener(m0)(vr.pack(y.double()) - m0), m0


def unwhiten(planes, m0, noise):
    """What whitener(m0) took planes from: back to mosaic units, unpacked (H, W)."""
    values, vectors = torch.linalg.eigh(noise.correlation.double())
    root = vectors @ torch.diag(values.clamp_min(1e-6).sqrt()) @ vectors.T
    return vr.unpack(torch.einsum("ij,jhw->ihw", root, planes) * noise.sigma(m0))


class Frames2D:
    """Hann-windowed short-time Fourier frames of planes (C, h, w), side by hop."""

    def __init__(self, side, hop, size):
        self.side, self.hop, self.size = side, hop, size
        self.grid = tuple((n - side) // hop + 1 for n in size)
        hann = torch.hann_window(side, periodic=True, dtype=torch.float64)
        self.window = torch.outer(hann, hann)
        self.norm = self.window.square().sum()
        fy, fx = torch.meshgrid(torch.fft.fftfreq(side), torch.fft.fftfreq(side), indexing="ij")
        self.radius = torch.hypot(fy, fx)

    def forward(self, planes):
        c = planes.shape[0]
        patches = F.unfold(planes[None], self.side, stride=self.hop)[0].T.reshape(*self.grid, c, self.side, self.side)
        return torch.fft.fft2(patches * self.window)

    def inverse(self, spectra):
        c = spectra.shape[2]
        patches = (torch.fft.ifft2(spectra).real * self.window).reshape(-1, c * self.side**2).T[None]
        weight = (self.window**2).reshape(1, -1, 1).expand(1, -1, patches.shape[-1])
        out = F.fold(patches, self.size, self.side, stride=self.hop)[0]
        return out / F.fold(weight, self.size, self.side, stride=self.hop)[0].clamp_min(1e-3)

    def pooled(self, values, frames):
        """values (gy, gx, ...) averaged over a box of frames around each, edges repeated."""
        shape = values.shape
        flat = values.reshape(*shape[:2], -1).permute(2, 0, 1)[None]
        flat = F.avg_pool2d(F.pad(flat, (frames // 2,) * 4, mode="replicate"), frames, 1)
        return flat[0].permute(1, 2, 0).reshape(shape)


WIENER = {"side": 16, "hop": 4, "frames": 13, "band": 0.07}


def wiener_fold(estimate_from, apply_to, side=16, hop=4, frames=13, band=0.07):
    """Arm W for one fold, whitened packed planes (4, h, w) in and out: the local 4x4 cross-plane
    spectrum of estimate_from over a box of frames, less the noise's identity, shrinks apply_to
    above band cycles a packed pixel. The two halves' noise is independent, so the filter cannot
    have been fitted to the noise it filters."""
    stft = Frames2D(side, hop, tuple(apply_to.shape[-2:]))
    a = stft.forward(estimate_from).permute(0, 1, 3, 4, 2)
    power = torch.einsum("yxhwa,yxhwb->yxhwab", a, a.conj()) / stft.norm
    power = torch.view_as_complex(stft.pooled(torch.view_as_real(power).contiguous(), frames).contiguous())
    values, vectors = torch.linalg.eigh(power)
    shrink = ((values - 1).clamp_min(0) / values.clamp_min(1)).to(power.dtype)
    gain = (vectors * shrink[..., None, :]) @ vectors.conj().transpose(-1, -2)
    gain = gain * (stft.radius > band).to(gain.dtype)[..., None, None]
    b = stft.forward(apply_to).permute(0, 1, 3, 4, 2)
    return stft.inverse(torch.einsum("yxhwab,yxhwb->yxhwa", gain, b).permute(0, 1, 4, 2, 3))


def wiener_twofold(halves, x0, x0_a, x0_b, bilinear, **options):
    """Arm W's picture: each half's residual against the other half's base estimates the spectrum
    that filters the other residual, onto the other base; the two changes averaged onto x0."""
    y_a, y_b, doubled = halves
    r_a, m_b = residual(y_a, x0_b, doubled)
    r_b, m_a = residual(y_b, x0_a, doubled)
    delta = unwhiten(wiener_fold(r_a, r_b, **options), m_a, doubled) + unwhiten(
        wiener_fold(r_b, r_a, **options), m_b, doubled
    )
    return x0 + bilinear(delta[None].float())[0] / 2


TEXTURE = {"side": 32, "hop": 8, "frames": 5, "bins": 3, "band": 0.1, "low": 2.0, "high": 4.0}


def camera_spectrum(camera, side, scale):
    """The camera's own noise power over white (side, side), from its autocorrelation at the 40 lags
    and lag 0, times scale (1/2 on a split half)."""
    fy, fx = torch.meshgrid(*[torch.fft.fftfreq(side, dtype=torch.float64)] * 2, indexing="ij")
    values = torch.as_tensor(camera, dtype=torch.float64)
    wave = sum(2 * v * torch.cos(2 * math.pi * (fy * dy + fx * dx)) for v, (dy, dx) in zip(values, noise_acf.LAGS))
    return scale * (values[-1] + wave)


@functools.cache
def texture_null(size, side, hop, frames, bins, band, seeds=3):
    """The mean and spread of a window's total fine-band excess on white noise."""
    totals = []
    for seed in range(seeds):
        u = torch.randn(size, size, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        totals.append(_excess(u[None], torch.zeros(()), side, hop, frames, bins, band)[1])
    totals = torch.stack(totals)
    return totals.mean().item(), totals.std().item()


def _excess(us, noise_power, side, hop, frames, bins, band):
    """The fine-band power of whitened residuals us (n, H, W), averaged, pooled over frames and bins,
    over white noise plus noise_power: the excess spectrum per frame and its total."""
    stft = Frames2D(side, hop, tuple(us.shape[-2:]))
    power = (stft.forward(us).abs().square() / stft.norm).mean(2)
    power = stft.pooled(power, frames)
    power = F.avg_pool2d(F.pad(power.reshape(-1, 1, side, side), (bins // 2,) * 4, mode="circular"), bins, 1)
    over = (power.reshape(*stft.grid, side, side) - 1 - noise_power) * (stft.radius > band)
    return over, over.sum((-1, -2)), stft


def deficit_gate(y, x0, noise, camera, pool=20.0, band=1.0):
    """1 where the whole frame's residual holds more finest-band energy than the camera's noise, 0
    where it holds less: where the base passes noise because it already holds the detail. Read off
    noise_acf's planes, so the camera's own autocorrelation is out of it."""
    u = noise_acf.whitened(y, x0, noise)
    over = noise_acf.planes(u, camera, pools=(pool,)) * noise_acf.spread(pool).view(-1, 1, 1)
    unit = torch.zeros(1, 1, 31, 31, dtype=torch.float64)
    unit[..., 15, 15] = 1
    kernel = vr.highpass(unit, band)
    echo = F.conv2d(kernel, kernel, padding=15)[0, 0]
    weights = torch.tensor([2 * echo[15 + dy, 15 + dx] for dy, dx in noise_acf.LAGS] + [echo[15, 15]], dtype=torch.float64)
    kappa = echo[15, 15]
    excess = torch.einsum("l,lhw->hw", weights, over) / kappa
    spread = (2 * (echo.square().sum() / kappa**2) / (4 * math.pi * pool**2)) ** 0.5
    return (excess / spread / 2).clamp(0, 1)


def texture_twofold(frame, i, generator, side=32, hop=8, frames=5, bins=3, band=0.1, low=2.0, high=4.0):
    """Arm S's brightness ratio g (H, W) for window i: the two halves' residuals against the other
    half's base give the excess spectrum, the camera's noise spectrum out; each frame gets texture
    of that shape and power, phases drawn, nothing where the excess is within the null's spread or
    where the whole frame's residual shows a deficit."""
    y_a, y_b, doubled = frame.halves[i]
    pairs = ((y_a, frame.x0_b[i]), (y_b, frame.x0_a[i]))
    us = torch.stack([noise_acf.whitened(y, x, doubled) for y, x in pairs])
    over, total, stft = _excess(us, camera_spectrum(frame.camera, side, 0.5), side, hop, frames, bins, band)
    null_mean, null_spread = texture_null(us.shape[-1], side, hop, frames, bins, band)
    z = (total - null_mean) / null_spread
    gate = ((z - low) / (high - low)).clamp(0, 1)
    shape = over.clamp_min(0)
    spectrum = shape * ((total - null_mean).clamp_min(0) / shape.sum((-1, -2)).clamp_min(1e-9))[..., None, None]
    m0 = vr.pack(vr.mosaic(frame.x0[i].double()))
    snr = vr.unpack(m0.clamp_min(0) / frame.noise.sigma(m0) / 2**0.5)
    strength = (stft.forward(snr.square()[None])[..., 0, 0, 0].real / stft.window.sum()).clamp_min(1e-9)
    spectrum = spectrum * (gate / strength)[..., None, None]
    drawn = stft.forward(torch.randn(1, *us.shape[-2:], dtype=torch.float64, generator=generator))
    g = stft.inverse(drawn * spectrum.sqrt()[:, :, None])[0]
    return g * deficit_gate(frame.y[i], frame.x0[i], frame.noise, frame.camera), z


def cut_of(picture, x, y, side=vr.SIDE):
    return picture[..., y : y + side, x : x + side]


def inner(picture, x, y):
    edge = (vr.SIDE - INNER) // 2
    return picture[..., y + edge : y + edge + INNER, x + edge : x + edge + INNER]


def fine_rms(picture):
    return vr.luma_fine(picture).square().mean().sqrt().item()


def cuts_in(windows):
    return [c for c in CUTS if c[2] in windows]


def arm_x(chart, frame, tau):
    """Rows per flat cut: share of verifier windows over tau, per fold and with the folds combined,
    and the same proposer without the split."""
    rows = []
    for label, kind, w, x, y in cuts_in(frame.windows):
        if kind not in ("flat", "dark"):
            continue
        i = frame.windows.index(w)
        fused = vr.fuse_twofold(
            frame.halves[i], frame.x0[i], (frame.x0_a[i], sharpen(frame.x0_a[i])), (frame.x0_b[i], sharpen(frame.x0_b[i]))
        )
        folds = torch.cat([over_cut(fold["windows_t"], x, y) for fold in fused["folds"]])
        both = over_cut(fused["windows_t"], x, y)
        plain = over_cut(vr.fuse(frame.y[i], frame.x0[i], sharpen(frame.x0[i]), frame.noise)["windows_t"], x, y)
        rows.append(
            {
                "cut": label,
                "split_t": folds.mean().item(),
                "split_over": (folds > tau).float().mean().item(),
                "combined_over": (both > tau).float().mean().item(),
                "unsplit_t": plain.mean().item(),
                "unsplit_over": (plain > tau).float().mean().item(),
            }
        )
    return rows


def arm_t(chart, frame, tau):
    """Rows per cut: the true picture proposed in both folds; kept before and after, t over the cut."""
    truth = chart.bilinear(frame.reference.float())
    rows = []
    for label, kind, w, x, y in cuts_in(frame.windows):
        i = frame.windows.index(w)
        proposal = truth[i : i + 1]
        fused = vr.fuse_twofold(frame.halves[i], frame.x0[i], (frame.x0_a[i], proposal), (frame.x0_b[i], proposal))
        target = inner(chart.shown(truth[i]), x, y)
        kept = lambda picture: vr.kept(inner(chart.shown(picture), x, y), target)
        t = over_cut(fused["windows_t"], x, y)
        rows.append(
            {
                "cut": label,
                "kind": kind,
                "kept_x0": kept(frame.x0[i]),
                "kept_x0_a": kept(frame.x0_a[i]),
                "kept_natural": kept(fused["levels"]["natural"]),
                "t": t.mean().item(),
                "over": (t > tau).float().mean().item(),
            }
        )
    return rows


def arm_w(chart, frame):
    """Rows per cut: kept and finest-band RMS of the base and of the cross-fitted Wiener picture."""
    reference = chart.bilinear(frame.reference.float())
    rows = []
    for label, kind, w, x, y in cuts_in(frame.windows):
        i = frame.windows.index(w)
        made = wiener_twofold(frame.halves[i], frame.x0[i], frame.x0_a[i], frame.x0_b[i], chart.bilinear, **WIENER)
        target = chart.shown(reference[i])
        kept = lambda picture: vr.kept(inner(chart.shown(picture), x, y), inner(target, x, y))
        rows.append(
            {
                "cut": label,
                "kind": kind,
                "kept_x0": kept(frame.x0[i]),
                "kept_w": kept(made),
                "fine_x0": fine_rms(cut_of(chart.shown(frame.x0[i]), x, y)),
                "fine_w": fine_rms(cut_of(chart.shown(made), x, y)),
                "fine_clean": fine_rms(cut_of(target, x, y)),
            }
        )
    return rows


def textures(frame, seed=11):
    generator = torch.Generator().manual_seed(seed + frame.iso)
    return [texture_twofold(frame, i, generator, **TEXTURE)[0] for i in range(len(frame.windows))]


STRENGTHS = tuple(round(0.2 + 0.1 * k, 1) for k in range(15))


def amplitude(chart, frame, tile=64, levels=STRENGTHS):
    """Arm S's strength, fitted on SYN windows that are not scored: the one that brings the finest
    band of the tiles where texture was drawn closest to the clean frame's, in log RMS."""
    gs = textures(frame)
    truth = chart.shown(chart.bilinear(frame.reference.float()))
    tiles = lambda picture: F.unfold(vr.luma_fine(picture)[:, None, 32:-32, 32:-32], tile, stride=tile).square().mean(1)
    clean = tiles(truth)
    active = torch.stack([F.unfold(g.abs()[None, None, 32:-32, 32:-32].float(), tile, stride=tile).mean(1)[0] for g in gs]) > 0.01
    if not active.any():
        return 1.0, 0
    loss = []
    for s in levels:
        made = tiles(torch.stack([chart.shown(frame.x0[i] * (1 + s * g.float())) for i, g in enumerate(gs)]))
        loss.append(((made / clean.clamp_min(1e-9)).log()[active].square().mean()).item())
    return float(levels[int(np.argmin(loss))]), int(active.sum())


def arm_s(chart, frame, strength, dists):
    """Rows per cut: finest-band RMS, kept and DISTS against the reference, base and with texture."""
    reference = chart.shown(chart.bilinear(frame.reference.float()))
    rows = []
    gs = textures(frame)
    for label, kind, w, x, y in cuts_in(frame.windows):
        i = frame.windows.index(w)
        target = cut_of(reference[i], x, y)
        row = {"cut": label, "kind": kind, "fine_clean": fine_rms(target)}
        for tag, made in (("x0", frame.x0[i]), ("s", frame.x0[i] * (1 + strength * gs[i].float()))):
            picture = cut_of(chart.shown(made), x, y)
            with torch.no_grad():
                d = dists(picture[None].float(), target[None].float()).item()
            row |= {f"fine_{tag}": fine_rms(picture), f"kept_{tag}": vr.kept(picture, target), f"dists_{tag}": d}
        rows.append(row)
    return rows


def arm_k(chart, frame, stacks_a, stacks_b, tau):
    """Kandinsky's views of x0_a and x0_b (developed, (N, H, W, 3) uint8 each) through the split
    verifier: per cut, kept and the share of verifier windows over tau; and the natural pictures."""
    reference = chart.shown(chart.bilinear(frame.reference.float()))
    rows, naturals = [], []
    as_picture = lambda array: torch.from_numpy(np.asarray(array)).permute(2, 0, 1)
    for i, w in enumerate(frame.windows):
        a = torch.cat([chart.linear(as_picture(s[i])[None], frame.x0_a[i]) for s in stacks_a])
        b = torch.cat([chart.linear(as_picture(s[i])[None], frame.x0_b[i]) for s in stacks_b])
        fused = vr.fuse_twofold(frame.halves[i], frame.x0[i], (frame.x0_a[i], a), (frame.x0_b[i], b))
        natural = chart.shown(fused["levels"]["natural"])
        naturals.append(natural)
        for label, kind, cw, x, y in cuts_in([w]):
            t = over_cut(fused["windows_t"], x, y)
            kept = lambda picture: vr.kept(inner(picture, x, y), inner(reference[i], x, y))
            rows.append(
                {
                    "cut": label,
                    "kind": kind,
                    "kept_x0": kept(chart.shown(frame.x0[i])),
                    "kept_natural": kept(natural),
                    "fine_x0": fine_rms(cut_of(chart.shown(frame.x0[i]), x, y)),
                    "fine_natural": fine_rms(cut_of(natural, x, y)),
                    "over": (t > tau).float().mean().item(),
                }
            )
    return rows, torch.stack(naturals)


def export(args):
    """The developed base on y, y_a and y_b for Kandinsky, (N, H, W, 3) uint8, as kandinsky-eval/in holds them."""
    chart = Chart(args.camera)
    base = Base(args.weights, args.name, args.out / "cache")
    folder = args.out / "kandinsky-in"
    folder.mkdir(parents=True, exist_ok=True)
    for iso in args.isos:
        frame = prepare(chart, base, iso, "REAL", WINDOWS)
        for half, pictures in (("full", frame.x0), ("a", frame.x0_a), ("b", frame.x0_b)):
            developed = (chart.shown(pictures).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            np.save(folder / f"chart-{iso}-{args.name}-{half}.npy", developed)
    (folder / "chart-windows.json").write_text(json.dumps({"windows": WINDOWS}))
    print(f"wrote {folder}")


def fmt(rows, keys):
    lines = ["| " + " | ".join(["cut", *keys]) + " |", "|---" * (len(keys) + 1) + "|"]
    for r in rows:
        show = lambda v: f"{v:+.3f}" if isinstance(v, float) else str(v)
        lines.append("| " + " | ".join([r["cut"], *(show(r[k]) for k in keys)]) + " |")
    return "\n".join(lines)


def run(args):
    torch.set_grad_enabled(False)
    chart = Chart(args.camera)
    base = Base(args.weights, args.name, args.out / "cache")
    results, report, verdicts = {}, [f"# Experiment 1, split verifier, base {args.name}", ""], []
    dists = None
    for iso in args.isos:
        frames = {kind: prepare(chart, base, iso, kind, WINDOWS) for kind in ("REAL", "SYN")}
        here = results.setdefault(str(iso), {})
        report.append(f"## ISO {iso}\n")
        if "X" in args.arms:
            for kind, frame in frames.items():
                rows = here.setdefault("X", {})[kind] = arm_x(chart, frame, args.tau)
                report += [f"### X, sharpened base, {kind}\n", fmt(rows, ["split_t", "split_over", "combined_over", "unsplit_t", "unsplit_over"]), ""]
            worst = max(r["split_over"] for r in here["X"]["REAL"])
            verdicts.append((f"X {iso}: real flat windows over tau", f"{worst:.3f}", worst <= 0.02))
        if "T" in args.arms:
            rows = here["T"] = arm_t(chart, frames["SYN"], args.tau)
            report += ["### T, true picture, SYN\n", fmt(rows, ["kept_x0", "kept_x0_a", "kept_natural", "t", "over"]), ""]
            low = min(r["kept_natural"] for r in rows if r["cut"] in CLOTH)
            if iso == 12800:
                verdicts.append((f"T {iso}: lowest cloth kept", f"{low:.3f}", low >= 0.75))
        if "W" in args.arms:
            for kind, frame in frames.items():
                rows = here.setdefault("W", {})[kind] = arm_w(chart, frame)
                report += [f"### W, cross-fitted Wiener, {kind}\n", fmt(rows, ["kept_x0", "kept_w", "fine_x0", "fine_w", "fine_clean"]), ""]
            by = {r["cut"]: r for r in here["W"]["SYN"]}
            fabric, damask = by["autumn-leaf fabric"]["kept_w"], by["beige damask"]["kept_w"] - by["beige damask"]["kept_x0"]
            if iso == 12800:
                verdicts.append((f"W {iso} SYN: fabric kept; damask gain", f"{fabric:.3f}; {damask:+.3f}", fabric >= 0.30 and damask >= 0.05))
        if "S" in args.arms:
            aside = [w for w in range(chart.frames.shape[1]) if w not in WINDOWS]
            strength, tiles = amplitude(chart, prepare(chart, base, iso, "SYN", aside))
            here["S_strength"] = strength
            if dists is None:
                import quality

                dists = quality.dists_model("cpu")
            for kind, frame in frames.items():
                rows = here.setdefault("S", {})[kind] = arm_s(chart, frame, strength, dists)
                report += [
                    f"### S, evidence-shaped texture at strength {strength:.1f} (fitted on {tiles} SYN tiles not scored), {kind}\n",
                    fmt(rows, ["fine_clean", "fine_x0", "fine_s", "kept_x0", "kept_s", "dists_x0", "dists_s"]),
                    "",
                ]
            by = {r["cut"]: r for r in here["S"]["REAL"]}
            gain = 1 - by["autumn-leaf fabric"]["dists_s"] / by["autumn-leaf fabric"]["dists_x0"]
            worse = max(by[c]["dists_s"] / by[c]["dists_x0"] - 1 for c in by if by[c]["kind"] == "cloth" and c != "autumn-leaf fabric")
            flats = max(abs(by[c]["fine_s"] - by[c]["fine_x0"]) for c in by if by[c]["kind"] in ("flat", "dark"))
            verdicts.append(
                (f"S {iso} REAL: fabric DISTS better; worst other cloth; flats fine change", f"{gain:+.1%}; {worse:+.1%}; {flats:.3f}", gain >= 0.2 and worse <= 0.05 and flats < 0.005)
            )
        for arm, views in (("K", args.k_views), ("K2", args.k2_views)):
            if arm not in args.arms:
                continue
            folder = args.kandinsky
            load = lambda half: [np.load(folder / f"chart-{iso}-{args.name}-{half}--{v}.npy", mmap_mode="r") for v in views]
            rows, naturals = arm_k(chart, frames["REAL"], load("a"), load("b"), args.tau)
            here[arm] = rows
            np.save(args.out / f"{args.name}-{iso}-{arm}-natural.npy", (naturals.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
            report += [f"### {arm}, Kandinsky {' '.join(views)}, REAL\n", fmt(rows, ["kept_x0", "kept_natural", "fine_x0", "fine_natural", "over"]), ""]
    report += ["## Pass and kill\n", "| check | number | pass |", "|---|---|---|"]
    report += [f"| {name} | {number} | {'pass' if ok else 'FAIL'} |" for name, number, ok in verdicts]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(results, indent=1))
    text = "\n".join(report) + "\n"
    (args.out / f"{args.name}.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "export"):
        one = commands.add_parser(name)
        one.add_argument("--weights", required=True)
        one.add_argument("--name", required=True)
        one.add_argument("--camera", default="gr3x")
        one.add_argument("--isos", type=int, nargs="+", default=list(ISOS))
        one.add_argument("--out", type=pathlib.Path, default=OUT)
    one = commands.choices["run"]
    one.add_argument("--arms", nargs="+", default=["X", "T", "W", "S"], choices=["X", "T", "W", "S", "K", "K2"])
    one.add_argument("--tau", type=float, default=vr.TAU)
    one.add_argument("--kandinsky", type=pathlib.Path, default=OUT / "kandinsky-out")
    one.add_argument("--k-views", nargs="+", default=["c4", "c2"])
    one.add_argument("--k2-views", nargs="+", default=["x2c4"])
    args = parser.parse_args()
    on_cpu()
    {"run": run, "export": export}[args.command](args)


if __name__ == "__main__":
    main()
