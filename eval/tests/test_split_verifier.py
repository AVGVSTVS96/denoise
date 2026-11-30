import types

import pytest
import torch

import noise_acf
import split_eval as se
import verify_raw as vr

NOISE = vr.Noise(torch.full((4,), 1e-4), torch.full((4,), 1e-5), torch.eye(4))
CHART = types.SimpleNamespace(
    bilinear=lambda m: m[:, None].expand(-1, 3, -1, -1),
    shown=lambda camera: camera.clamp(0, 1) ** (1 / vr.GAMMA),
)


@pytest.fixture(scope="module", autouse=True)
def disable_gradients():
    with torch.no_grad():
        yield


def grey(plane):
    return plane.expand(3, *plane.shape[-2:]).clone()


def generator(seed):
    return torch.Generator().manual_seed(seed)


def woven(h, w, seed, amplitude=0.05):
    field = vr.blur(torch.randn(h, w, generator=generator(seed)), 0.8)
    return 0.2 + amplitude * field / field.std()


def denoised(mosaic, sigma=1.5):
    return grey(vr.blur(mosaic, sigma))


def frame(truth, window, seed, sigma=1.5, kind="REAL"):
    """A Frames of one grey window: truth (H, W), drawn noise, and a blur standing in for the base,
    or with sigma None a base that returns the truth."""
    base = (lambda y: grey(truth)) if sigma is None else (lambda y: denoised(y, sigma))
    y = truth + vr.correlated_noise(truth, NOISE, generator(seed))
    x0 = base(y)
    halves = vr.split(y, x0, NOISE, seed=seed + 1)
    x0_a, x0_b = base(halves[0]), base(halves[1])
    camera = [0.0] * (len(noise_acf.LAGS) + 1)
    return se.Frames(
        kind, 12800, [window], y[None], truth[None], x0[None], [halves], x0_a[None], x0_b[None], NOISE, camera
    )


def test_split_halves_are_independent_and_doubled():
    signal = torch.full((256, 256), 0.2)
    y = signal + vr.correlated_noise(signal, NOISE, generator(0))
    y_a, y_b, doubled = vr.split(y, grey(signal), NOISE, seed=1)
    assert torch.allclose(y_a + y_b, 2 * y)
    n_a, n_b = (y_a - signal).flatten(), (y_b - signal).flatten()
    expected = NOISE.sigma(torch.tensor(0.2).view(1, 1, 1))[0].square().item() * 2
    assert n_a.var().item() == pytest.approx(expected, rel=0.03)
    assert n_b.var().item() == pytest.approx(expected, rel=0.03)
    assert abs(torch.corrcoef(torch.stack([n_a, n_b]))[0, 1].item()) < 0.02
    assert torch.equal(doubled.shot, NOISE.shot * 2) and torch.equal(doubled.read, NOISE.read * 2)
    assert torch.equal(doubled.correlation, NOISE.correlation)


def test_split_is_seeded():
    signal = torch.full((64, 64), 0.2)
    first = vr.split(signal, grey(signal), NOISE, seed=3)
    again = vr.split(signal, grey(signal), NOISE, seed=3)
    other = vr.split(signal, grey(signal), NOISE, seed=4)
    assert torch.equal(first[0], again[0]) and not torch.equal(first[0], other[0])


def test_fuse_twofold_null_is_standard_normal():
    """Proposals made of y_a's noise alone verify against y_b at Normal(0, 1); unsplit, the same
    proposals made of y's noise pass as evidence."""
    split_t, plain_t = [], []
    for seed in range(4):
        f = frame(torch.full((256, 256), 0.2), 31, seed)
        truth = grey(f.reference[0])
        guess = lambda y, truth=truth: truth + 3 * vr.highpass(denoised(y), 1.0)
        y_a, y_b, _ = f.halves[0]
        fused = vr.fuse_twofold(f.halves[0], truth, (truth, guess(y_a)[None]), (truth, guess(y_b)[None]))
        split_t.append(fused["windows_t"].flatten())
        plain_t.append(vr.fuse(f.y[0], truth, guess(f.y[0])[None], NOISE)["windows_t"].flatten())
    t, plain = torch.cat(split_t), torch.cat(plain_t)
    assert abs(t.mean().item()) < 0.25
    assert 0.7 < t.std().item() < 1.3
    assert (t > vr.TAU).float().mean().item() <= 0.02
    assert (plain > vr.TAU).float().mean().item() > 0.5


def test_fuse_twofold_levels_sit_on_the_whole_frame():
    f = frame(woven(128, 128, 5), 18, 6)
    same = lambda x: (x, x[None])
    fused = vr.fuse_twofold(f.halves[0], f.x0[0], same(f.x0_a[0]), same(f.x0_b[0]))
    assert set(fused["levels"]) == {"precise", "natural", "natural+", "creative"}
    for level in fused["levels"].values():
        assert torch.allclose(level, f.x0[0], atol=1e-5)
    assert len(fused["folds"]) == 2 and fused["t"].shape == (128, 128)


def test_noise_acf_whitened_planes_are_null_on_white_noise():
    signal = torch.full((256, 256), 0.2)
    y = signal + vr.correlated_noise(signal, NOISE, generator(8))
    u = noise_acf.whitened(y, grey(signal), NOISE)
    assert u.std().item() == pytest.approx(1, abs=0.03)
    stack = noise_acf.planes(u)[..., 40:-40, 40:-40]
    assert stack.shape[0] == 2 * (len(noise_acf.LAGS) + 1)
    assert stack.mean((-1, -2)).abs().max().item() < 1.5
    per = len(noise_acf.LAGS) + 1
    assert 0.6 < stack[:per].std((-1, -2)).median().item() < 1.4


def cooked(seed, size=384, lean=0.3):
    """White noise with a camera's lean onto its right-hand neighbour, unit variance."""
    white = torch.randn(size, size + 1, generator=generator(seed), dtype=torch.float64)
    return (white[:, 1:] + lean * white[:, :-1]) / (1 + lean**2) ** 0.5


def test_noise_acf_fit_takes_the_camera_out():
    lean = 0.3
    camera = noise_acf.fit([noise_acf.products(cooked(s)) for s in (0, 1)])
    right = noise_acf.LAGS.index((0, 1))
    assert camera[right] == pytest.approx(lean / (1 + lean**2), abs=0.01)
    assert abs(camera[noise_acf.LAGS.index((0, 3))]) < 0.01
    held = cooked(2)
    read = lambda stack: stack[..., 64:-64, 64:-64]
    before = noise_acf.flatness(read(noise_acf.planes(held)))
    after = noise_acf.flatness(read(noise_acf.planes(held, camera)))
    for pool in after:
        assert before[pool]["worst_mean"] > 5
        assert after[pool]["worst_mean"] < 1.5
        assert abs(after[pool]["chi_z"]) <= 1.5


def test_camera_spectrum_is_the_acf_transformed():
    row = [0.0] * (len(noise_acf.LAGS) + 1)
    row[-1] = 0.08
    assert torch.allclose(se.camera_spectrum(row, 16, 0.5), torch.full((16, 16), 0.04, dtype=torch.float64))
    row[noise_acf.LAGS.index((0, 1))] = 0.1
    spectrum = se.camera_spectrum(row, 16, 1.0)
    assert spectrum.mean().item() == pytest.approx(0.08)
    assert spectrum[0, 0].item() == pytest.approx(0.28) and spectrum[0, 8].item() == pytest.approx(-0.12)


def test_arm_x_null_on_flats():
    rows = [r for seed in range(3) for r in se.arm_x(CHART, frame(torch.full((256, 256), 0.2), 31, 10 + seed), vr.TAU)]
    assert [r["cut"] for r in rows] == ["grey wall 2"] * 3
    assert max(r["split_over"] for r in rows) <= 0.02


def test_arm_t_keeps_true_cloth():
    rows = se.arm_t(CHART, frame(woven(256, 448, 20), 18, 21, sigma=2.0, kind="SYN"), vr.TAU)
    (row,) = rows
    assert row["cut"] == "autumn-leaf fabric"
    assert row["kept_x0"] < 0.6
    assert row["kept_natural"] >= 0.75
    assert row["over"] > 0.5


def test_arm_w_recovers_cloth_and_leaves_flats():
    (cloth,) = se.arm_w(CHART, frame(woven(256, 448, 30), 18, 31, sigma=2.0, kind="SYN"))
    assert cloth["kept_w"] >= cloth["kept_x0"] + 0.1
    assert cloth["fine_w"] > cloth["fine_x0"]
    (flat,) = se.arm_w(CHART, frame(torch.full((256, 256), 0.2), 31, 32, sigma=None, kind="SYN"))
    assert flat["fine_w"] < 0.25 * (cloth["fine_w"] - cloth["fine_x0"])


def test_texture_null_is_calibrated():
    mean, spread = se.texture_null(128, 32, 8, 5, 3, 0.1)
    totals = []
    for seed in range(10, 14):
        u = torch.randn(1, 128, 128, dtype=torch.float64, generator=generator(seed))
        totals.append(se._excess(u, torch.zeros(()), 32, 8, 5, 3, 0.1)[1])
    z = (torch.stack(totals) - mean) / spread
    assert spread > 0 and abs(z.mean().item()) < 1 and z.std().item() < 2


def test_arm_s_texture_is_shaped_by_evidence():
    flat = frame(torch.full((256, 256), 0.2), 31, 40, sigma=None)
    g_flat, _ = se.texture_twofold(flat, 0, generator(41), **se.TEXTURE)
    cloth = frame(woven(256, 256, 42), 18, 43, sigma=2.0)
    g, z = se.texture_twofold(cloth, 0, generator(44), **se.TEXTURE)
    assert g_flat.abs().mean() < 0.05 * g.abs().mean()
    assert z.median().item() > se.TEXTURE["high"]
    assert g.abs().mean().item() > 1e-3
    assert vr.highpass(g, 1.0).square().mean() > 0.3 * g.square().mean()


def test_arm_s_amplitude_fits_and_lifts_cloth_texture():
    cloth = frame(woven(256, 448, 50), 18, 51, sigma=2.0, kind="SYN")
    strength, tiles = se.amplitude(CHART, frame(woven(256, 448, 52), 18, 53, sigma=2.0, kind="SYN"))
    assert strength in se.STRENGTHS and tiles > 0
    (row,) = se.arm_s(CHART, cloth, strength, lambda a, b: (a - b).abs().mean())
    assert abs(row["fine_s"] - row["fine_clean"]) < abs(row["fine_x0"] - row["fine_clean"])
