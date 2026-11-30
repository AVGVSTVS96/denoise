import json

import pytest
import torch

import bench_raw
import quality
import train_raw
import verify_raw as v

LEVEL, SIDE = 0.1, 256
RICOH = (0.2287, 0.1658, 0.0587)


@pytest.fixture(scope="module")
def chart():
    torch.manual_seed(0)
    noise = v.Noise(torch.full((4,), 0.02**2 / LEVEL * 0.8), torch.full((4,), 0.02**2 * 0.2), v.correlation(RICOH))
    yy, xx = torch.meshgrid(*(torch.arange(SIDE, dtype=torch.float64),) * 2, indexing="ij")
    pattern = torch.sin(2 * torch.pi * (xx / 5.3 + yy / 17)) * torch.sin(2 * torch.pi * (yy / 4.7 - xx / 23))
    flat = torch.full((3, SIDE, SIDE), LEVEL, dtype=torch.float64)
    drawn = v.correlated_noise(v.mosaic(flat).float(), noise, torch.Generator().manual_seed(1)).double()
    fine = lambda x: x - v.blur(x, 1.0)
    weave = 0.48 * fine(drawn).std() / fine(pattern).std() * pattern
    return noise, flat, drawn, weave


def inner(x):
    return x[..., 16:-16, 16:-16]


def kept(result, truth):
    return v.kept(inner(result) * 3, inner(truth) * 3)


def test_flat_correlated_noise_rejects_weave(chart):
    noise, flat, drawn, weave = chart
    fused = v.fuse(v.mosaic(flat) + drawn, flat, (flat + weave)[None], noise)
    t = fused["windows_t"][2:-2, 2:-2]
    assert abs(t.mean()) < 0.2 and 0.85 < t.std() < 1.15
    assert (t > v.TAU).float().mean() < 0.02
    assert fused["coefficients"].mean() < 0.06
    added = fused["levels"]["natural"] - flat
    assert added.std() < 0.02 * drawn.std()
    assert torch.equal(fused["levels"]["natural+"], fused["levels"]["natural"])


def test_whitener_takes_the_cooked_colour_out(chart):
    noise, flat, drawn, _ = chart
    white = noise.whitener(v.pack(v.mosaic(flat)))(v.pack(drawn))
    together = torch.corrcoef(white.flatten(1))
    assert (together - torch.eye(4, dtype=together.dtype)).abs().max() < 0.02
    plain = noise.whitener(v.pack(v.mosaic(flat)), colour=False)(v.pack(drawn))
    assert torch.corrcoef(plain.flatten(1))[0, 1] > 0.2


def test_buried_weave_shifted_proposal_recovers_phase(chart):
    noise, flat, drawn, weave = chart
    truth, x0 = flat + weave, flat + 0.14 * weave
    proposal = (flat + v.shifted(weave, 0, 1))[None]
    fused = v.fuse(v.mosaic(truth) + drawn, x0, proposal, noise)
    t = fused["windows_t"][2:-2, 2:-2]
    assert t.mean() > 5 and (t > 4).float().mean() > 0.9
    lift = kept(fused["levels"]["natural"], truth) - kept(x0, truth)
    assert lift > 0.4
    shifts = fused["coefficients"][2:-2, 2:-2].mean((0, 1))
    assert shifts.argmax() == v.SHIFTS.index((0, -1))
    unshifted = v.fuse(v.mosaic(truth) + drawn, x0, proposal, noise, shifts=((0, 0),))
    assert kept(unshifted["levels"]["natural"], truth) - kept(x0, truth) < 0.1


def stroke_of(flat):
    stroke = torch.zeros(SIDE, SIDE, dtype=torch.float64)
    stroke[100:160, 120:126] = stroke[100:106, 100:150] = stroke[128:133, 120:145] = 1
    return -0.6 * LEVEL * v.blur(stroke, 0.7)


def test_hallucinated_letter_rejected(chart):
    noise, flat, drawn, _ = chart
    stroke = stroke_of(flat)
    fused = v.fuse(v.mosaic(flat) + drawn, flat, (flat + stroke)[None], noise)
    on = stroke.abs() > 0.01 * LEVEL
    assert fused["t"][on].abs().mean() < 1.5 and fused["gate"][on].max() < 0.5
    added = (fused["levels"]["natural"] - flat)[:, on]
    assert added.square().sum() < 0.02 * (3 * stroke[on].square().sum())
    assert fused["coefficients"].mean() < 0.01


def test_real_letter_blurred_out_is_restored(chart):
    noise, flat, drawn, _ = chart
    stroke = stroke_of(flat)
    letter = flat + stroke
    x0 = flat + v.blur(stroke, 3.0)
    fused = v.fuse(v.mosaic(letter) + drawn, x0, letter[None], noise)
    assert kept(fused["levels"]["natural"], letter) > kept(x0, letter) + 0.5


def test_dial_levels_nest(chart):
    noise, flat, drawn, weave = chart
    proposal = (flat + weave)[None]
    fused = v.fuse(v.mosaic(flat) + drawn, flat, proposal, noise)
    levels = fused["levels"]
    assert torch.equal(levels["precise"], flat.float())
    torch.testing.assert_close(levels["creative"], (flat + v.highpass(weave)).float())
    assert fused["t"].shape == flat.shape[-2:] and fused["t"].isfinite().all()


def test_noise_measured_from_twin(chart):
    noise = chart[0]
    ramp = torch.linspace(0.02, 0.3, SIDE).expand(SIDE, SIDE).contiguous()
    drawn = v.correlated_noise(ramp, noise, torch.Generator().manual_seed(2))
    found = v.Noise.measured((ramp + drawn)[None], ramp[None])
    torch.testing.assert_close(found.shot, noise.shot, rtol=0.1, atol=0)
    torch.testing.assert_close(found.read, noise.read, rtol=0.25, atol=0)
    torch.testing.assert_close(found.correlation, noise.correlation, atol=0.02, rtol=0)


def test_to_linear_inverts_development():
    torch.manual_seed(3)
    wb, matrix, exposure = torch.tensor([1.9, 1.0, 1.6]), torch.tensor(train_raw.TO_SRGB), 2.0
    camera = (0.02 + 0.2 * torch.rand(1, 1, 64, 64) + 0.01 * torch.rand(1, 3, 64, 64)) / wb.view(1, 3, 1, 1)
    shown = (torch.einsum("ij,kjhw->kihw", matrix, camera * wb.view(1, 3, 1, 1)) * exposure).clamp(0, 1) ** (
        1 / v.GAMMA
    )
    torch.testing.assert_close(v.to_linear(shown, wb, matrix, exposure), camera, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        v.to_linear(shown * 1.05 ** (1 / v.GAMMA), wb, matrix, exposure, camera[0]), camera, atol=2e-3, rtol=2e-2
    )


def test_local_mean_matches_brute_force_and_global():
    x = torch.randn(2, 3, 9, 14)
    local = train_raw.LocalMean(5)(x)
    padded = torch.nn.functional.pad(x, (2, 2, 2, 2), value=float("nan"))
    windows = padded.unfold(-2, 5, 1).unfold(-2, 5, 1)
    torch.testing.assert_close(local, windows.nanmean((-1, -2)))
    torch.testing.assert_close(train_raw.LocalMean(65)(x), x.mean((-1, -2), keepdim=True).expand_as(x))


def test_local_sca_huge_window_is_global():
    torch.manual_seed(4)
    plain = train_raw.network(joint=True, physics_cond=True).eval()
    for p in plain.parameters():
        p.data.normal_(0, 0.05)
    local = train_raw.localised(train_raw.network(joint=True, physics_cond=True), 1024).eval()
    local.load_state_dict(plain.state_dict())
    x = torch.rand(1, 64, 64) * 0.2
    with torch.no_grad():
        torch.testing.assert_close(local(train_raw.fed(local, x)), plain(train_raw.fed(plain, x)), atol=1e-5, rtol=1e-4)


def leak_terms(model, x, noisy):
    picture = train_raw.made(model, model(train_raw.fed(model, noisy)))
    penalty, rho, silent = train_raw.leak_penalty(bench_raw.mosaiced(picture), x, noisy)
    return {"native": train_raw.loss_of(bench_raw.mosaiced(picture), x), "leak": 0.2 * penalty}, rho, silent


def test_local_sca_and_leak_loss_train_save_load(tmp_path):
    torch.manual_seed(5)
    model = train_raw.localised(train_raw.network(joint=True, physics_cond=True), 33)
    for p in model.parameters():
        p.data.normal_(0, 0.02)
    x = torch.full((2, 64, 64), LEVEL)
    noisy = x + torch.randn_like(x) * 0.03
    terms, rho, silent = leak_terms(model, x, noisy)
    assert silent > 0.5 and rho.isfinite()
    found = train_raw.term_gradients(terms, model)
    assert found["leak"]["ending_norm"] > 0 and found["leak"]["decoder0_conv1_norm"] > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sum(terms.values()).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    torch.save(model.state_dict(), tmp_path / "joint.pth")
    (tmp_path / "run.json").write_text(json.dumps({"size": [448, 896], "local_sca": 33}))
    loaded = train_raw.as_trained(train_raw.shaped(torch.load(tmp_path / "joint.pth")), tmp_path / "joint.pth")
    loaded.load_state_dict(torch.load(tmp_path / "joint.pth"))
    assert all(
        isinstance(b.sca[0], train_raw.LocalMean) and b.sca[0].side == 33 for b in loaded.modules() if hasattr(b, "sca")
    )
    with torch.no_grad():
        model.eval(), loaded.eval()
        assert torch.equal(model(train_raw.fed(model, noisy)), loaded(train_raw.fed(loaded, noisy)))


@pytest.mark.parametrize("settings", [{"size": [448]}, {"size": [448], "local_sca": 0}])
def test_older_runs_keep_the_trained_mean(tmp_path, settings):
    (tmp_path / "run.json").write_text(json.dumps(settings))
    model = train_raw.as_trained(train_raw.network(joint=True), tmp_path / "joint.pth")
    assert all(isinstance(b.sca[0], train_raw.Mean) for b in model.modules() if hasattr(b, "sca"))


def test_leak_rho_reads_what_came_through():
    torch.manual_seed(6)
    clean = torch.full((2, 4, 64, 64), LEVEL)
    noisy = clean + torch.randn_like(clean) * 0.02
    for share in (0.0, 0.3, 1.0):
        rho, silent = quality.leak_rho(clean + share * (noisy - clean), clean, noisy)
        assert silent == 1 and abs(rho - share) < 1e-4
    rho, _ = quality.leak_rho(clean + torch.randn_like(clean) * 0.01, clean, noisy)
    assert abs(rho) < 0.03
    busy = clean + 0.05 * torch.randn_like(clean)
    assert quality.leak_rho(busy, busy, busy + noisy - clean)[1] == 0


def test_crop_swap_ratio():
    frame = torch.full((1, 3, 512, 512), 0.5) + torch.randn(1, 3, 512, 512) * 0.05
    local = lambda x: quality.blurred(x, 1.0)
    assert abs(quality.crop_swap_ratio(local, frame, (128, 128, 128)) - 1) < 1e-3
    tiled = lambda x: 0.5 + (x - 0.5) * (x.shape[-1] / 512)
    assert quality.crop_swap_ratio(tiled, frame, (128, 128, 128)) == pytest.approx(2, rel=1e-3)


def test_audit_on_the_chart(monkeypatch):
    if not (bench_raw.BENCH / "gr3x.npz").exists():
        pytest.skip("GR IIIx chart unavailable")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    clean_up = lambda mosaics, mean: bench_raw.bilinear(quality.blurred(mosaics[:, None], 2.0)[:, 0])
    found = train_raw.audit(clean_up, isos=(12800,))
    assert set(found) == {f"crop_swap_{name}_12800" for name in train_raw.FLAT_CUTS} | {"chart_leak_rho"}
    assert all(abs(found[f"crop_swap_{name}_12800"] - 1) < 0.02 for name in train_raw.FLAT_CUTS)
    assert 0 < found["chart_leak_rho"] < 0.5
