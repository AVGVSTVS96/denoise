import torch
import pytest
import physics
import quality
import accelerator
import train_raw


@pytest.mark.parametrize("checkpoint", ["r24-burst-v2", "r21-reader"])
def test_physics_identity_and_backward(checkpoint):
    path = train_raw.MODELS / checkpoint / "joint.pth"
    if not path.exists():
        pytest.skip("local pretrained weights unavailable")
    state = torch.load(path, map_location="cpu")
    base = train_raw.shaped(state)
    base.load_state_dict(state)
    model = train_raw.network(joint=True, physics_cond=True)
    state.pop("more.weight", None)
    model.load_state_dict(state | {"physics.weight": torch.zeros_like(model.physics.weight)})
    x = torch.randn(2, 64, 64) * 0.02 + 0.1
    expected = base(train_raw.fed(base, x)).detach()
    actual = model(train_raw.fed(model, x))
    assert torch.equal(expected, actual)
    picture = train_raw.made(model, actual)
    terms = {
        "native": train_raw.loss_of(train_raw.bench_raw.mosaiced(picture), x),
        "rgb": train_raw.picture_loss(picture, x[:, None].expand(-1, 3, -1, -1)),
    }
    diagnostics = train_raw.term_gradients(terms, model)
    assert all(row["ending_norm"] > 0 and row["decoder0_conv1_norm"] > 0 for row in diagnostics.values())
    sum(terms.values()).backward()
    assert model.physics.weight.grad.isfinite().all() and model.physics.weight.grad.norm() > 0


def test_physics_metadata():
    p = torch.ones(2, 4, 32, 32) * 0.25
    meta = torch.tensor([[0.0004] * 4 + [0] * 4 + [0.2, 0.1]] * 2)
    meta[1] = float("nan")
    maps = physics.maps(p, meta)
    assert maps.shape == (2, 7, 32, 32) and maps.isfinite().all()
    assert maps[0, :4].abs().max() < 1e-4 and maps[0, 6].min() == 1 and maps[1, 6].max() == 0


def test_accelerator_preserves_color_step():
    p = torch.zeros(1, 4, 32, 32)
    p[:, 0, :, 16:] = 0.8
    p[:, 1:3, 16:, :] = 0.5
    p.requires_grad_()
    cooked = accelerator.cook(
        p, torch.full_like(p, 0.003), torch.tensor([[1.6, 2.7]]), torch.tensor([[0.7, 0.7, 0.2, 0.2, 3.0, 0.3]])
    )
    assert torch.allclose(cooked, p, atol=0.001)
    cooked.mean().backward()
    assert p.grad.isfinite().all()


def test_psd_phase():
    x = torch.arange(64) * torch.pi / 2
    ref = (0.5 + 0.05 * x.sin()).expand(1, 3, 64, -1)
    mask = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    assert abs(quality.masked_psd(ref.roll(1, -1), ref, mask)[2] - 1) < 0.02
    assert quality.masked_psd(ref, ref, ~mask) == [None] * 3


def test_dists():
    ref = torch.rand(1, 3, 64, 64)
    model = quality.dists_model(ref.device)
    if model is None:
        pytest.skip("optional DISTS dependency unavailable")
    assert abs(model(ref, ref).item()) < 1e-5
    assert model(ref, torch.zeros_like(ref)).item() > 0.1


def test_builtin_dists_matches_reference():
    from dists_metric import Dists

    pytest.importorskip("DISTS_pytorch")
    ref = torch.rand(2, 3, 64, 64)
    dst = ref.roll(1, -1)
    with torch.no_grad():
        actual = Dists().eval()(ref, dst)
        expected = quality.dists_model(ref.device)(ref, dst)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


def test_exposure_mixture():
    torch.manual_seed(101)
    dim = train_raw.exposure_draw(10000, "cpu", True)
    assert 1 <= dim.min() and dim.max() <= 16
    assert 0.68 < (dim < 4).float().mean() < 0.72


def test_metadata_dropout_and_jitter():
    torch.manual_seed(8)
    p = torch.ones(256, 4, 16, 16) * 0.25
    profile = dict(shot=[0.0004] * 4, read=[0] * 4, beside=[0.2, 0.2], g1g2=0.1)
    metadata = physics.from_profile(profile, 1, "cpu").expand(len(p), -1)
    out = physics.maps(p, metadata, True)
    known = out[:, 6, 0, 0].bool()
    assert 0.15 < (~known).float().mean() < 0.35
    assert (out[known, :4].abs() * 4).max() < 0.251
    assert out[known, :4].std() > 0.01


def test_fit_noise_uses_flat_residuals():
    import numpy as np
    import fit_noise

    rng = np.random.default_rng(20)
    clean = np.full((704, 704), 0.2, np.float32)
    noise = rng.normal(0, 0.01, (4, 352, 352)).astype(np.float32)
    noise[2] = 0.4 * noise[1] + (1 - 0.4**2) ** 0.5 * noise[2]
    noisy = clean.copy()
    for (y, x), part in zip(fit_noise.SITES, noise):
        noisy[y::2, x::2] += part
    row = fit_noise.together(clean, noisy, [1] * 4)
    assert abs(row["g1g2"] - 0.4) < 0.02
    assert all(2.9 < k < 3.1 for k in row["kurtosis_flat"])
    assert all(0.95 < k < 1.05 for k in row["hi_lo_psd"])


def test_checkpoint_inference_wrapper_identity():
    path = train_raw.MODELS / "r24-burst-v2" / "joint.pth"
    if not path.exists():
        pytest.skip("local pretrained weights unavailable")
    state = torch.load(path, map_location="cpu")
    base = train_raw.as_trained(train_raw.shaped(state), path)
    base.load_state_dict(state)
    state.pop("more.weight")
    state["physics.weight"] = torch.zeros(32, 7, 1, 1)
    model = train_raw.as_trained(train_raw.shaped(state), path)
    model.load_state_dict(state)
    x = torch.rand(1, 128, 128) * 0.2
    with torch.no_grad():
        expected = base(train_raw.fed(base, x))
        actual = model(train_raw.fed(model, x))
    assert expected.isfinite().all() and torch.equal(expected, actual)


def test_sensor_response_batched_gradients_and_edges():
    p = torch.tensor([[0.7, 0.6, 0.25, 0.2, 3, 0.4, 1.6, 1.2, 1.4, 1.0, 1.0, 0.7]])
    scene = torch.full((2, 4, 32, 32), 0.1)
    scene[:, :, 16:, :] = 0.9
    scene.requires_grad_()
    std = torch.full_like(scene, 0.01)
    result = accelerator.sensor_response(scene, torch.zeros_like(scene), std, torch.ones(2, 2), p.expand(2, -1))
    # At the step itself every CFA channel must retain 99% of the original contrast.
    assert (result[:, :, 16] - result[:, :, 15]).amin() >= 0.99 * 0.8
    assert (result - scene).abs().amax() < 0.01 * 0.8
    result.mean().backward()
    assert scene.grad.isfinite().all()


def test_profile_gain_and_legacy_row():
    data = dict(shot=[0.01] * 4, read=[0.02] * 4, beside=[0.1, 0.2])
    metadata = physics.from_profile(data, 2, "cpu")
    torch.testing.assert_close(metadata[0, :4], torch.full((4,), 0.02))
    torch.testing.assert_close(metadata[0, 4:8], torch.full((4,), 0.04**2))
    maps = physics.maps(torch.rand(2, 4, 16, 16), metadata)
    assert maps.isfinite().all() and maps[:, 6].max() == 0


def test_calibrated_training_draw():
    import json
    from pathlib import Path

    trajectory = json.loads(Path(accelerator.__file__).with_name("accelerator.json").read_text())
    assert {r["camera"] for r in trajectory} == {"ricoh-gr-iii", "pentax-k-70", "pentax-k-3"}
    assert len({(r["camera"], r["iso"]) for r in trajectory}) == len(trajectory) == 17
    selected = [trajectory[0], trajectory[-1]]
    row = train_raw.table([r["noise"] for r in selected], device="cpu")
    params = torch.tensor([r["parameters"] for r in selected])
    wb = torch.tensor([r["wb"] for r in selected])
    scene = torch.rand(2, 64, 64) * 0.2
    obs = accelerator.sample(scene, row, wb, params, lambda x, r: train_raw.made_up_noise(x, r, False, True, None))
    metadata = torch.cat([row["shot"], row["read"].square(), torch.tensor([r["cooking"] for r in selected])], 1)
    cond = physics.maps(train_raw.pack(obs), metadata, True)
    assert cond.isfinite().all() and obs.shape == scene.shape and not torch.equal(obs, scene)
