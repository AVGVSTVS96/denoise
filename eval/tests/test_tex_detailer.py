import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
from onnxconverter_common.float16 import convert_float_to_float16

import train_raw
import verify_raw as vr
from dists_metric import Dists
from tex_detailer import LAGS, TexDetailerV2, evidence_gate, features, framed, pooled_acf, white_null
from train_stage2 import WEIGHTS, fine_discriminator, head_norms, killed, losses, snapshot, white_check


def test_zero_dc_and_shift_equivariance():
    torch.manual_seed(10)
    net = TexDetailerV2()
    count = sum(p.numel() for p in net.parameters())
    assert count == 1635328 and count * 2 <= 5_000_000
    x = torch.rand(1, 3, 32, 48)
    p = torch.randn(1, 102, 16, 24)
    output, gate = net.forward_with_gate(p, x, 1)
    assert torch.equal(x, output) and torch.equal(x, net(p, x, 1))
    assert torch.equal(gate, evidence_gate(p)[1]) and not gate.requires_grad
    with torch.no_grad():
        net.fine_head[-1].weight.normal_()
        fresh_noise = torch.cat((p[:, :98], torch.randn_like(p[:, 98:])), 1)
        _, gate = net.forward_with_gate(p, x, 1)
        assert gate.std() > 0
        assert torch.equal(gate, net.forward_with_gate(fresh_noise, x, 1)[1])
    assert torch.equal(x, net(p, x, 0))
    out = net(p, x, 1)
    torch.testing.assert_close(out[:, 1:] * x[:, :1], x[:, 1:] * out[:, :1])
    assert (F.avg_pool2d(out - x, 4).abs() > 1e-4).any()
    # Hold the packed conditioning fixed to isolate single-sensor-pixel translations of the head.
    with torch.no_grad():
        # Give the decoder spatially uniform features so translating z moves the full head input.
        net.intro.weight.zero_()
        net.intro.bias.zero_()
        for down in net.downs:
            down.weight.zero_()
            down.bias.zero_()
        p[:, 58:98] = 4
        p[:, 57] = 0
        base = torch.ones_like(x)
        z = F.pixel_shuffle(p[:, 98:], 2)
        out = net(p, base, 1).roll((1, 1), (-2, -1))
        p[:, 98:] = F.pixel_unshuffle(z.roll((1, 1), (-2, -1)), 2)
        shifted = net(p, base, 1)
        torch.testing.assert_close(out[..., 9:-9, 9:-9], shifted[..., 9:-9, 9:-9])
        assert shifted.std() > 0.01
        hook = net.fine_head.register_forward_hook(lambda _, args, value: torch.full_like(value, 0.31))
        assert torch.equal(net(p, base, 1), base)
        hook.remove()


def test_export(tmp_path):
    torch.manual_seed(123)
    model = TexDetailerV2().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(s in name for s in ("beta", "gamma", "fine_head", "scales")):
                param.uniform_(-0.2, 0.2)
    args = torch.randn(1, 102, 32, 48), torch.rand(1, 3, 64, 96), torch.tensor(0.8)
    args[0][:, 58:98, :, 24:] *= 2  # Exercise both closed and open gates in the export.
    path = tmp_path / "detail.onnx"
    torch.onnx.export(model, args, path, opset_version=17, dynamo=False, input_names=["planes", "base", "alpha"])
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert graph.opset_import[0].version == 17
    assert any(n.op_type == "AveragePool" for n in graph.graph.node)
    for node in graph.graph.node:
        assert node.op_type != "GlobalAveragePool"
        if node.op_type == "ReduceMean":
            assert next(a.ints for a in node.attribute if a.name == "axes") == [1]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = runtime.run(None, dict(zip(["planes", "base", "alpha"], (x.numpy() for x in args))))[0]
    err = np.abs(actual - model(*args).detach().numpy()).max()
    print(f"opset17 fp32 max abs error {err:.9g}")
    assert err < 1e-5
    fp16 = tmp_path / "detail-fp16.onnx"
    converted = convert_float_to_float16(graph)
    onnx.save(converted, fp16)
    assert fp16.stat().st_size <= 4_000_000
    half = ort.InferenceSession(str(fp16), options, providers=["CPUExecutionProvider"])
    feeds = {info.name: x.half().numpy() for info, x in zip(half.get_inputs(), args, strict=True)}
    actual = half.run(None, feeds)[0]
    reference = runtime.run(None, {k: v.astype(np.float32) for k, v in feeds.items()})[0]
    err = np.max(np.abs(actual - reference))
    print(f"fp16 {fp16.stat().st_size} bytes, max abs error {err:.9g}")
    assert err < 0.002
    feeds["alpha"] = np.array(0, dtype=np.float16)
    assert np.array_equal(half.run(None, feeds)[0], feeds["base"])


def test_training(tmp_path):
    torch.manual_seed(41)
    model = TexDetailerV2()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002)
    metric = Dists(offline=True).requires_grad_(False).eval()
    truth = torch.full((1, 3, 96, 96), 0.25)
    truth[:, :, :, 48:] += torch.randn(1, 1, 96, 48) * 0.015
    base = torch.full_like(truth, 0.25)
    camera = vr.Noise.from_row({"shot": 0.001, "read": 0.002})
    noisy = vr.mosaic(truth) + torch.randn(1, 96, 96) * 0.014
    planes = features(
        base, noisy, [camera], [white_null(base)], torch.randn(1, 4, 48, 48), base.new_ones(1, 1, 1, 1), jitter=True
    )
    assert planes.shape == (1, 102, 48, 48) and len(LAGS) == len(set(LAGS)) == 41
    flat = torch.zeros_like(truth[:, :1])
    flat[..., :48] = 1
    critic = fine_discriminator()
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=2e-4, betas=(0.0, 0.9))
    diluted = []
    metric.register_forward_hook(lambda _, args, value: diluted.append(value.detach().mean()))
    for step in (1, 200):
        output, gate = model.forward_with_gate(planes, base, 1.0)
        terms, stats = losses(
            output,
            base,
            truth,
            noisy,
            None,
            metric,
            gate_packed=gate,
            flat=flat,
            critic=critic,
            critic_optimizer=critic_opt,
            step=step,
        )
        weights = WEIGHTS
        assert stats["critic_loss"] > 0
        coverage = stats["texture_open_sum"] / stats["cells"]
        torch.testing.assert_close(terms["dists"], diluted[-1] / coverage.clamp_min(0.02))
        if step == 1:
            assert terms["gan"] == 0
        else:
            norms = head_norms(terms, model)
            assert norms["gan"] > 0
            assert all(np.isfinite(list(norms.values())))
        opt.zero_grad()
        sum(weights[k] * v for k, v in terms.items()).backward()
        opt.step()
    assert not torch.equal(model(planes, base, 1.0), base)
    path = tmp_path / "ema.pth"
    snapshot(path, model, 200, weights, critic)
    state = torch.load(path, weights_only=True)
    fine_discriminator().load_state_dict(state["critic"])
    other = TexDetailerV2()
    other.load_state_dict(state["model"])
    assert torch.equal(other(planes, base, 1.0), model(planes, base, 1.0))
    print(f"fp32 snapshot {path.stat().st_size} bytes")
    assert torch.equal(other(planes, base, 0.0), base)


def test_gates():
    rows = {
        f"{iso}/{name}": {"gate_mean": 0.03, "out": 0.2, "base": 0.19}
        for name in train_raw.FLAT_CUTS
        for iso in (12800, 25600)
    }
    rows.update({"12800/fabric": {"gate_mean": 0.8, "out": 1.3}, "12800/burlap": {"out": 2.4}})
    m = {"silent_rms": 0.05, "flat_gate": 0.05, "flat_rms": 0.02, "rho": -0.02, "energy_ratio": 0.6}
    assert not any(killed(i, m, rows) for i in (1000, 2000, 3000, 4000))
    assert killed(1000, m | {"rho": 0.025}, rows)
    assert killed(3000, m | {"rho": -0.021}, rows)
    rows["25600/dark_card"]["out"] = 0.215
    assert killed(3000, m, rows) and not killed(4000, m, rows)


def test_p1():
    result = white_check()
    assert result["pass"], result


@pytest.mark.parametrize("kind", ["table", "accelerator", "bank"])
def test_profile_calibration_cpu(kind):
    import accelerator
    from stage2_data import CrispCrops

    torch.manual_seed(7)
    data = CrispCrops.__new__(CrispCrops)
    data.trajectory = json.loads(Path(accelerator.__file__).with_suffix(".json").read_text())[:1]
    noise = data.trajectory[0]["noise"]
    data.levels = train_raw.table([noise], mixing=True, device="cpu")
    data.accel = train_raw.table([noise], device="cpu")
    data.null_cache = {}
    data.bank = [torch.randn(1, 512, 512)]
    row = data.levels if kind == "table" else data.accel
    row = row | {"iso": torch.tensor([0])}
    camera, null = data.calibration(kind, 0, row)
    assert null[0].shape == null[1].shape == (80,) and (null[1] > 0).all()
    assert torch.isfinite(null[0]).all() and torch.isfinite(camera.correlation).all()
    assert data.calibration(kind, 0, row)[1] is null


@pytest.mark.parametrize(("kind", "seed"), [("accelerator", 1), ("table", 0)])
def test_scene_null(kind, seed):
    import random

    import accelerator
    from stage2_data import CrispCrops

    torch.manual_seed(17)
    data = CrispCrops.__new__(CrispCrops)
    data.rng = random.Random(seed)
    data.scene_null = True
    data.trajectory = json.loads(Path(accelerator.__file__).with_suffix(".json").read_text())[:1]
    rows = [data.trajectory[0]["noise"]]
    data.accel = train_raw.table(rows, device="cpu")
    data.levels = train_raw.table(rows, mixing=True, device="cpu")
    data.follow = lambda row: torch.zeros(1)
    data.null_cache = {}
    _, _, camera, null = data.example(torch.rand(1, 3, 192, 192) * 0.2)
    corr, nominal_null = data.null_cache[(kind, 0)]
    assert camera.correlation is corr
    assert all(t.shape == (80,) and t.isfinite().all() for t in null)
    assert not torch.equal(nominal_null[0], null[0])


def test_white_acf_and_jitter():
    torch.manual_seed(8)
    raw = torch.randn(1, 128, 128)
    mean, spread = white_null(raw)
    still = framed(torch.ones_like(raw))
    a, b = [pooled_acf(raw / level, still) for level in (0.9, 1.1)]
    for (rho_a, _, _), (rho_b, _, _) in zip(a, b, strict=True):
        torch.testing.assert_close(rho_a, rho_b)
    base = torch.ones(1, 3, 96, 96) * 0.15
    mosaic = vr.mosaic(base) + 0.01 * raw[:1, :96, :96]
    noise = vr.Noise.from_row({"shot": 0.0, "read": 0.01})
    z = torch.randn(1, 4, 48, 48)
    a, b = [
        features(base, mosaic, [noise], [(mean, spread)], z, base.new_ones(1, 1, 1, 1), jitter=j) for j in (False, True)
    ]
    assert torch.equal(a[:, :12], b[:, :12]) and torch.equal(a[:, -4:], b[:, -4:])
    assert not torch.equal(a[:, 16], b[:, 16])

    torch.testing.assert_close(evidence_gate(a)[0], evidence_gate(b)[0], atol=1e-5, rtol=1e-5)


def test_periodic_gate():
    torch.manual_seed(51)
    base = torch.full((1, 3, 128, 128), 0.25)
    camera = vr.Noise.from_row({"shot": 0.0, "read": 0.01})
    noisy = vr.mosaic(base) + 0.01 * torch.randn(1, 128, 128)
    z = torch.randn(1, 4, 64, 64)

    def gate(mosaic):
        p = features(base, mosaic, [camera], [white_null(base)], z, base.new_ones(1, 1, 1, 1))
        return evidence_gate(p.requires_grad_())[1]

    flat = gate(noisy)
    assert not flat.requires_grad and flat.mean() < 0.03
    assert gate(noisy + 0.014 * torch.cos(torch.arange(128) * 1.5)).mean() > 0.8
    assert gate(vr.mosaic(base)).max() == 0


def test_direct_border_acf():
    torch.manual_seed(41)
    u = torch.randn(1, 96, 128, dtype=torch.float64)
    still = framed(torch.ones_like(u))
    still[:, 48:54] = 0
    rho, var, mass = pooled_acf(u, still)[1]
    y, x = torch.meshgrid(torch.arange(96), torch.arange(128), indexing="ij")
    norm = torch.exp(-(torch.arange(-60, 62, dtype=u.dtype) - 0.5).square() / 800).sum()
    for row, col in [(0, 0), (11, 39), (47, 63)]:
        dy, dx = y - 2 * row, x - 2 * col
        kernel = torch.exp(-((dy - 0.5).double().square() + (dx - 0.5).double().square()) / 800) / norm.square()
        kernel *= (dy >= -60) & (dy <= 61) & (dx >= -60) & (dx <= 61)
        v = u * still
        c0 = (kernel * v.square()).sum()
        m = (kernel * still).sum()
        torch.testing.assert_close(mass[0, 0, row, col], m)
        torch.testing.assert_close(var[0, 0, row, col], c0 / m)
        for i, lag in enumerate(LAGS[1:]):
            expected = (kernel * v * v.roll(lag, (-2, -1))).sum() / c0.clamp_min(0.25 * m + 1e-3)
            torch.testing.assert_close(rho[0, i, row, col], expected)


@pytest.mark.parametrize("failing", ["live", "average"])
def test_check_models(tmp_path, monkeypatch, failing):
    import train_stage2 as train

    class Candidate:
        def forward_with_gate(self, planes, x0, alpha):
            return x0, planes

    live, average = Candidate(), Candidate()
    rows = {
        f"{iso}/{key}": {"out": 0, "base": 0, "gate_mean": 0} for key in train_raw.FLAT_CUTS for iso in (12800, 25600)
    }

    def chart_stub(base, candidate):
        row = rows.copy()
        if candidate is (live if failing == "live" else average):
            row["25600/dark_card"] = {"out": 0.021, "base": 0, "gate_mean": 0}
        return row

    monkeypatch.setattr(train, "chart", chart_stub)
    monkeypatch.setattr(train, "batch", lambda *args: [None] * 7)
    calls = []

    def loss_stub(*args, **kwargs):
        calls.append(1)
        return {}, {"test": 1}

    monkeypatch.setattr(train, "losses", loss_stub)
    monkeypatch.setattr(train, "summarize", lambda s: {"flat_rms": 0, "silent_rms": 0, "rho": 0})
    log = tmp_path / "checks.jsonl"
    assert train.check_models(log, 2000, live, average, None, None, 2, None)
    assert len(calls) == 16
    checks = [json.loads(line) for line in log.read_text().splitlines()]
    assert {r["model"]: r["killed"] for r in checks} == {name: name == failing for name in ("live", "average")}


def test_crop_flat_mask_and_tuple(monkeypatch):
    import random
    from types import SimpleNamespace

    from stage2_data import CrispCrops

    data = CrispCrops.__new__(CrispCrops)
    data.rng = random.Random(1)
    data.device = "cpu"
    data.pages = None
    frames = torch.randn(8, 1, 192, 192)
    data.big = SimpleNamespace(batch=lambda n, device: (frames,))
    def fake_lettered(truth, pages):
        mask = torch.zeros_like(truth[:, :1])
        mask[..., :16, :16] = 1.0
        return truth, mask, None

    monkeypatch.setattr(train_raw, "lettered", fake_lettered)
    data.example = lambda rgb, kind, cap=None: (vr.mosaic(rgb), vr.mosaic(rgb), None, None)
    truth, noisy, latent, ink, cameras, nulls, flat = data.draw(8)
    assert truth.shape[:2] == (8, 3)
    assert flat.shape == truth[:, :1].shape and noisy.shape == latent.shape == flat[:, 0].shape
    assert len(cameras) == len(nulls) == 8
    assert (ink.amax((-3, -2, -1)) > 0).sum().item() in (4, 5)
    bounds = flat.flatten(1)
    assert (bounds.min(1).values == 1).any() and (bounds.max(1).values == 0).any()
    assert ((bounds > 0) & (bounds < 1)).any()


def test_real_chart_preflight():
    import os

    from stage2_chart import chart
    from train_stage2 import chart_pass

    path = os.environ.get("TEXDETAILER_BASE")
    if not path or not torch.cuda.is_available():
        pytest.skip("real-chart integration requires CUDA and TEXDETAILER_BASE")
    rows = chart(train_raw.trained(Path(path), "cuda"))
    assert len(rows) == 14 and chart_pass(rows), rows
