import json
import os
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
from stage2_chart import chart
from tex_detailer import LAGS, TexDetailerV2, features, haar_idwt_ll0, white_null
from train_stage2 import BUDGET, START, calibrate, head_norms, killed, losses, snapshot


def test_haar_and_output():
    torch.manual_seed(10)
    net = TexDetailerV2()
    count = sum(p.numel() for p in net.parameters())
    assert count == 1631751 and count * 2 <= 5_000_000
    x = torch.rand(1, 3, 32, 48)
    p = torch.randn(1, 102, 16, 24)
    output, gate = net.forward_with_gate(p, x, 1)
    assert torch.equal(x, output) and torch.equal(x, net(p, x, 1))
    torch.testing.assert_close(gate, torch.full_like(gate, -3).sigmoid())
    with torch.no_grad():
        for head in net.heads:
            head.weight.normal_()
        net.gate_logit.weight.normal_()
        fresh_noise = torch.cat((p[:, :98], torch.randn_like(p[:, 98:])), 1)
        _, gate = net.forward_with_gate(p, x, 1)
        assert gate.std() > 0
        assert torch.equal(gate, net.forward_with_gate(fresh_noise, x, 1)[1])
    assert torch.equal(x, net(p, x, 0))
    out = net(p, x, 1)
    torch.testing.assert_close(out[:, 1:] * x[:, :1], x[:, 1:] * out[:, :1])
    assert (F.avg_pool2d(out - x, 4).abs() > 1e-4).any()
    coef = haar_idwt_ll0(torch.randn(1, 3, 16, 24), torch.randn(1, 3, 8, 12))
    assert F.avg_pool2d(coef, 4).abs().max() < 1e-6


def test_export(tmp_path):
    torch.manual_seed(123)
    model = TexDetailerV2().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(s in name for s in ("beta", "gamma", "heads", "scales", "gate_logit")):
                param.uniform_(-0.2, 0.2)
    args = torch.randn(1, 102, 32, 48), torch.rand(1, 3, 64, 96), torch.tensor(0.8)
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
    assert fp16.stat().st_size <= 5_000_000
    half = ort.InferenceSession(str(fp16), options, providers=["CPUExecutionProvider"])
    feeds = {info.name: x.half().numpy() for info, x in zip(half.get_inputs(), args, strict=True)}
    actual = half.run(None, feeds)[0]
    reference = runtime.run(None, {k: v.astype(np.float32) for k, v in feeds.items()})[0]
    err = np.max(np.abs(actual - reference))
    print(f"fp16 {fp16.stat().st_size} bytes, max abs error {err:.9g}")
    assert err < 0.002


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
    planes = features(base, noisy, [camera], [white_null(base)], torch.randn(1, 4, 48, 48), jitter=True)
    assert planes.shape == (1, 102, 48, 48) and len(LAGS) == len(set(LAGS)) == 41
    for step in (299, 300):
        output, gate = model.forward_with_gate(planes, base, 1.0)
        terms, _ = losses(output, base, truth, noisy, None, metric, gate_packed=gate)
        weights = START
        if step == 300:
            norms = head_norms(terms, model)
            weights = calibrate(norms)
            assert weights["gate_bce"] == START["gate_bce"]
            for k in BUDGET:
                assert weights[k] * norms[k] / norms["spectrum"] == pytest.approx(BUDGET[k])
        opt.zero_grad()
        sum(weights[k] * v for k, v in terms.items()).backward()
        opt.step()
    path = tmp_path / "ema.pth"
    snapshot(path, model, 300, weights)
    state = torch.load(path, weights_only=True)
    other = TexDetailerV2()
    other.load_state_dict(state["model"])
    assert torch.equal(other(planes, base, 1.0), model(planes, base, 1.0))
    print(f"fp32 snapshot {path.stat().st_size} bytes")
    assert torch.equal(other(planes, base, 0.0), base)


def test_gates():
    rows = {"12800/fabric": {"out": 1.3}, "12800/flat": {"out": 0.2, "base": 0.19}}
    m = {"silent_count": 10, "silent_rms": 0.05, "rho": -0.02, "energy_ratio": 0.6}
    assert not killed(1000, m, rows) and not killed(3000, m, rows)
    assert killed(1000, m | {"silent_rms": 0.051}, rows)
    assert killed(3000, m | {"rho": -0.021}, rows)


def test_real_chart_preflight():
    path = Path(os.environ.get("TEXDETAILER_BASE", train_raw.MODELS / "v2-s1-crisp" / "joint.pth"))
    if not path.exists():
        pytest.skip("v2-s1-crisp checkpoint unavailable")
    rows = chart(train_raw.trained(path, "cpu"))
    print("GR IIIx preflight", json.dumps(rows, sort_keys=True))
    assert len(rows) == 6 and all(
        v["rms_plane_mean"] <= 1.0 and v["p90_abs_plane_mean"] <= 1.25 for v in rows.values()
    ), rows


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
    assert null[0].shape == null[1].shape == (82,) and (null[1] > 0).all()
    assert torch.isfinite(null[0]).all() and torch.isfinite(camera.correlation).all()
    assert data.calibration(kind, 0, row)[1] is null


def test_white_acf_and_jitter():
    from tex_detailer import pooled_acf

    torch.manual_seed(8)
    raw = torch.randn(3, 256, 256)
    mean, spread = white_null(raw)
    z = (pooled_acf(raw) - mean[None, :, None, None]) / spread[None, :, None, None]
    assert z[..., 33:-33, 33:-33].mean((0, 2, 3)).abs().max() < 1.5
    base = torch.ones(1, 3, 96, 96) * 0.15
    mosaic = vr.mosaic(base) + 0.01 * raw[:1, :96, :96]
    noise = vr.Noise.from_row({"shot": 0.0, "read": 0.01})
    z = torch.randn(1, 4, 48, 48)
    a, b = [features(base, mosaic, [noise], [(mean, spread)], z, jitter=j) for j in (False, True)]
    assert torch.equal(a[:, :12], b[:, :12]) and torch.equal(a[:, -4:], b[:, -4:])
    assert not torch.equal(a[:, 16], b[:, 16])


def test_spatial_gate_training():
    torch.manual_seed(51)
    model = TexDetailerV2()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    base = torch.full((1, 3, 64, 128), 0.25)
    camera = vr.Noise.from_row({"shot": 0.0, "read": 0.01})
    for step in range(101):
        truth = base.clone()
        truth[..., 64:] += 0.014 * torch.cos(torch.arange(64) * 1.5 + torch.rand(()) * 6.28)
        noisy = vr.mosaic(truth) + 0.01 * torch.randn(1, 64, 128)
        z = torch.randn(1, 4, 32, 64)
        planes = features(base, noisy, [camera], [white_null(base)], z)
        output, gate = model.forward_with_gate(planes, base, 1.0)
        terms, metrics = losses(output, base, truth, noisy, None, None, gate_packed=gate)
        if step == 100:
            break
        optimizer.zero_grad(set_to_none=True)
        sum(START[k] * v for k, v in terms.items()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    flat, textured = [part.mean().item() for part in gate.chunk(2, dim=-1)]
    silent = metrics["silent_rms"].item()
    energy = metrics["energy_ratio"].item()
    print(
        f"100 steps: gate flat {flat:.5f}, texture {textured:.5f}, silent RMS {silent:.5f}, energy ratio {energy:.5f}"
    )
    assert flat < 0.15 and textured > 0.5
    assert silent < 0.03 and energy > 0.4
