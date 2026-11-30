import copy
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F

import physics
import train_raw
import verify_raw as vr
from export_raw import STAGE1, STAGE2, Stage1, stage1, stage2
from tex_detailer import TexDetailerV2, calm, conditioning, evidence_gate, features, white_null


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(path, names, args):
    return session(path).run(None, {name: arg.numpy() for name, arg in zip(names, args, strict=True)})[0]


def standard_ops(path):
    """The graph's ops, all opset 17's own, and none reducing over a map's height or width."""
    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    assert graph.opset_import[0].version == 17
    assert {node.domain for node in graph.graph.node} <= {""}
    ranks = {info.name: len(info.type.tensor_type.shape.dim) for info in (*graph.graph.value_info, *graph.graph.input)}
    constants = {node.output[0]: node.attribute[0].t for node in graph.graph.node if node.op_type == "Constant"}
    for node in graph.graph.node:
        assert not node.op_type.startswith("Global"), node.name
        if node.op_type.startswith("Reduce"):
            attribute = [list(a.ints) for a in node.attribute if a.name == "axes"]
            axes = attribute[0] if attribute else onnx.numpy_helper.to_array(constants[node.input[1]]).tolist()
            rank = ranks[node.input[0]]
            assert axes and all(axis % rank < rank - 2 for axis in axes), node.name
    return sorted({node.op_type for node in graph.graph.node})


def test_local_mean_graph_runs_any_size(tmp_path):
    torch.manual_seed(1)
    local = train_raw.LocalMean(33)
    path = tmp_path / "local.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        axes = {"x": {2: "h", 3: "w"}}
        torch.onnx.export(
            local,
            (torch.randn(1, 3, 6, 10),),
            path,
            input_names=["x"],
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )
    assert standard_ops(path) == ["AveragePool"]
    for size in ((3, 5), (40, 70), (17, 90)):
        x = torch.randn(1, 3, *size)
        np.testing.assert_allclose(run(path, ["x"], [x]), local(x).numpy(), atol=1e-6)
    x = torch.randn(1, 3, 40, 70)
    padded = F.pad(x, (16, 16, 16, 16), value=float("nan"))
    torch.testing.assert_close(local(x), padded.unfold(-2, 33, 1).unfold(-2, 33, 1).nanmean((-1, -2)))


class Calm(torch.nn.Module):
    def forward(self, x0, gain):
        return calm(x0, gain)


def test_calm_graph_runs_any_size(tmp_path):
    torch.manual_seed(9)
    path = tmp_path / "calm.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Calm(),
            (torch.rand(1, 3, 32, 48), torch.ones(1, 1, 1, 1)),
            path,
            input_names=["x0", "gain"],
            dynamic_axes={"x0": {2: "h", 3: "w"}},
            opset_version=17,
            dynamo=False,
        )
    assert "Pad" in standard_ops(path)
    for size in ((64, 96), (80, 40)):
        x0 = torch.rand(1, 3, *size) * 0.05
        x0[..., size[0] // 2 :, :] += 0.3
        gain = torch.full((1, 1, 1, 1), 3.0)
        expected = calm(x0, gain)
        assert 0 < expected.mean() < 1
        assert np.array_equal(run(path, ["x0", "gain"], [x0, gain]), expected.numpy())


def zeroed(model):
    physicsless = copy.deepcopy(model)
    torch.nn.init.zeros_(physicsless.physics.weight)
    return physicsless


def check_stage1(model, tmp_path, side, mosaics, metadata, exact_tol, half_tol, label):
    """Both graphs against the training path on mosaics of other sizes than the trace's: the mapped one
    for each metadata, the zero one against the same network with its physics layer zeroed."""
    for mapped, net, cases in ((True, model, metadata), (False, zeroed(model), (None,))):
        fp32, fp16 = stage1(model, tmp_path / f"stage1-{mapped}", side=side, mapped=mapped)
        ops = standard_ops(fp16)
        for mosaic in mosaics:
            for meta in cases:
                with torch.no_grad():
                    expected = train_raw.made(net, net(train_raw.fed(net, mosaic, metadata=meta)))
                    planes = train_raw.pack(mosaic)
                    numbers, known = physics.settled(planes, meta)
                    args = (planes, numbers, known.float()) if mapped else (planes,)
                    torch.testing.assert_close(Stage1(model, mapped)(*args), expected, rtol=0, atol=0)
                expected = expected.numpy()
                exact, half = (run(path, STAGE1[: len(args)], args) for path in (fp32, fp16))
                exact_err, half_err = np.abs(exact - expected).max(), np.abs(half - expected).max()
                print(
                    f"{label} {'mapped' if mapped else 'zero'} {tuple(mosaic.shape[-2:])}: fp32 {exact_err:.3g}, "
                    f"fp16 {half_err:.3g} on a {np.abs(expected).max():.3g} peak, fp16 {fp16.stat().st_size} bytes"
                )
                assert exact_err < exact_tol and half_err < half_tol
    return ops


@pytest.fixture
def tiny_stage1(monkeypatch):
    import nafnet

    monkeypatch.setitem(nafnet.CONFIGS, "nafnet-sidd-w8", nafnet.NAFNetConfig(8, (1, 1, 1, 1), 1, (1, 1, 1, 1)))
    torch.manual_seed(2)
    model = train_raw.localised(train_raw.network(8, joint=True, physics_cond=True), 33).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    return model


def test_stage1_graph_is_the_training_path(tiny_stage1, tmp_path):
    torch.manual_seed(3)
    mosaics = [torch.rand(1, 64, 96) * 0.2, torch.rand(1, 96, 160) * 0.2]
    profiled = torch.tensor([[4e-4] * 4 + [2e-6] * 4 + [0.2, 0.1]])
    unprofiled = torch.tensor([[4e-4] * 4 + [2e-6] * 4 + [float("nan")] * 2])
    planes = train_raw.pack(mosaics[0])
    for metadata, known in ((profiled, True), (unprofiled, False), (None, False)):
        settled = physics.settled(planes, metadata)
        assert settled[1].item() == known
        assert torch.equal(physics.maps(planes, metadata), physics.mapped(planes, *settled))
    ops = check_stage1(tiny_stage1, tmp_path, 16, mosaics, (profiled, unprofiled, None), 1e-6, 1e-3, "tiny")
    print("stage 1 ops", ops)


def scene(seed, height, width):
    torch.manual_seed(seed)
    x0 = torch.rand(1, 3, height, width) * 0.1 + 0.1
    x0[..., : height // 3, :] = 0.25
    camera = vr.Noise.from_row({"shot": 1e-3, "read": 3e-3, "beside": [0.2, 0.1], "g1g2": 0.3})
    raw = vr.mosaic(x0) + camera.sigma(vr.pack(vr.mosaic(x0))).mean() * torch.randn(1, height, width)
    raw[:, height // 2 :] += 0.03 * torch.cos(torch.arange(width) * 1.5)
    null = (torch.randn(80) * 0.01, white_null(x0)[1] * (1 + 0.1 * torch.rand(80)))
    return x0, raw, camera, null, torch.randn(1, 4, height // 2, width // 2), torch.full((1, 1, 1, 1), 2.5)


def test_conditioning_is_features():
    x0, raw, camera, null, z, gain = scene(4, 96, 128)
    expected = features(x0, raw, [camera], [null], z, gain)
    args = camera.shot[None], camera.read[None], camera.root(x0)[None], null[0][None], null[1][None]
    actual = conditioning(x0, vr.pack(raw), *args, z, gain)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_stage2_graph_is_end_to_end(tmp_path):
    torch.manual_seed(5)
    detail = TexDetailerV2().eval()
    with torch.no_grad():
        for name, p in detail.named_parameters():
            if any(s in name for s in ("beta", "gamma", "fine_head", "scales")):
                p.uniform_(-0.2, 0.2)
    fp32, fp16 = stage2(detail, tmp_path / "stage2", side=32)
    ops = standard_ops(fp16)
    size = fp16.stat().st_size
    print("stage 2 ops", ops, f"fp16 {size} bytes, fp32 {fp32.stat().st_size} bytes")
    assert size <= 4_200_000
    assert {"Pad", "Conv", "MaxPool", "AveragePool", "Sigmoid", "Resize"} <= set(ops)
    for height, width in ((96, 128), (160, 72)):
        x0, raw, camera, null, z, gain = scene(6, height, width)
        with torch.no_grad():
            planes = features(x0, raw, [camera], [null], z, gain)
            gate = evidence_gate(planes, detail.evidence)[1]
        assert gate.max() > 0.5 and gate.min() < 0.05
        for alpha in (1.0, 0.4, 0.0):
            args = (
                x0,
                vr.pack(raw),
                camera.shot[None],
                camera.read[None],
                camera.root(x0)[None],
                null[0][None],
                null[1][None],
                gain[..., 0, 0],
                z,
                torch.tensor(alpha),
            )
            with torch.no_grad():
                expected = detail(planes, x0, alpha).numpy()
            exact, half = (run(path, STAGE2, args) for path in (fp32, fp16))
            exact_err, half_err = np.abs(exact - expected).max(), np.abs(half - expected).max()
            print(f"stage 2 {(height, width)} alpha {alpha}: fp32 {exact_err:.3g}, fp16 {half_err:.3g}")
            assert exact_err < 1e-5 and half_err < 2e-3
            if alpha == 0:
                assert np.array_equal(exact, x0.numpy()) and np.array_equal(half, x0.numpy())
            else:
                assert np.abs(exact - x0.numpy()).max() > 1e-3


def test_fresh_stage2_exports(tmp_path):
    x0, raw, camera, null, z, gain = scene(8, 64, 96)
    args = x0, vr.pack(raw), camera.shot[None], camera.read[None], camera.root(x0)[None], null[0][None], null[1][None]
    for path in stage2(TexDetailerV2(), tmp_path / "fresh", side=16):
        assert np.array_equal(run(path, STAGE2, (*args, gain[..., 0, 0], z, torch.tensor(1.0))), x0.numpy())


def test_v2_s1_crisp_exports(tmp_path):
    path = train_raw.MODELS / "v2-s1-crisp" / "joint.pth"
    if not path.exists():
        pytest.skip("v2-s1-crisp checkpoint unavailable")
    model = train_raw.trained(path, "cpu")
    assert hasattr(model, "physics") and isinstance(model.encoders[0][0].sca[0], train_raw.LocalMean)
    print(f"v2-s1-crisp physics weight norm {model.physics.weight.norm():.3g}")
    torch.manual_seed(7)
    mosaics = [torch.rand(1, 128, 192) * 0.1 + torch.randn(1, 128, 192) * 0.01, torch.rand(1, 96, 160) * 0.2]
    metadata = torch.tensor([[4e-4] * 4 + [2e-6] * 4 + [0.2, 0.1]])
    check_stage1(model, tmp_path, 32, mosaics, (metadata, None), 1e-6, 1e-3, "v2-s1-crisp")
