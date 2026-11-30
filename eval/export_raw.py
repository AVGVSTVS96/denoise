"""Turn the two stages into the opset-17 graphs WebGPU runs, fp32 and fp16, no custom ops.

    uv run export_raw.py stage1 data/models/raw/v2-s1-crisp/joint.pth OUT [--zero-physics]
    uv run export_raw.py stage2 data/models/stage2/RUN/ema.pth OUT

Stage 1 holds fed() and made() around a physics-conditioned joint network: packed RGGB planes
(1, 4, H/2, W/2) at the tile's gain in, the spread to twelve planes, physics.mapped()'s seven, NAFNet
with the run's LocalMean, camera RGB (1, 3, H, W) out. physics.settled()'s ten numbers and its known
flag are inputs, (1, 10) and (1, 1): its medians are no ONNX op, and with a camera's full profile they
are the profile at the tile's gain (physics.from_profile()) and known is 1. With --zero-physics the
network is given nothing for the maps, as if its physics layer were zero, and planes are the only input.

Stage 2 holds tex_detailer.conditioning() and TexDetailerV2 from Stage 1's picture, the same packed
planes, the camera's shot and read at the tile's gain (1, 4), its whitening root (1, 4, 4,
Noise.root()), its null's mean and spread (1, 80), the picture's gain (1, 1), four planes of unit
noise and the dial alpha. The gain is the tile's level against train_raw.LEVEL, clamped to 1 to 64,
a mean over the whole picture and so an input. The picture is linear in alpha, so one run at alpha 1
gives every setting of the dial.

Half precision runs only the network's blocks, downs, ups and heads, and of those leaves in fp32 the
layer norms and the attention's local means. Everything else stays fp32: the physics maps, calm(),
the residual's whitening and correlations, which the null standardises to differences fp16 cannot
hold, the evidence gate, and the Gaussian high-pass and dial that make the picture.
"""

import argparse
import json
import pathlib
import sys
import warnings

import onnx
import torch
import torch.nn.functional as F
from onnxconverter_common import float16

import physics
import train_raw
from tex_detailer import BELLS, EVIDENCE, TexDetailerV2, conditioning

OPSET = 17
STAGE1 = ("planes", "numbers", "known")
STAGE2 = ("picture", "planes", "shot", "read", "root", "mean", "std", "gain", "z", "alpha")
STATS = 40 * len(BELLS)


class Stage1(torch.nn.Module):
    def __init__(self, model, mapped=True):
        super().__init__()
        self.model = model
        self.mapped = mapped
        self.register_buffer("spread", torch.tensor(train_raw.SPREAD)[:, :, None, None])

    def forward(self, planes, numbers=None, known=None):
        spread = F.conv2d(planes, self.spread)
        maps = physics.mapped(planes, numbers, known) if self.mapped else torch.zeros_like(spread[:, :7])
        return F.pixel_shuffle(self.model(torch.cat([spread, maps], 1)), 2)


class Stage2(torch.nn.Module):
    def __init__(self, detail):
        super().__init__()
        self.detail = detail

    def forward(self, picture, planes, shot, read, root, mean, std, gain, z, alpha):
        gains = gain[..., None, None]
        return self.detail(conditioning(picture, planes, shot, read, root, mean, std, z, gains), picture, alpha)


def stage1_example(side, mapped=True):
    planes = torch.rand(1, 4, side, side) * 0.2
    if not mapped:
        return (planes,)
    numbers, known = physics.settled(planes)
    return planes, numbers, known.float()


def stage2_example(side):
    picture = torch.rand(1, 3, 2 * side, 2 * side) * 0.2 + 0.05
    planes = F.pixel_unshuffle(picture[:, 1:2], 2) + torch.randn(1, 4, side, side) * 0.01
    noise = torch.tensor([[1e-3] * 4]), torch.tensor([[1e-4] * 4])
    null = torch.zeros(1, STATS), torch.ones(1, STATS)
    z = torch.randn(1, 4, side, side)
    return picture, planes, *noise, torch.eye(4)[None], *null, torch.ones(1, 1), z, torch.tensor(1.0)


def islands(graph, body):
    """The nodes half precision leaves in fp32: all but those inside the body's submodules, and of
    those the layer norms and the attention's local means."""

    def kept(node):
        inner = node.name.removeprefix(f"/{body}/")
        norm = "/norm1/" in node.name or "/norm2/" in node.name
        local = node.op_type == "AveragePool" and "/sca/" in node.name
        return inner == node.name or "/" not in inner or norm or local

    return {node.name for node in graph.graph.node if kept(node)}


def unshared(graph, kept):
    """The exporter merges equal weights, zeros most of all, into one initializer, which fp16 cannot
    give both a kept node and a halved one: the kept nodes get their own copy."""
    weights = {tensor.name: tensor for tensor in graph.graph.initializer}
    halved = {name for node in graph.graph.node if node.name not in kept for name in node.input}
    for node in graph.graph.node:
        for i, name in enumerate(node.input):
            if node.name in kept and name in weights and name in halved:
                own = f"{name}_fp32"
                if own not in weights:
                    weights[own] = onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(weights[name]), own)
                    graph.graph.initializer.append(weights[own])
                node.input[i] = own
    return graph


def float_outputs(half):
    """convert_float_to_float16 casts what a kept node gives the graph's output to fp16 even when
    keep_io_types holds the output fp32: the kept node writes the output itself."""
    for output in half.graph.output:
        tensor = output.type.tensor_type
        cast = next(node for node in half.graph.node if output.name in node.output)
        if cast.op_type != "Cast" or tensor.elem_type != onnx.TensorProto.FLOAT16:
            continue
        producer = next(node for node in half.graph.node if cast.input[0] in node.output)
        producer.output[list(producer.output).index(cast.input[0])] = output.name
        half.graph.node.remove(cast)
        stale = [info for info in half.graph.value_info if info.name == cast.input[0]]
        for info in stale:
            half.graph.value_info.remove(info)
        tensor.elem_type = onnx.TensorProto.FLOAT
    return half


def exported(stage, args, inputs, axes, body, stem, props=None):
    """stem-fp32.onnx and stem-fp16.onnx of stage, traced on args, with the inputs' named axes free."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fp32, fp16 = (stem.with_name(f"{stem.name}-{precision}.onnx") for precision in ("fp32", "fp16"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            stage.eval(),
            args,
            str(fp32),
            input_names=list(inputs),
            output_names=["output"],
            dynamic_axes=axes | {"output": {2: "height", 3: "width"}},
            opset_version=OPSET,
            dynamo=False,
        )
        graph = onnx.load(str(fp32))
        onnx.helper.set_model_props(graph, props or {})
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, str(fp32))
        kept = islands(graph, body)
        half = float16.convert_float_to_float16(unshared(graph, kept), keep_io_types=True, node_block_list=kept)
    float_outputs(half)
    onnx.checker.check_model(half, full_check=True)
    onnx.save(half, str(fp16))
    return fp32, fp16


def stage1(model, stem, side=32, props=None, mapped=True):
    axes = {"planes": {2: "rows", 3: "columns"}}
    inputs = STAGE1 if mapped else STAGE1[:1]
    return exported(Stage1(model, mapped), stage1_example(side, mapped), inputs, axes, "model", stem, props)


def stage2(detail, stem, side=32, props=None):
    full, half = {2: "height", 3: "width"}, {2: "rows", 3: "columns"}
    axes = {"picture": full, "planes": half, "z": half}
    return exported(Stage2(detail), stage2_example(side), STAGE2, axes, "detail", stem, props)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("stage1", "stage2"))
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--zero-physics", action="store_true", help="stage 1 on planes alone, its physics maps unused")
    args = parser.parse_args()
    checkpoint = args.checkpoint
    props = {"checkpoint": f"{checkpoint.parent.name}/{checkpoint.name}"}
    if args.stage == "stage1":
        run = json.loads(checkpoint.with_name("run.json").read_text())
        model = train_raw.trained(checkpoint, "cpu")
        if not hasattr(model, "physics") or not run.get("local_sca"):
            sys.exit(f"{checkpoint} is not a physics-conditioned LocalMean model")
        props |= {key: json.dumps(run.get(key)) for key in ("local_sca", "physics_cond", "soften", "width")}
        props["physics"] = "zero" if args.zero_physics else "mapped"
        stem = args.out / ("stage1-zero" if args.zero_physics else "stage1")
        paths = stage1(model, stem, props=props, mapped=not args.zero_physics)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        detail = TexDetailerV2(state.get("evidence", EVIDENCE))
        detail.load_state_dict(state["model"])
        props["evidence"] = json.dumps(detail.evidence)
        paths = stage2(detail, args.out / "stage2", props=props)
    for path in paths:
        print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
