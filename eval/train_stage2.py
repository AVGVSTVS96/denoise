"""Train the frozen-base TexDetailer. Run --preflight before starting an experiment."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import bench_raw
import quality
import train_raw as raw
from dists_metric import Dists
from stage2_chart import chart
from tex_detailer import TexDetailerV2, features

START = {"gate_bce": 4.0, "spectrum": 1.0, "energy": 2.0, "silence": 10.0, "leak": 0.5, "dists": 0.1, "direction": 0.05}
BUDGET = {"spectrum": 1.0, "energy": 0.5, "silence": 1.5, "leak": 0.5, "dists": 0.3, "direction": 0.2}
CAPS = {"spectrum": 2.0, "energy": 4.0, "silence": 10.0, "leak": 5.0, "dists": 2.0, "direction": 0.5}


def pooled(x):
    return F.avg_pool2d(x, 16)


def masked(x, weight):
    return (x * weight).sum() / weight.sum().clamp_min(1e-8)


def fine(luma):
    return luma - quality.blurred(luma, quality.SIGMAS[0])


def rms(energy):
    return energy.clamp_min(1e-12).sqrt()


def zones(missing, noise_power, truth, ink):
    power = pooled(missing.square())
    floor = torch.minimum(power.flatten(1).quantile(0.15, dim=1)[:, None, None, None] * 1.5, 0.08 * noise_power)
    d = (power - floor).clamp_min(0).sqrt() * 16 / rms(noise_power)
    hard_edge = quality.roughness(truth)[2] > quality.STEP
    ok = F.avg_pool2d(hard_edge.float(), 16) < 0.10
    if ink is not None:
        ink_mask = torch.zeros_like(hard_edge)
        ink_mask[: len(ink)] = F.max_pool2d(ink, raw.CLEAR, 1, raw.CLEAR // 2) >= raw.INK
        ok = ok & (F.max_pool2d(ink_mask.float(), 16) == 0)
    return ((d - 1) * 2).clamp(0, 1) * ok.float()


def log_psd(luma):
    tiles = luma[:, 0].unfold(1, 32, 16).unfold(2, 32, 16)
    hann = torch.hann_window(32, periodic=False, device=luma.device)
    spec = torch.fft.fft2(tiles * hann[:, None] * hann).abs().square()
    flat = spec.reshape(-1, 1, 32, 32)
    smoothed = F.avg_pool2d(F.pad(flat, (1,) * 4, mode="circular"), 3, 1).reshape_as(spec)
    freq = torch.fft.fftfreq(32, device=luma.device)
    return (smoothed[..., freq[:, None].square() + freq.square() > 0.1**2] + 1e-6).log()


def losses(output, x0, truth, noisy, ink, metric, latent=None, *, gate_packed):
    # Demosaic the actual sensor noise separately to exclude demosaicing error on clean edges.
    noise_rgb = bench_raw.bilinear(noisy - (bench_raw.mosaiced(truth) if latent is None else latent))
    out, target, base, given = [(v + 1) * 0.5 for v in raw.developed(output, truth, x0, truth + noise_rgb)]
    luma, real, precise, noisy_luma = [quality.planes(v)[:, :1] for v in (out, target, base, given)]
    delta, missing, noise = fine(luma - precise), fine(real - precise), fine(noisy_luma - real)
    n2, a2, m2 = (pooled(v.square()) for v in (noise, delta, missing))
    texture = zones(missing, n2, target, ink)
    silent = 1 - texture
    mask = F.interpolate(texture, scale_factor=16, mode="nearest")
    actual, wanted = (rms(pooled(fine(v).square())) for v in (luma, real))
    rho = pooled(delta * noise) / n2.clamp_min(1e-10)
    distance = (log_psd(luma) - log_psd(real)).abs().mean(-1)[:, None]
    w32 = F.avg_pool2d(texture, 2, 1)
    terms = {
        "spectrum": masked(distance, w32),
        "energy": masked((actual - wanted).abs(), texture),
        "silence": masked(pooled(delta.abs()), silent),
        "leak": rho.square().mean(),
        "direction": masked(1 - pooled(delta * missing) / (rms(a2) * rms(m2)), texture),
    }
    gate_zone = F.avg_pool2d(gate_packed.float(), 8).clamp(1e-7, 1 - 1e-7)
    terms["gate_bce"] = -(4 * texture * gate_zone.log() + silent * torch.log1p(-gate_zone)).mean()
    if metric is not None:
        terms["dists"] = metric(target + mask * (out - target), target).mean()
    metrics = {
        "silent_rms": masked(a2, silent).sqrt(),
        "energy_ratio": masked(actual, texture) / masked(wanted, texture).clamp_min(1e-10),
        "rho": rho.mean(),
        "silent_count": silent.sum(),
        "texture_count": texture.sum(),
    }
    return terms, metrics


def head_norms(terms, model):
    def parameters(key):
        return tuple((model.gate_logit if key == "gate_bce" else model.heads).parameters())

    return {
        k: torch.stack([g.norm() for g in torch.autograd.grad(term, parameters(k), retain_graph=True)]).norm().item()
        for k, term in terms.items()
    }


def calibrate(norms, caps=None):
    if any(not math.isfinite(norms[k]) or norms[k] <= 0 for k in BUDGET):
        raise ValueError("step-300 minibatch needs finite, nonzero head gradients for every calibrated loss")
    raw_w = {k: budget * norms["spectrum"] / norms[k] for k, budget in BUDGET.items()}
    if caps is not None:
        raw_w = {k: min(v, caps[k]) for k, v in raw_w.items()}
    return raw_w | {"gate_bce": START["gate_bce"]}


def record(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def snapshot(path, average, step, weights):
    temp = path.with_suffix(".tmp")
    torch.save({"model": average.state_dict(), "step": step, "weights": weights}, temp)
    temp.replace(path)


def gate_means(rows):
    flats = [v["gate_mean"] for k, v in rows.items() if not k.endswith("/fabric")]
    return {"gate_flat_mean": sum(flats) / len(flats), "gate_fabric_mean": rows["12800/fabric"]["gate_mean"]}


def killed(step, metrics, chart_rows):
    if step == 1000:
        return not (metrics["silent_count"] > 0 and metrics["silent_rms"] <= 0.05) or any(
            not (v["out"] <= v["base"] + 0.02) for k, v in chart_rows.items() if not k.endswith("fabric")
        )
    return not (0.6 <= metrics["energy_ratio"] <= 1.15 and abs(metrics["rho"]) <= 0.02) or not (
        chart_rows["12800/fabric"]["out"] >= 1.3
    )


def main(args):
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(args.base.with_name("run.json").read_text())
    if settings.get("local_sca") != 33 or not settings.get("physics_cond"):
        raise ValueError("Stage 2 requires a physics-conditioned LocalMean(33) base")
    base = raw.trained(args.base, "cpu").requires_grad_(False)
    rows = chart(base)
    record(args.out / "preflight.jsonl", {"base": str(args.base), "flats": rows})
    if not all(v["rms_plane_mean"] <= 1.0 and v["p90_abs_plane_mean"] <= 1.25 for v in rows.values()):
        raise SystemExit("statistics-plane preflight failed; inspect preflight.jsonl")
    if args.preflight:
        return
    from stage2_data import CrispCrops

    device = args.device
    clean_up = raw.cleaner(base.to(device))
    model = TexDetailerV2().to(device)
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    metric = Dists(offline=True).to(device).eval().requires_grad_(False)
    crops = CrispCrops(args.seed, device)
    weights = START.copy()
    started = time.monotonic()
    dists_interval = 1
    for step in range(1, args.steps + 1):
        phase = max(0, step - 300) / max(1, args.steps - 300)
        optimizer.param_groups[0]["lr"] = min(step / 300, 1) * (1e-6 + 1.99e-4 * (1 + math.cos(math.pi * phase)) / 2)
        # A crop containing only hard edges or print cannot calibrate the texture terms.
        for _ in range(8 if step == 300 else 1):
            with torch.no_grad():
                truth, noisy, latent, ink, cameras, nulls = crops.draw(args.batch)
                x0 = torch.cat([clean_up(tile, tile.mean().clamp_min(1e-8).item()) for tile in noisy.split(1)])
                z = torch.randn_like(raw.pack(noisy))
                inputs = features(x0, noisy, cameras, nulls, z, jitter=True)
            with torch.autocast(device, torch.bfloat16):
                output, gate = model.forward_with_gate(inputs, x0, 1.0)
            use_dists = step % dists_interval == 0
            terms, _metrics = losses(
                output, x0, truth, noisy, ink, metric if use_dists else None, latent, gate_packed=gate
            )
            norms = head_norms(terms, model) if step % 100 == 0 else None
            if step != 300 or all(math.isfinite(norms[k]) and norms[k] > 0 for k in BUDGET):
                break
        if norms is not None:
            if step == 300:
                weights = calibrate(norms, caps=CAPS)
            record(
                args.out / "gradients.jsonl",
                {
                    "step": step,
                    "norms": norms,
                    "weights": weights,
                    "weighted": {k: v * weights[k] for k, v in norms.items()},
                },
            )
        optimizer.zero_grad(set_to_none=True)
        total = sum(weights[k] * term for k, term in terms.items())
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 0.001)
        if step == 100:
            if device == "cuda":
                torch.cuda.synchronize()
            seconds_per_step = (time.monotonic() - started) / 100
            dists_interval = 2 if seconds_per_step > 0.45 else 1
            rows = chart(base, average)
            record(
                args.out / "checks.jsonl",
                {
                    "step": step,
                    "seconds_per_step": seconds_per_step,
                    "dists_interval": dists_interval,
                    **gate_means(rows),
                    "chart": rows,
                },
            )
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                agg = {}
                for _ in range(8):
                    ct, cn, cl, ci, cc, cu = crops.draw(args.batch)
                    cx0 = torch.cat([clean_up(tile, tile.mean().clamp_min(1e-8).item()) for tile in cn.split(1)])
                    cz = torch.randn_like(raw.pack(cn))
                    cin = features(cx0, cn, cc, cu, cz, jitter=False)
                    output, gate = average.forward_with_gate(cin, cx0, 1.0)
                    _, ch = losses(output, cx0, ct, cn, ci, metric, cl, gate_packed=gate)
                    for k, v in ch.items():
                        agg[k] = agg.get(k, 0.0) + v.item() / 8.0
                metrics = agg
                rows = chart(base, average)
            stop = step in (1000, 3000) and killed(step, metrics, rows)
            record(
                args.out / "checks.jsonl",
                {"step": step, "metrics": metrics, "chart": rows, **gate_means(rows), "killed": stop},
            )
            snapshot(args.out / f"ema-{(step // 1000) % 3}.pth", average, step, weights)
            if stop:
                raise SystemExit(f"stage-2 kill gate at {step}; inspect checks.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=2)
    main(parser.parse_args())
