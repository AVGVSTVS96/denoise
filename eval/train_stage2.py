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
import verify_raw as vr
from dists_metric import Dists
from stage2_chart import chart
from tex_detailer import EVIDENCE, TexDetailerV2, evidence_gate, features, white_null

WEIGHTS = {"spectrum": 2.0, "energy": 4.0, "silence": 3.0, "leak": 5.0, "dists": 4.0, "direction": 0.04, "gan": 0.3}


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


def fine_discriminator():
    return raw.discriminator(in_channels=1)


def adversarial(critic, optimizer, real, fake, weight, step):
    critic.train().requires_grad_(True)
    real_score = critic(real.detach())
    fake_score = critic(fake.detach())
    patch_w = F.interpolate(weight, size=real_score.shape[-2:], mode="area")
    loss = masked(F.relu(1 - real_score) + F.relu(1 + fake_score), patch_w)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    critic.eval().requires_grad_(False)
    generator_loss = masked(-critic(fake), patch_w) if step >= 200 else fake.new_zeros(())
    return loss.detach(), generator_loss


def losses(
    output, x0, truth, noisy, ink, metric, latent=None, *, gate_packed, flat, critic=None, critic_optimizer=None, step=0
):
    # Demosaic the actual sensor noise separately to exclude demosaicing error on clean edges.
    noise_rgb = bench_raw.bilinear(noisy - (bench_raw.mosaiced(truth) if latent is None else latent))
    out, target, base, given = [(v + 1) * 0.5 for v in raw.developed(output, truth, x0, truth + noise_rgb)]
    luma, real, precise, noisy_luma = [quality.planes(v)[:, :1] for v in (out, target, base, given)]
    delta, missing, noise = fine(luma - precise), fine(real - precise), fine(noisy_luma - real)
    n2, a2, m2 = (pooled(v.square()) for v in (noise, delta, missing))
    flat = pooled(flat)
    texture = zones(missing, n2, target, ink) * (1 - flat)
    gate = F.avg_pool2d(gate_packed.float(), 8)
    weight = texture * gate
    silent = 1 - texture
    mask = F.interpolate(weight, scale_factor=16, mode="nearest")
    out_band, real_band = fine(luma), fine(real)
    actual, wanted = (rms(pooled(v.square())) for v in (out_band, real_band))
    rho = pooled(delta * noise) / n2.clamp_min(1e-10)
    distance = (log_psd(luma) - log_psd(real)).abs().mean(-1)[:, None]
    w32 = F.avg_pool2d(weight, 2, 1)
    pen = pooled(delta.abs()) + 2.0 * a2
    terms = {
        "spectrum": masked(distance, w32),
        "energy": masked((actual - wanted).abs() + (rms(a2) - rms(m2)).abs(), weight),
        "silence": masked(pen, silent) + 0.5 * masked(pen, silent * gate),
        "leak": rho.square().mean(),
        "direction": masked(1 - pooled(delta * missing) / ((a2 + 0.05**2).sqrt() * rms(m2)), weight),
    }
    if metric is not None:
        terms["dists"] = (
            metric(target + mask * (out - target), target).mean() / mask.mean().clamp_min(0.02)
            if mask.sum() > 0
            else output.new_zeros(())
        )
    # Measure flat_gate and flat_rms on interior flat cells (>32 px from boundary bleed) when present.
    flat_interior = (flat > 0.99).float() * (1 - F.max_pool2d((flat < 0.99).float(), 5, 1, 2))
    flat_eval = flat_interior if flat_interior.sum().item() > 0 else flat
    metrics = {
        "flat_gate_sum": (gate * flat_eval).sum(),
        "flat_power": (a2 * flat_eval).sum(),
        "flat_count": flat_eval.sum(),
        "open_silent_power": (a2 * silent * gate).sum(),
        "open_silent_count": (silent * gate).sum(),
        "silent_power": (a2 * silent).sum(),
        "texture_open_sum": weight.sum(),
        "actual_sum": (actual * weight).sum(),
        "wanted_sum": (wanted * weight).sum(),
        "rho_sum": rho.sum(),
        "cells": rho.numel(),
        "silent_count": silent.sum(),
        "texture_count": texture.sum(),
    }
    if critic is not None:
        terms["gan"] = output.new_zeros(())
        if weight.sum() > 0:
            fake_band = real_band + mask * (out_band - real_band)
            metrics["critic_loss"], terms["gan"] = adversarial(
                critic, critic_optimizer, 20 * real_band, 20 * fake_band, weight, step
            )
    return terms, metrics


def summarize(s):
    def ratio(num, den):
        return s[num] / max(s[den], 1e-10)

    return {
        "flat_gate": ratio("flat_gate_sum", "flat_count"),
        "flat_rms": math.sqrt(ratio("flat_power", "flat_count")),
        "open_silent_rms": math.sqrt(ratio("open_silent_power", "open_silent_count")),
        "texture_open": ratio("texture_open_sum", "texture_count"),
        "energy_ratio": ratio("actual_sum", "wanted_sum"),
        "silent_rms": math.sqrt(ratio("silent_power", "silent_count")),
        "rho": ratio("rho_sum", "cells"),
        "silent_count": s["silent_count"],
        "texture_count": s["texture_count"],
        "flat_count": s["flat_count"],
    }


def head_norms(terms, model):
    return {
        k: torch.stack([g.norm() for g in torch.autograd.grad(term, model.fine_head.parameters(), retain_graph=True)])
        .norm()
        .item()
        if term.requires_grad
        else 0.0
        for k, term in terms.items()
    }


def record(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def snapshot(path, average, step, weights, critic=None):
    temp = path.with_suffix(".tmp")
    state = {"model": average.state_dict(), "step": step, "weights": weights, "evidence": average.evidence}
    if critic is not None:
        state["critic"] = critic.state_dict()
    torch.save(state, temp)
    temp.replace(path)


def flat_rows(rows):
    return [rows[f"{iso}/{name}"] for iso in (12800, 25600) for name in raw.FLAT_CUTS]


def killed(step, metrics, chart_rows):
    if step % 1000:
        return False
    tolerance = 0.02 if step < 4000 else 0.03
    if any(not (r["out"] <= r["base"] + tolerance and r["gate_mean"] <= 0.05) for r in flat_rows(chart_rows)):
        return True
    if abs(metrics["rho"]) > 0.02:
        return True
    if step == 1000:
        return not (chart_rows["12800/fabric"]["gate_mean"] >= 0.8)
    if step == 3000:
        return not (chart_rows["12800/fabric"]["out"] >= 1.3 and chart_rows["12800/burlap"]["out"] <= 2.4)
    return False


@torch.no_grad()
def white_check(seed=41, fields=4):
    # A single 20-px correlation blob spans ~80 cells (>0.1% of one 512² field), so average across
    # independent realizations to measure the border-inclusive tail share stably.
    u = torch.randn(fields, 512, 512, generator=torch.Generator().manual_seed(seed))
    base = u.new_zeros(fields, 3, 512, 512)
    camera = vr.Noise.from_row({"shot": 0.0, "read": 1.0})
    null = white_null(u)
    planes = features(base, u, [camera] * fields, [null] * fields, u.new_zeros(fields, 4, 256, 256), u.new_ones(fields, 1, 1, 1))
    energy = planes[:, 58:98].square().mean(1)
    z20, _ = evidence_gate(planes)
    hits = z20 > 6
    tail = hits.float().mean().item()
    avg = energy.mean().item()
    return {
        "energy_mean": avg,
        "tail_share": tail,
        "tail_cells": hits.sum().item(),
        "border_tail_cells": (hits.sum() - hits[..., 15:-15, 15:-15].sum()).item(),
        "cells": hits.numel(),
        "pass": 0.95 <= avg <= 1.05 and tail <= 1e-3,
    }


def chart_pass(rows):
    return all(r["z20_mean"] <= 2.5 and r["gate_mean"] <= 0.03 for r in flat_rows(rows)) and all(
        rows[f"12800/{name}"]["gate_mean"] >= 0.8 for name in ("fabric", "damask", "burlap")
    )


@torch.no_grad()
def batch(crops, n, clean_up, jitter, **draw_options):
    truth, noisy, latent, ink, cameras, nulls, flat = crops.draw(n, **draw_options)
    means = noisy.mean((-2, -1)).clamp_min(1e-8)
    x0 = torch.cat([clean_up(tile, mean.item()) for tile, mean in zip(noisy.split(1), means, strict=True)])
    gains = (raw.LEVEL / means).clamp(1, 64).view(-1, 1, 1, 1)
    planes = features(x0, noisy, cameras, nulls, torch.randn_like(raw.pack(noisy)), gains, jitter=jitter)
    return planes, x0, truth, noisy, latent, ink, flat


@torch.no_grad()
def crop_checks(crops, clean_up, evidence):
    flats = {kind: [] for kind in ("table", "accelerator")}
    opened = count = 0.0
    # Stratify 32 examples across the active simulator mix (bank dropped after P3 failure).
    counts = {"table": (4, 6, 10), "accelerator": (4, 4, 4)}
    cases = [
        (k, surface)
        for k, sizes in counts.items()
        for surface, n in zip(("flat", "boundary", "original"), sizes, strict=True)
        for _ in range(n)
    ]
    crops.rng.shuffle(cases)
    for kind, surface in cases:
        planes, x0, truth, noisy, latent, ink, flat = batch(crops, 1, clean_up, True, kind=kind, surface=surface)
        _, gate = evidence_gate(planes, evidence)
        if flat.min().item() == 1:
            flats[kind].append(gate.mean().item())
        _, stats = losses(x0, x0, truth, noisy, ink, None, latent, gate_packed=gate, flat=flat)
        opened += stats["texture_open_sum"].item()
        count += stats["texture_count"].item()
    means = {k: sum(v) / len(v) if v else None for k, v in flats.items()}
    p3 = {
        "flat_gate": means,
        "whole_flat_count": {k: len(v) for k, v in flats.items()},
        "pass": all(v is not None and v <= 0.05 for v in means.values()),
    }
    texture_open = opened / count if count else 0.0
    return p3, {"texture_open": texture_open, "low_texture_open": texture_open < 0.2, "pass": True}


@torch.no_grad()
def check_models(log, step, model, average, base, crops, batch_size, clean_up):
    models = {"live": model, "average": average}
    totals = {name: {} for name in models}
    for _ in range(8):
        cin, cx0, ct, cn, cl, ci, cf = batch(crops, batch_size, clean_up, False)
        for name, candidate in models.items():
            output, gate = candidate.forward_with_gate(cin, cx0, 1.0)
            _, stats = losses(output, cx0, ct, cn, ci, None, cl, gate_packed=gate, flat=cf)
            for k, v in stats.items():
                totals[name][k] = totals[name].get(k, 0.0) + float(v)
    stop = False
    for name, candidate in models.items():
        metrics = summarize(totals[name])
        rows = chart(base, candidate)
        failed = killed(step, metrics, rows)
        record(log, {"step": step, "model": name, "metrics": metrics, "chart": rows, "killed": failed})
        stop |= failed
    return stop


def main(args):
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "preflight.jsonl"
    p1 = white_check(args.seed)
    record(log, {"P1": p1, "seed": args.seed})
    if args.p1_only or not p1["pass"]:
        status = "PASS" if p1["pass"] else "FAIL"
        record(log, {"summary": status, "through": "P1"})
        print(status, p1)
        if not p1["pass"]:
            raise SystemExit(1)
        return
    if args.base is None:
        raise ValueError("--base is required for P2 and training")
    settings = json.loads(args.base.with_name("run.json").read_text())
    if settings.get("local_sca") != 33 or not settings.get("physics_cond"):
        raise ValueError("Stage 2 requires a physics-conditioned LocalMean(33) base")
    from stage2_data import CrispCrops

    device = args.device
    base = raw.trained(args.base, device).requires_grad_(False)
    rows = chart(base, evidence=args.evidence)
    p2 = chart_pass(rows)
    record(log, {"P2": {"chart": rows, "pass": p2}, "evidence": args.evidence})
    if not p2:
        record(log, {"summary": "FAIL", "through": "P2"})
        raise SystemExit("P2 failed; inspect preflight.jsonl")
    clean_up = raw.cleaner(base)
    crops = CrispCrops(args.seed, device, scene_null=args.scene_null)
    if args.preflight:
        p3, p4 = crop_checks(crops, clean_up, args.evidence)
        status = "PASS" if p3["pass"] else "FAIL"
        record(log, {"P3": p3, "P4": p4, "scene_null": args.scene_null, "summary": status})
        print(status, p3, p4)
        if not p3["pass"]:
            raise SystemExit(1)
        return
    model = TexDetailerV2(args.evidence).to(device)
    critic = None if args.no_gan else fine_discriminator().to(device)
    critic_optimizer = None if critic is None else torch.optim.AdamW(critic.parameters(), lr=2e-4, betas=(0.0, 0.9))
    start_step = 0
    if args.resume is not None:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if any(k.startswith("heads.") for k in state["model"]):
            raise ValueError("Legacy Haar checkpoint is incompatible with the full-resolution fine head")
        if critic is not None and "critic" in state:
            critic.load_state_dict(state["critic"])
        model.load_state_dict(state["model"])
        start_step = int(state.get("step", 0))
    else:
        with torch.no_grad():
            for scale in model.scales:
                scale.fill_(0.1)
            torch.nn.init.normal_(model.fine_head[-1].weight, 0.0, 1e-2)
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    metric = Dists(offline=True).to(device).eval().requires_grad_(False)
    weights = WEIGHTS
    started = time.monotonic()
    dists_interval = 2 if start_step else 1
    for step in range(start_step + 1, args.steps + 1):
        phase = max(0, step - 300) / max(1, args.steps - 300)
        optimizer.param_groups[0]["lr"] = min(step / 300, 1) * (1e-6 + 1.99e-4 * (1 + math.cos(math.pi * phase)) / 2)
        inputs, x0, truth, noisy, latent, ink, flat = batch(crops, args.batch, clean_up, True)
        with torch.autocast(device, torch.bfloat16):
            output, gate = model.forward_with_gate(inputs, x0, 1.0)
        terms, stats = losses(
            output,
            x0,
            truth,
            noisy,
            ink,
            metric if step % dists_interval == 0 else None,
            latent,
            gate_packed=gate,
            flat=flat,
            critic=critic,
            critic_optimizer=critic_optimizer,
            step=step,
        )
        if step % 100 == 0:
            norms = head_norms(terms, model)
            record(
                args.out / "gradients.jsonl",
                {
                    "step": step,
                    "norms": norms,
                    "critic_loss": float(stats["critic_loss"]) if "critic_loss" in stats else None,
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
            torch._foreach_lerp_(
                list(average.parameters()), list(model.parameters()), 1 - min(0.999, (1 + step) / (10 + step))
            )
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
                    "chart": rows,
                },
            )
        if step % 1000 == 0 or step == args.steps:
            stop = check_models(args.out / "checks.jsonl", step, model, average, base, crops, args.batch, clean_up)
            snapshot(args.out / f"ema-{(step // 1000) % 3}.pth", average, step, weights, critic)
            if stop:
                raise SystemExit(f"stage-2 kill gate at {step}; inspect checks.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-gan", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scene-null", action="store_true")
    parser.add_argument("--p1-only", action="store_true")
    parser.add_argument("--evidence", type=float, default=EVIDENCE)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch", type=int, default=2)
    main(parser.parse_args())
