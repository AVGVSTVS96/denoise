"""Crisp's joint RGB crop stream. Keep the simulator row with each example for ACF calibration."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import accelerator
import bench_raw
import train_raw as raw
import verify_raw as vr
from tex_detailer import fit_null


class CrispCrops:
    def __init__(self, seed, device="cuda", scene_null=False):
        self.scene_null = scene_null
        self.device = device
        self.rng = random.Random(seed)
        scenes = raw.scenes("train", "*", raw.raw_pairs.BIG)
        if not scenes:
            raise ValueError(f"no training crops in {raw.raw_pairs.BIG}")
        self.big = raw.BigCrops(scenes, 896, seed, "*", False)
        self.pages = torch.from_numpy(np.load(raw.text_bank.OUT)).to(device)
        rows = raw.measured(raw.NOISE / "cameras.json")
        self.levels = raw.table(rows, mixing=True, device=device)
        self.follow = raw.followed(rows, device)
        trajectory = json.loads(Path(accelerator.__file__).with_suffix(".json").read_text())
        high_iso = [r for r in trajectory if r.get("iso", 12800) >= 12800]
        self.trajectory = high_iso or trajectory
        self.accel = raw.table([r["noise"] for r in self.trajectory], device=device)
        self.bank = raw.noise_bank(raw.NOISE / "gr3.json", device)
        self.null_cache = {}

    def simulate(self, scene, kind, index, row, clean=False):
        if kind == "bank":
            return raw.bank_noise(scene, row, False)

        def draw(x, r):
            return x if clean else raw.made_up_noise(x, r, False, True, None)

        if kind == "accelerator":
            profile = self.trajectory[index]
            return accelerator.sample(
                scene, row, scene.new_tensor([profile["wb"]]), scene.new_tensor([profile["parameters"]]), draw
            )
        return draw(scene, row)

    def calibration(self, kind, index, row):
        key = kind, index
        if key not in self.null_cache:
            # A separate realization from the nominal camera row, never the image's residual.
            field = row["shot"].new_full((1, 384, 384), raw.LEVEL)
            if kind == "bank":
                unit = raw.windows(self.bank[0], 1, 384, row["iso"])[1]
            else:
                table = self.accel if kind == "accelerator" else self.levels
                nominal = {k: v[index : index + 1] for k, v in table.items()}
                n = self.simulate(field, kind, index, nominal) - field
                sigma = (nominal["shot"] * raw.LEVEL + nominal["read"].square()).sqrt()
                unit = vr.unpack(vr.pack(n) / sigma[..., None, None])
            packed = vr.pack(unit)
            corr = torch.corrcoef(packed[0].flatten(1))
            whitener = vr.Noise(torch.zeros(4), torch.ones(4), corr)
            normalized = vr.unpack(whitener.whitener(packed)(packed))
            self.null_cache[key] = corr, fit_null(normalized)
        corr, null = self.null_cache[key]
        return vr.Noise(row["shot"][0], row["read"][0].square(), corr), null

    def example(self, picture, kind=None, cap=None):
        device = picture.device
        if kind is None:
            kind = "accelerator" if self.rng.random() < 0.40 else "table"
        if kind == "accelerator":
            index = self.rng.randrange(len(self.trajectory))
            row = {k: v[index : index + 1] for k, v in self.accel.items()}
            dim = torch.minimum(raw.exposure_draw(1, device, True), raw.LEVEL / (raw.FLOOR * row["shot"].mean(1)))
            row = raw.dimmed(row, dim.clamp_min(1))
        elif kind == "bank":
            row = raw.bank_drawn(1, picture.shape[-1], self.bank, True)
            index = row["iso"].item()
        else:
            row, picked = raw.drawn(1, device, self.levels, 1.0, True, return_index=True)
            index = picked.item()
        latent = bench_raw.mosaiced(raw.softened(picture, 0.0, 0.9, self.follow(row)))
        camera, null = self.calibration(kind, index, row)
        noisy = self.simulate(latent, kind, index, row)
        if self.scene_null and kind != "bank":
            field = vr.unpack(F.avg_pool2d(vr.pack(latent), 33, 1, 16, count_include_pad=False))
            reference = self.simulate(field, kind, index, row, clean=True)
            if cap is not None:
                reference = torch.minimum(reference, cap)
            whiten = camera.whitener(vr.pack(reference))
            units = []
            for _ in range(4):
                drawn = self.simulate(field, kind, index, row)
                if cap is not None:
                    drawn = torch.minimum(drawn, cap)
                units.append(vr.unpack(whiten(vr.pack(drawn - reference))))
            null = fit_null(torch.cat(units, 0))
        if kind == "accelerator":
            latent = self.simulate(latent, kind, index, row, clean=True)
        return noisy, latent, camera, null

    def flatten(self, truth, surface=None):
        n, _, h, w = truth.shape
        flat = truth.new_zeros(n, 1, h, w)
        y, x = (torch.arange(size, device=truth.device) for size in (h, w))
        for mask in flat:
            selected = surface
            if selected is None:
                draw = self.rng.random()
                selected = "flat" if draw < 0.15 else "boundary" if draw < 0.40 else "original"
            if selected == "flat":
                mask.fill_(1)
            elif selected == "boundary":
                angle = self.rng.uniform(0, 2 * math.pi)
                dx = x - self.rng.uniform(0.25, 0.75) * w
                dy = y - self.rng.uniform(0.25, 0.75) * h
                mask.copy_(((dx * math.cos(angle) + dy[:, None] * math.sin(angle)) / 4).sigmoid())
        return torch.lerp(truth, raw.softened(truth, 6.0, 12.0), flat), flat

    @torch.no_grad()
    def draw(self, n, *, kind=None, surface=None):
        truth = bench_raw.full_colour(self.big.batch(n, self.device)[0][:, 0], 2)
        truth, flat = self.flatten(truth, surface)
        whole_flat = flat.amin((-2, -1)).squeeze(1) == 1
        printed = int(n * 0.5 + self.rng.random()) if not whole_flat.all() else 0
        ink = None
        if printed:
            # Keep whole-flat examples unprinted so flat_gate / flat_rms measure pure flats;
            # soft-boundary crops still place printed text on plain paper.
            eligible = (~whole_flat).nonzero(as_tuple=False).flatten()[:printed]
            if len(eligible):
                laid, stamped, _ = raw.lettered(truth[eligible], self.pages)
                truth = truth.clone()
                truth[eligible] = laid
                ink = truth.new_zeros(n, 1, truth.size(-2), truth.size(-1))
                ink[eligible] = stamped
                ink_pad = F.max_pool2d(ink, 65, 1, 32) >= raw.INK
                flat = flat * (~ink_pad).float()
        gain = raw.gains(bench_raw.mosaiced(truth), 0.25).clamp_max(4.0)
        truth = truth * gain[:, None]
        noisy, latent, cameras, nulls = zip(
            *(self.example(t, kind, cap=g) for t, g in zip(truth.split(1), gain.split(1), strict=True))
        )
        return (
            truth,
            torch.minimum(torch.cat(noisy), gain),
            torch.minimum(torch.cat(latent), gain),
            ink,
            cameras,
            nulls,
            flat,
        )
