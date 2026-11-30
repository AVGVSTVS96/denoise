"""Crisp's joint RGB crop stream. Keep the simulator row with each example for ACF calibration."""

import json
import random
from pathlib import Path

import numpy as np
import torch

import accelerator
import bench_raw
import train_raw as raw
import verify_raw as vr
from tex_detailer import fit_null


class CrispCrops:
    def __init__(self, seed, device="cuda"):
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
        self.trajectory = json.loads(Path(accelerator.__file__).with_suffix(".json").read_text())
        self.accel = raw.table([r["noise"] for r in self.trajectory], device=device)
        self.bank = raw.noise_bank(raw.NOISE / "gr3.json", device)
        self.null_cache = {}

    def simulate(self, scene, kind, index, row):
        if kind == "bank":
            return raw.bank_noise(scene, row, False)

        def draw(x, r):
            return raw.made_up_noise(x, r, False, True, None)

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

    def example(self, picture):
        device = picture.device
        if self.rng.random() < 0.35:
            kind = "accelerator"
            index = self.rng.randrange(len(self.trajectory))
            row = {k: v[index : index + 1] for k, v in self.accel.items()}
            dim = torch.minimum(raw.exposure_draw(1, device, True), raw.LEVEL / (raw.FLOOR * row["shot"].mean(1)))
            row = raw.dimmed(row, dim.clamp_min(1))
        elif self.rng.random() < raw.BANK_SHARE:
            kind = "bank"
            row = raw.bank_drawn(1, picture.shape[-1], self.bank, True)
            index = row["iso"].item()
        else:
            kind = "table"
            row, picked = raw.drawn(1, device, self.levels, raw.TABLE_SHARE, True, return_index=True)
            index = picked.item()
        latent = bench_raw.mosaiced(raw.softened(picture, 0.0, 0.9, self.follow(row)))
        camera, null = self.calibration(kind, index, row)
        noisy = self.simulate(latent, kind, index, row)
        if kind == "accelerator":
            profile = self.trajectory[index]
            latent = accelerator.sample(
                latent,
                row,
                latent.new_tensor([profile["wb"]]),
                latent.new_tensor([profile["parameters"]]),
                lambda x, _: x,
            )
        return noisy, latent, camera, null

    @torch.no_grad()
    def draw(self, n):
        truth = bench_raw.full_colour(self.big.batch(n, self.device)[0][:, 0], 2)
        printed = int(n * 0.5 + self.rng.random())
        ink = None
        if printed:
            laid, ink, _ = raw.lettered(truth[:printed], self.pages)
            truth = torch.cat([laid, truth[printed:]])
        gain = raw.gains(bench_raw.mosaiced(truth), 0.25)
        truth = truth * gain[:, None]
        noisy, latent, cameras, nulls = zip(*(self.example(t) for t in truth.split(1)))
        return truth, torch.minimum(torch.cat(noisy), gain), torch.minimum(torch.cat(latent), gain), ink, cameras, nulls
