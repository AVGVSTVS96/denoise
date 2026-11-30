"""Fit flat-field moments on explicitly allowlisted INBI captures. CPU only."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple, Callable

import numpy as np
import rawpy
import torch
from scipy.optimize import least_squares

import accelerator
import raw_pairs
import train_raw

CAMERAS = ("ricoh-gr-iii", "pentax-k-70", "pentax-k-3")
NAMES = ("R/G", "B/G", "R-G1", "B-G2", "G1-G2", "G_dx1", "Hi/Lo", "G kurtosis")


class CapturePatches(NamedTuple):
    scene: torch.Tensor
    sigma: torch.Tensor
    innovation: torch.Tensor
    target: torch.Tensor
    green_std: torch.Tensor
    flat_count: int
    transfer: Callable
    target_transfer: torch.Tensor
    texture_counts: list[int]


def patches(frame, dx=0, dy=0):
    # Even sensor coordinates preserve RGGB. Sample a regular grid across the image.
    h, w = frame.shape
    frame = frame[64 + dy : h - 64 + dy, 64 + dx : w - 64 + dx]
    p = torch.from_numpy(frame).unfold(0, 32, 64).unfold(1, 32, 64).reshape(-1, 1, 32, 32)
    return torch.nn.functional.pixel_unshuffle(p, 2)


def moments(r):
    r = r[..., 2:-2, 2:-2]
    r = r - r.mean((-1, -2), keepdim=True)
    r = r / r[:, 1:3].square().mean((1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
    std = r.square().mean((0, 2, 3)).sqrt()
    a, b, c, d = r.unbind(1)
    corr = lambda x, y: (x * y).mean() / (x.square().mean() * y.square().mean()).sqrt()
    g = r[:, 1:3]
    spec = torch.fft.fft2(g).abs().square().mean((0, 1))
    freq = torch.fft.fftfreq(g.size(-1))
    radius = torch.hypot(freq[:, None], freq)
    return torch.stack(
        [
            std[0] / std[1],
            std[3] / std[2],
            corr(a, b),
            corr(d, c),
            corr(b, c),
            corr(g[..., 1:], g[..., :-1]),
            spec[radius > 0.35].mean() / spec[(radius > 0) & (radius < 0.2)].mean(),
            g.pow(4).mean() / g.square().mean().square(),
        ]
    )


def fit(clean, noisy, wb, profile):
    dx, dy = raw_pairs.shift_between(clean, noisy)
    if max(abs(dx), abs(dy)) > 32:
        raise ValueError(f"registration {dx, dy}")
    x, y = patches(clean), patches(noisy, dx, dy)
    light = x.mean((-2, -1), keepdim=True)
    valid = (light.amin((1, 2, 3)) > 0.003) & (y.amax((1, 2, 3)) < 0.93)
    busy = (x.std((-2, -1), keepdim=True) / (light + 0.005)).mean((1, 2, 3))
    ids = torch.where(valid)[0]
    ids = ids[busy[ids].argsort()[: max(2, len(ids) // 6)]]
    raw_x, raw_y = x, y
    x, y, light = x[ids], y[ids], light[ids]
    gain = (y.mean((-2, -1), keepdim=True) / light).median(0).values
    clean = x * gain
    noise = y - clean

    def sample(i, seed):
        idx = torch.arange(i, len(noise), 2)[:384]
        scene = clean[idx]
        flat_count = len(scene)
        # Transfer is a signed projection of the jointly registered high band.
        plane = raw_x[:, 1:2] * gain[1:2]
        hf = plane - torch.nn.functional.avg_pool2d(plane, 3, 1, 1)
        hf = hf[..., 2:-2, 2:-2]
        rms = hf.square().mean((1, 2, 3)).sqrt()
        level = (plane.mean((1, 2, 3)).clamp_min(0) * profile["shot"][1] + profile["read"][1] ** 2).sqrt()
        snr = rms / level.clamp_min(1e-8)
        candidates = torch.arange(i, len(plane), 2)
        strata = [candidates[(valid & (snr >= lo) & (snr < hi))[candidates]][:96] for lo, hi in ((0.5, 1.5), (6, 15))]
        indices = torch.cat(strata)
        scene = torch.cat([scene, raw_x[indices] * gain])

        def transfer(image):
            green = image[:, 1:2]
            band = (green - torch.nn.functional.avg_pool2d(green, 3, 1, 1))[..., 2:-2, 2:-2]
            return torch.stack(
                [
                    (a * b).sum() / b.square().sum().clamp_min(1e-12)
                    for a, b in zip(band.split([len(t) for t in strata]), hf[indices].split([len(t) for t in strata]))
                ]
            )

        real_transfer = transfer(raw_y[indices])
        row = {k: torch.tensor(profile[k]).float().expand(len(scene), -1) for k in ("shot", "read", "tail", "offset")}
        for key in ("row", "step"):
            row[key] = torch.full((len(scene),), profile[key])
        row["row"] = torch.full_like(
            row["row"],
            min(
                max(profile["row"] ** 2 - profile["column"] ** 2, 0) ** 0.5,
                train_raw.MOST_BANDING * np.mean(profile["read"]),
            ),
        )
        torch.manual_seed(seed)
        noisy = train_raw.pack(train_raw.made_up_noise(train_raw.unpack(scene), row, False, True, None))
        sigma = (
            (scene.clamp_min(0) * row["shot"][..., None, None] + row["read"][..., None, None].square())
            .clamp_min(1e-12)
            .sqrt()
        )
        return CapturePatches(
            scene,
            sigma,
            noisy - scene,
            moments(noise[idx]),
            noise[idx][:, 1:3].std((-1, -2)).mean(),
            flat_count,
            transfer,
            real_transfer,
            [len(t) for t in strata],
        )

    def predict(params, data):
        scene, s, z = data.scene, data.sigma, data.innovation
        count = data.flat_count
        p = torch.as_tensor(params, dtype=torch.float32)
        scale = p[[6, 7, 7, 8]].view(1, 4, 1, 1)
        residual = accelerator.cook(scene + z * scale, s * scale, wb * p[9:11], p[:6]) - scene
        return (
            moments(residual[:count]),
            residual[:count, 1:3].std((-1, -2)).mean() / data.green_std,
            data.transfer((scene + residual)[count:]),
        )

    train, test = sample(0, 37), sample(1, 71)
    scale = train.target.abs().clamp_min(0.03)

    def fun(p):
        m, r, t = predict(p, train)
        return torch.cat([(m - train.target) / scale, (r - 1).view(1) * 3, (t - train.target_transfer) * 2]).numpy()

    flat = least_squares(
        fun,
        [0.6, 0.6, 0.1, 0.1, 3, 0.2, 1.7, 1.2, 1.7, 1, 1],
        bounds=([0, 0, 0, 0, 0.8, 0, 0.4, 0.65, 0.4, 0.4, 0.4], [0.99, 0.99, 0.7, 0.7, 10, 1, 5, 2, 5, 2.5, 2.5]),
        diff_step=0.005,
        max_nfev=55,
    )

    def corrected(params, data):
        scene, s, z = data.scene, data.sigma, data.innovation
        count = data.flat_count
        result = accelerator.sensor_response(scene, z, s, wb, torch.tensor(params, dtype=scene.dtype)[None])
        residual = result[:count] - scene[:count]
        return moments(residual), data.transfer(result[count:])

    # The signed projection is affine in the noiseless correction coefficient.
    base = np.append(flat.x, 0.0)
    t0 = corrected(base, train)[1][0]
    t1 = corrected(np.append(flat.x, 1.0), train)[1][0]
    if train.texture_counts[0] >= 8 and t1 < t0 - 0.01:
        base[-1] = float(((train.target_transfer[0] - t0) / (t1 - t0)).clamp(0, 1))
    simulated, transferred = corrected(base, test)
    return dict(
        parameters=base.tolist(),
        cooking=[float((train.target[2] + train.target[3]) / 2), float(train.target[4])],
        target=test.target.tolist(),
        simulated=simulated.tolist(),
        wb=wb.flatten().tolist(),
        shift=[dx, dy],
        transfer_target=test.target_transfer.tolist(),
        transfer_sim=transferred.tolist(),
        transfer_counts=test.texture_counts,
    )


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    transfers = ["|Camera|ISO|Low SNR|High SNR|Counts|", "|---|---|---|---|---|"]
    report = [
        "# Flat-block calibration",
        "",
        "Only the three listed IR/inbi folders were opened. Disjoint alternating flat patches and independent Poisson/Tukey noise draws are used for verification. Shot and read coefficients come from the matching INBI fit. These eight metrics do not measure signal transfer.",
        "",
        "| Camera | ISO | " + " | ".join(NAMES) + " |",
        "|---|---|" + "---|" * 8,
    ]
    for camera in CAMERAS:
        folder = root / "ir" / camera / "inbi"
        fits = json.loads((Path(raw_pairs.LADDERS).parent / "noise" / "fit" / f"ir--{camera}--inbi.json").read_text())
        profiles = {r["iso"]: r for r in fits}
        clean = raw_pairs.mosaic(folder / "100.dng")
        for file in sorted(folder.glob("*.dng"), key=lambda f: int(f.stem)):
            if int(file.stem) < 3200:
                continue
            noisy = raw_pairs.mosaic(file)
            with rawpy.imread(str(file)) as raw:
                wb = torch.tensor(raw.camera_whitebalance)[[0, 2]] / raw.camera_whitebalance[1]
            row = fit(clean, noisy, wb, profiles[int(file.stem)]) | dict(camera=camera, iso=int(file.stem))
            row["noise"] = {
                k: profiles[int(file.stem)][k] for k in ("shot", "read", "offset", "tail", "row", "column", "step")
            }
            rows.append(row)
            report.append(
                f"| {camera} | {file.stem} | "
                + " | ".join(f"{t:.3f} / {s:.3f}" for t, s in zip(row["target"], row["simulated"]))
                + " |"
            )
            transfers.append(
                f"| {camera} | {file.stem} | "
                + " | ".join(
                    f"{a:.3f} / {b:.3f}" if count else "insufficient"
                    for a, b, count in zip(row["transfer_target"], row["transfer_sim"], row["transfer_counts"])
                )
                + " | "
                + str(row["transfer_counts"])
                + " |"
            )
            (out / "accelerator-calibration.md").write_text(
                "\n".join(report)
                + "\n\nCells give measured / simulated.\n\nSigned green high-band transfer on separate INBI patches, stratified by clean HF RMS / estimated noise.\n\n"
                + "\n".join(transfers)
                + "\n"
            )
            (out / "trajectory.json").write_text(json.dumps(rows, indent=2) + "\n")
            asset = [{k: r[k] for k in ("camera", "iso", "wb", "noise", "parameters", "cooking")} for r in rows]
            (out / "accelerator.json").write_text(json.dumps(asset, indent=2) + "\n")
            print(camera, file.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
