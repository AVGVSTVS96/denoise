"""Independent GR IIIx preflight and real-picture kill metrics."""

import numpy as np
import torch

import bench_raw
import train_raw
import verify_raw as vr
from tex_detailer import features, fit_null


@torch.no_grad()
def chart(base, detail=None):
    device = next(base.parameters()).device
    clean_up = train_raw.cleaner(base.to(memory_format=torch.channels_last))
    with np.load(bench_raw.BENCH / "gr3x.npz") as data:
        indices = [31, 22, 21, 18]
        frames = torch.from_numpy(data["frames"][:, indices].astype("float32"))
        twins = torch.from_numpy(data["twins"][:, indices].astype("float32"))
        isos, means = data["isos"].tolist(), data["means"].tolist()
        wb, matrix = (torch.from_numpy(data[key]).float() for key in ("wb", "matrix"))
        exposure = 0.108 / bench_raw.develop(torch.from_numpy(data["frames"][0].astype("float32")), wb, matrix).median()
    results = {}
    for iso in (12800, 25600):
        k = isos.index(iso)
        # Calibrate on the bottom 192 rows only. Evaluated flat cuts end at row 256.
        clean = twins[k, :3, -192:]
        calibration = frames[k + 1, :3, -192:]
        camera = vr.Noise.measured(calibration, clean)
        unit = vr.unpack(camera.whitener(vr.pack(clean))(vr.pack(calibration - clean)))
        null = fit_null(unit)
        for name, (index, y, x, side) in (train_raw.FLAT_CUTS | {"fabric": (18, 96, 320, 128)}).items():
            if name == "fabric" and (detail is None or iso != 12800):
                continue
            raw = frames[k + 1, indices.index(index)][None].to(device)
            x0 = clean_up(raw, means[k]).float()
            gen = torch.Generator(device=device).manual_seed(iso + index)
            z = torch.randn(1, 4, raw.size(-2) // 2, raw.size(-1) // 2, generator=gen, device=device)
            planes = features(x0, raw, [camera], [null], z)
            inside = planes[:, 16:98, y // 2 : (y + side) // 2, x // 2 : (x + side) // 2].mean((0, 2, 3))
            abs_in = inside.abs()
            row = {
                "rms_plane_mean": inside.square().mean().sqrt().item(),
                "p90_abs_plane_mean": abs_in.quantile(0.90).item(),
                "max_abs_plane_mean": abs_in.max().item(),
                "worst_plane": abs_in.argmax().item(),
            }
            if detail is not None:
                output, gate = detail.forward_with_gate(planes, x0, 1.0)
                row["gate_mean"] = gate[..., y // 2 : (y + side) // 2, x // 2 : (x + side) // 2].mean().item()
                pictures = torch.cat([x0, output]).cpu()
                shown = (bench_raw.develop(pictures, wb, matrix) * exposure).clamp(0, 1).pow(1 / 2.2)
                bands = vr.luma_fine(shown[..., y : y + side, x : x + side])
                baseline, output = bands.square().mean((-2, -1)).sqrt().tolist()
                row.update(base=baseline, out=output)
            results[f"{iso}/{name}"] = row
    return results
