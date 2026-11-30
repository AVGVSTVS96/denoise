"""The whitened residual's local autocorrelation, less the camera's own (fable-stage2-texture-breakthrough §2.6).

verify_raw's whitener undoes correlation inside a 2x2 cell; a camera that cooks its raw also correlates
neighbours across cells, so on a plain wall the whitened residual u = W(y - mosaic(x0)) still reads
+0.1 at one-pixel lags and its variance is off by 5 to 10%. Every statistic read off u has to subtract
that first.

planes() gives, at every pixel, u times u moved by each of the 40 lags within 5 px (one of each +-
pair) and u squared less 1, pooled over a Gaussian bell of 8 px and of 20 px: 82 planes. Each is less
the camera's value there and over its spread under white noise, so pure camera noise reads Normal(0, 1)
in every plane.

The camera's value at each lag is fitted per ISO on flat windows of the chart, one number a lag:

    uv run noise_acf.py calibrate --weights .../v2-s1-pilot/joint.pth --out .../exp1-split

fits on every two of the three flat cuts, checks on the third, writes the pre-flight table, and saves
the fit on all three to noise_acf.json.
"""

import argparse
import json
import math
import pathlib

import torch

import verify_raw as vr

LAGS = tuple((0, dx) for dx in range(1, 6)) + tuple(
    (dy, dx) for dy in range(1, 6) for dx in range(-5, 6) if dy * dy + dx * dx <= 25
)
POOLS = (8.0, 20.0)
FLATS = (("grey wall 2", 31, 128, 128), ("grey wall 1", 22, 256, 128), ("dark card", 21, 256, 64))
TABLE = pathlib.Path(__file__).parent / "noise_acf.json"


def whitened(y, x0, noise):
    """The whitened residual u (H, W) of a mosaic y (H, W) against camera RGB x0 (3, H, W)."""
    m0 = vr.pack(vr.mosaic(x0.double()))
    return vr.unpack(noise.whitener(m0)(vr.pack(y.double()) - m0))


def products(u):
    """u times u moved by each lag, then u squared less 1: (41, H, W)."""
    return torch.stack([u * torch.roll(u, lag, (-2, -1)) for lag in LAGS] + [u * u - 1])


def spread(pool):
    """The spread of each pooled product under white noise: one over the root of the bell's 4 pi pool^2 samples."""
    samples = 4 * math.pi * pool**2
    return torch.tensor([samples**-0.5] * len(LAGS) + [(2 / samples) ** 0.5], dtype=torch.float64)


@torch.no_grad()
def planes(u, camera=None, scale=1.0, pools=POOLS):
    """The 41 pooled products per pool (41 * len(pools), H, W), less scale times the camera's row
    (41 values) and over their spread. scale is 1/2 on a split half, whose noise is half the
    camera's and half drawn."""
    raw = products(u)
    if camera is not None:
        raw = raw - scale * torch.as_tensor(camera, dtype=raw.dtype).view(-1, 1, 1)
    return torch.cat([vr.blur(raw, pool) / spread(pool).view(-1, 1, 1) for pool in pools])


def fit(regions):
    """The camera's row, the mean of each product over flat regions (41, h, w) cut from whole windows."""
    return torch.cat([raw.flatten(1) for raw in regions], 1).mean(1).tolist()


def flatness(stack, pools=POOLS):
    """What a flat region's planes read: per pool, the median chi-square z over the 40 lags (Fable's
    §2.6 number), and the largest and the mean size of any plane's mean."""
    per = len(LAGS) + 1
    out = {}
    for at, pool in enumerate(pools):
        lags = stack[at * per : at * per + len(LAGS)]
        z = (lags.square().sum(0) - len(LAGS)) / (2 * len(LAGS)) ** 0.5
        means = stack[at * per : (at + 1) * per].mean((-1, -2))
        out[int(pool)] = {
            "chi_z": z.median().item(),
            "worst_mean": means.abs().max().item(),
            "mean_size": means.abs().mean().item(),
            "lag0": means[-1].item(),
        }
    return out


def calibrate(args):
    torch.set_grad_enabled(False)
    import split_eval

    split_eval.on_cpu()
    data = split_eval.Chart(args.camera)
    base = split_eval.Base(args.weights, args.name, pathlib.Path(args.out) / "cache")
    table = json.loads(TABLE.read_text()) if TABLE.exists() else {}
    rows, saved, apart = [], {}, {}
    for iso in args.isos:
        noise = data.noise(iso)
        y = data.real(iso, [w for _, w, _, _ in FLATS])
        x0 = base.render(f"{iso}-flats", y, data.mean(iso))
        cut = lambda plane, x, top: plane[..., top : top + vr.SIDE, x : x + vr.SIDE]
        us = [whitened(y[i], x0[i], noise) for i in range(len(FLATS))]
        regions = [cut(products(u), x, top) for u, (_, _, x, top) in zip(us, FLATS)]
        for held, (u, (label, _, x, top)) in enumerate(zip(us, FLATS)):
            camera = fit([r for j, r in enumerate(regions) if j != held])
            read = lambda stack: stack[..., top + 16 : top + 112, x + 16 : x + 112]
            before, after = flatness(read(planes(u))), flatness(read(planes(u, camera)))
            rows.append({"iso": iso, "flat": label, "before": before, "after": after})
        saved[str(iso)] = fit(regions)
        between = torch.tensor([fit([r]) for r in regions]).std(0)
        apart[iso] = {int(p): (between / spread(p)).max().item() for p in POOLS}
    table[args.camera] = {"base": args.name, "lags": [list(lag) for lag in LAGS], "isos": saved}
    TABLE.write_text(json.dumps(table, indent=1))
    passes = {p: all(abs(r["after"][p]["chi_z"]) <= 1 and r["after"][p]["worst_mean"] <= 1 for r in rows) for p in rows[0]["after"]}
    passed = all(passes.values())
    lines = [
        f"# Camera noise autocorrelation pre-flight, {args.camera}, base {args.name}",
        "",
        "Each flat is checked on a fit to the other two. chi z: median chi-square z over the 40 lags",
        "(Fable §2.6 read +1.2 to +3.5 before). worst: the largest |mean| of any of the 41 planes, in null spreads.",
        "",
        "| ISO | flat | pool | chi z before | chi z after | worst before | worst after | lag 0 before | lag 0 after |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for p in r["after"]:
            b, a = r["before"][p], r["after"][p]
            lines.append(
                f"| {r['iso']} | {r['flat']} | {p} px | {b['chi_z']:+.2f} | {a['chi_z']:+.2f} | {b['worst_mean']:.2f} | "
                f"{a['worst_mean']:.2f} | {b['lag0']:+.2f} | {a['lag0']:+.2f} |"
            )
    lines += ["", "Gate, every chi z and every plane mean within ±1 after:", ""]
    lines += [f"- {p} px bell: **{'PASS' if ok else 'FAIL'}**" for p, ok in passes.items()]
    lines += ["", "How far apart the three flats' own camera values are, the largest over the 41 lags, in null spreads:", ""]
    lines += [f"- ISO {iso}: " + ", ".join(f"{p} px {v:.2f}" for p, v in by.items()) for iso, by in apart.items()]
    lines += [""]
    report = "\n".join(lines)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"acf-preflight-{args.name}.md").write_text(report)
    (out / f"acf-preflight-{args.name}.json").write_text(json.dumps(rows, indent=1))
    print(report)
    return passed


def camera_row(camera, iso):
    """The saved row of 41 values for a camera at an ISO."""
    return json.loads(TABLE.read_text())[camera]["isos"][str(iso)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("calibrate", help="fit the camera's noise autocorrelation on chart flats and check it")
    one.add_argument("--camera", default="gr3x")
    one.add_argument("--isos", type=int, nargs="+", default=[12800, 25600])
    one.add_argument("--weights", required=True)
    one.add_argument("--name", required=True, help="the base's name, for the cache and the table")
    one.add_argument("--out", default="/srv/sn850x/bassim/denoise/v2-research/exp1-split")
    args = parser.parse_args()
    raise SystemExit(0 if calibrate(args) else 1)


if __name__ == "__main__":
    main()
