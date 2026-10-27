"""Noise floor for the principal metrics.

How far do the four principal metrics move when the pixel model does not
change at all, only the noise realisation? That spread is the floor under
any tolerance: a maa-vs-v2e difference smaller than it cannot be blamed on
a missing feature.

Takes the clean stream run_maa.py wrote, pushes it through maa's noise
model once per seed, and scores every noisy stream against the clean one
and against each other. Both the sensor (which pixels are hot) and the
noise realisation change with the seed, so this is "several cameras of the
same model", the wider and more honest spread. --fixed-sensor holds the hot
pixels and varies only the realisation.

    python experiments/reproduce_v2e/noise_floor.py                 # seeds 0..4
    python experiments/reproduce_v2e/noise_floor.py --seeds 0 1 2 3 4 5 6 7

Writes out/noise_floor.md.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_events, load_meta  # noqa: E402
from diff import on_frame_instant, per_pixel  # noqa: E402

from maa import apply_noise, make_hot_p  # noqa: E402


def principal(A, B, shape, fps):
    """The four principal metrics of stream B against reference stream A."""
    cA, cB = per_pixel(A[0], A[1], shape), per_pixel(B[0], B[1], shape)
    return {
        "count ratio": len(B[2]) / max(len(A[2]), 1),
        "ON share": float((B[3] > 0).mean()),
        "per-pixel corr": float(np.corrcoef(cA.ravel(), cB.ravel())[0, 1]),
        "on frame instants": float(on_frame_instant(B[2], fps).mean()),
    }


def noisy_stream(clean, seed, args, *, sensor_shape, duration):
    sensor_seed = args.sensor_seed if args.fixed_sensor else seed
    rng_sensor = np.random.default_rng(sensor_seed)
    xs_hot, ys_hot, hot_rates = make_hot_p(rng_sensor, args.bg_rate, sensor_shape,
                                           hot_fraction=args.hot_fraction)
    rng_noise = np.random.default_rng(seed + 100)
    return apply_noise(
        *clean, rng_noise,
        bg_rate=args.bg_rate, xs_hot=xs_hot, ys_hot=ys_hot, hot_rates=hot_rates,
        sigma=args.jitter_sigma, refractory_dt=args.refractory_dt,
        sensor_shape=sensor_shape, duration=duration,
    )


def table(title, rows, keys):
    lines = [f"**{title}**", "", "| pair | " + " | ".join(keys) + " |",
             "|---|" + "---|" * len(keys)]
    for name, m in rows:
        lines.append(f"| {name} | " + " | ".join(f"{m[k]:.4f}" for k in keys) + " |")
    if len(rows) > 1:
        lo = {k: min(m[k] for _, m in rows) for k in keys}
        hi = {k: max(m[k] for _, m in rows) for k in keys}
        lines.append("| **min** | " + " | ".join(f"{lo[k]:.4f}" for k in keys) + " |")
        lines.append("| **max** | " + " | ".join(f"{hi[k]:.4f}" for k in keys) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean", type=Path, default=OUT / "maa_events.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fixed-sensor", action="store_true",
                    help="same hot pixels every seed; vary only the realisation")
    ap.add_argument("--sensor-seed", type=int, default=0)
    ns = ap.add_argument_group("noise knobs (run_maa.py --noise defaults)")
    ns.add_argument("--bg-rate", type=float, default=0.1)
    ns.add_argument("--hot-fraction", type=float, default=0.007)
    ns.add_argument("--jitter-sigma", type=float, default=0.002)
    ns.add_argument("--refractory-dt", type=float, default=0.005)
    args = ap.parse_args()

    meta = load_meta(args.clean)
    fps, shape, T = meta["fps"], tuple(meta["shape"]), meta["n_frames"]
    duration = (T - 1) / fps
    clean = load_events(args.clean)
    keys = ["count ratio", "ON share", "per-pixel corr", "on frame instants"]

    streams = {}
    for seed in args.seeds:
        streams[seed] = noisy_stream(clean, seed, args, sensor_shape=shape, duration=duration)
        print(f"seed {seed}: {len(streams[seed][0])} events", file=sys.stderr)

    vs_clean = [(f"clean vs seed {s}", principal(clean, streams[s], shape, fps))
                for s in args.seeds]
    vs_each = [(f"seed {a} vs seed {b}", principal(streams[a], streams[b], shape, fps))
               for a, b in itertools.combinations(args.seeds, 2)]
    clean_row = [("clean vs clean", principal(clean, clean, shape, fps))]

    md = "\n\n".join([
        f"# noise floor\n\n{len(clean[0])} clean events, {shape[0]}x{shape[1]} @ {fps:g} fps, "
        f"{T} frames; noise: bg {args.bg_rate}, hot {args.hot_fraction}, "
        f"jitter {args.jitter_sigma}, refractory {args.refractory_dt}; "
        f"sensor {'fixed' if args.fixed_sensor else 'varies with seed'}.",
        table("reference", clean_row, keys),
        table("noisy against clean (noise model on vs off)", vs_clean, keys),
        table("noisy against noisy (camera to camera)", vs_each, keys),
    ])
    print(md)
    (OUT / "noise_floor.md").write_text(md + "\n")
    print(f"\nwrote {OUT / 'noise_floor.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
