"""Alpha sweep: how much leak should reconstruct() carry?

PLUMBING (Claude-written). reconstruct(alpha=0) is pure integration and
drifts under noise; alpha>0 leaks toward zero, which bounds the drift but
also forgets real scene changes. Somewhere between is a best alpha, and it
should depend on how noisy the sensor is. This script measures that.

Setup
    frames -> simulate() -> ONE clean event stream, frozen
           -> noise()   -> one noisy stream per background rate
           -> reconstruct(alpha) for every alpha in the ladder
    score = RMSE against ground truth, where ground truth is the change in
    log intensity since frame 0, log(I_t + eps) - log(I_0 + eps), with the
    same eps simulate() uses. That is exactly what the events encode, and it
    shares reconstruct()'s zero (untouched pixel = no change), so no offset
    is fitted.

Two seeds, on purpose. --sensor-seed draws which pixels are hot; it is
re-seeded identically at every noise level, so the sweep watches ONE sensor
get noisier rather than a different sensor per row. --noise-seed draws the
noise realisation.

Run
    python experiments/alpha_sweep/sweep.py                # synthetic scene
    python experiments/alpha_sweep/sweep.py --input data/clip.mp4 --max-frames 60

Writes results/alpha_sweep.png and experiments/alpha_sweep/sweep.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
from demo import parse_crop, read_frames  # noqa: E402  clip decoding, shared with the demo

from maa import apply_noise, make_hot_p, reconstruct, simulate  # noqa: E402

EPS = 1e-6      # simulate.py's log epsilon; ground truth must use the same one
OUT_PNG = REPO / "results" / "alpha_sweep.png"
OUT_CSV = Path(__file__).resolve().parent / "sweep.csv"

ALPHAS = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]   # 1/s
LEVELS = [0.03, 0.1, 0.3, 1, 3, 10]                                 # bg events / px / s


# --- scene -----------------------------------------------------------------
def synthetic_scene(fps=240.0, seconds=2.0, h=64, w=96, stop_at=1.2):
    """A soft bright blob crossing a left-dark/right-light background, then
    holding still for the rest of the clip.

    Soft edges so the per-frame log change stays under one threshold most of
    the time: simulate() emits one event per crossing per frame and snaps the
    reference to the current value, so a hard edge that jumps several C in
    one frame loses all but one C. That loss is a simulate() property (the
    multi-event item on the README board), not something alpha can fix, and
    it would swamp the sweep.

    The still phase is the interesting half. With no leak, any change in the
    reconstruction there is drift. With a leak, the blob fades although the
    scene has not changed.
    """
    T = int(round(fps * seconds))
    yy, xx = np.mgrid[0:h, 0:w]
    background = 0.15 + 0.35 * (xx / (w - 1))
    sigma = h / 8
    x0, x1 = 2 * sigma, w - 2 * sigma
    frames = np.empty((T, h, w))
    for k in range(T):
        u = min(k / fps, stop_at) / stop_at
        cx, cy = x0 + (x1 - x0) * u, h / 2
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        frames[k] = background + 0.7 * blob
    return frames, fps


def ground_truth(frames):
    """log-intensity change since frame 0, one map per transition."""
    L = np.log(frames + EPS)
    return L[1:] - L[0]


# --- pipeline --------------------------------------------------------------
def add_noise(clean, bg_rate, *, sensor_shape, duration, sensor_seed, noise_seed,
              sigma, refractory_dt, hot_fraction):
    rng_sensor = np.random.default_rng(sensor_seed)
    xs_hot, ys_hot, hot_rates = make_hot_p(rng_sensor, bg_rate, sensor_shape,
                                           hot_fraction=hot_fraction)
    rng_noise = np.random.default_rng(noise_seed)
    return apply_noise(
        *clean, rng_noise,
        bg_rate=bg_rate, xs_hot=xs_hot, ys_hot=ys_hot, hot_rates=hot_rates,
        sigma=sigma, refractory_dt=refractory_dt,
        sensor_shape=sensor_shape, duration=duration,
    )


def rmse_curve(L_hat, truth):
    """Per-frame RMSE over the sensor, and the RMSE over everything."""
    sq = (L_hat - truth) ** 2
    return np.sqrt(sq.mean(axis=(1, 2))), float(np.sqrt(sq.mean()))


def sweep(frames, fps, args):
    T, H, W = frames.shape
    sensor_shape = (H, W)
    duration = (T - 1) / fps            # last event lands at (T-1)/fps
    truth = ground_truth(frames)

    clean = simulate(frames, fps=fps, threshold_c=args.threshold)
    print(f"{T} frames {H}x{W} @ {fps:g} fps, {duration:.2f} s, "
          f"{len(clean[0])} clean events")

    zeros_curve, zeros_total = rmse_curve(np.zeros_like(truth), truth)
    print(f"  all-zero output scores rmse {zeros_total:.3f}; anything above it is worse "
          f"than not reconstructing")
    rows, curves = [], {"zeros": zeros_curve}
    for bg_rate in [None] + args.levels:
        if bg_rate is None:
            events, label = clean, "clean"
        else:
            events = add_noise(
                clean, bg_rate, sensor_shape=sensor_shape, duration=duration,
                sensor_seed=args.sensor_seed, noise_seed=args.noise_seed,
                sigma=args.jitter_sigma, refractory_dt=args.refractory_dt,
                hot_fraction=args.hot_fraction,
            )
            label = f"bg {bg_rate:g}"
        t0 = time.perf_counter()
        for alpha in args.alphas:
            L_hat = np.asarray(reconstruct(
                *events, sensor_shape=sensor_shape, duration=duration,
                threshold_c=args.threshold, out_fps=fps, alpha=alpha,
            ))
            assert L_hat.shape == truth.shape, (L_hat.shape, truth.shape)
            curve, total = rmse_curve(L_hat, truth)
            rows.append({"bg_rate": "" if bg_rate is None else bg_rate,
                         "alpha": alpha, "rmse": total, "n_events": len(events[0])})
            curves[(bg_rate, alpha)] = curve
        best = min((r for r in rows if r["bg_rate"] == ("" if bg_rate is None else bg_rate)),
                   key=lambda r: r["rmse"])
        print(f"  {label:>8}: {len(events[0]):7d} events, "
              f"best alpha {best['alpha']:>5g} (rmse {best['rmse']:.3f}), "
              f"alpha=0 rmse {rows[-len(args.alphas)]['rmse']:.3f}, "
              f"{time.perf_counter() - t0:.1f} s")
    return rows, curves, duration


# --- figure ----------------------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#184f95", "#0d366b"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def plot(rows, curves, duration, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = args.levels
    ramp = RAMP[-len(levels):] if len(levels) <= len(RAMP) else RAMP
    fig, (ax_u, ax_t) = plt.subplots(
        1, 2, figsize=(10, 3.9), dpi=200, facecolor=SURFACE,
        gridspec_kw={"width_ratios": [1.15, 1]})

    # Panel A: RMSE against alpha, one curve per noise level.
    by_level = {}
    for r in rows:
        by_level.setdefault(r["bg_rate"], []).append((r["alpha"], r["rmse"]))
    clean = by_level.get("")
    if clean:
        a, e = zip(*clean)
        ax_u.plot(a, e, color=MUTED, linewidth=1.2, label="no noise")
    zeros_total = float(np.sqrt((curves["zeros"] ** 2).mean()))
    ax_u.axhline(zeros_total, color=AXIS, linewidth=0.9, label="output all zeros")
    best_alpha = {}
    for colour, lvl in zip(ramp, levels):
        a, e = zip(*by_level[lvl])
        ax_u.plot(a, e, color=colour, linewidth=1.6, marker="o", markersize=3.5,
                  markeredgecolor=SURFACE, markeredgewidth=0.8,
                  label=f"{lvl:g} bg ev/px/s")
        k = int(np.argmin(e))
        best_alpha[lvl] = a[k]
        ax_u.plot(a[k], e[k], marker="o", markersize=7, color=colour,
                  markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax_u.set_xscale("symlog", linthresh=args.alphas[1] if len(args.alphas) > 1 else 1,
                    base=2, linscale=0.6)
    ticks = [0] + [t for t in (0.25, 1, 4, 16, 64, 256) if t <= max(args.alphas)]
    ax_u.set_xticks(ticks)
    ax_u.set_xticklabels([f"{t:g}" for t in ticks])
    ax_u.set_yscale("log")
    ax_u.set_xlabel("leak rate alpha (1/s)")
    ax_u.set_ylabel("RMSE vs true log-intensity change")
    ax_u.set_title("Best leak rises with noise", fontsize=10, loc="left")
    ax_u.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower right", ncol=2)
    style(ax_u)

    # Panel B: error over time at one noise level, three alphas.
    lvl = args.trace_level if args.trace_level in levels else levels[len(levels) // 2]
    picks = [(0, MUTED, "alpha = 0, no leak"),
             (best_alpha[lvl], BLUE, f"alpha = {best_alpha[lvl]:g}, best here"),
             (max(args.alphas), ORANGE, f"alpha = {max(args.alphas):g}, too much")]
    n = len(curves["zeros"])
    t = np.arange(1, n + 1) * duration / n
    ax_t.plot(t, curves["zeros"], color=AXIS, linewidth=0.9, label="output all zeros")
    for alpha, colour, label in picks:
        ax_t.plot(t, curves[(lvl, alpha)], color=colour, linewidth=1.6, label=label)
    if args.stop_at is not None and args.input is None:
        ax_t.axvline(args.stop_at, color=AXIS, linewidth=0.8)
        ax_t.text(args.stop_at, ax_t.get_ylim()[1], " motion stops", color=MUTED,
                  fontsize=7.5, va="top", ha="left")
    ax_t.set_xlabel("time (s)")
    ax_t.set_ylabel("RMSE per frame")
    ax_t.set_title(f"Error over time at {lvl:g} bg ev/px/s", fontsize=10, loc="left")
    ax_t.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
    style(ax_t)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor=SURFACE)
    print(f"wrote {OUT_PNG}")
    return best_alpha


def write_csv(rows):
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bg_rate", "alpha", "rmse", "n_events"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_CSV}")


# --- cli -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", type=Path, default=None,
                    help="a clip; default is the synthetic scene")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--crop", type=str, default=None)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--levels", type=float, nargs="+", default=LEVELS,
                    help="background rates, events/px/s; hot pixels scale with it")
    ap.add_argument("--trace-level", type=float, default=0.3,
                    help="which level the time panel shows")
    ap.add_argument("--hot-fraction", type=float, default=0.007,
                    help="share of pixels that are hot; 0 isolates background activity")
    ap.add_argument("--sensor-seed", type=int, default=0, help="which pixels are hot")
    ap.add_argument("--noise-seed", type=int, default=1, help="the noise realisation")
    ap.add_argument("--jitter-sigma", type=float, default=0.0005,
                    help="s; keep well under the frame interval")
    ap.add_argument("--refractory-dt", type=float, default=0.001,
                    help="s; must stay under the frame interval or it eats real events")
    ap.add_argument("--stop-at", type=float, default=1.2,
                    help="synthetic scene: when the blob stops moving, s")
    args = ap.parse_args()

    if args.input is None:
        frames, fps = synthetic_scene(stop_at=args.stop_at)
    else:
        frames, fps = read_frames(args.input, args.max_frames, start=args.start_frame,
                                  scale=args.scale, crop=parse_crop(args.crop))
    rows, curves, duration = sweep(frames, fps, args)
    write_csv(rows)
    best = plot(rows, curves, duration, args)
    print("best alpha per level:", {f"{k:g}": f"{v:g}" for k, v in best.items()})


if __name__ == "__main__":
    main()
