"""Diff two event streams simulated from the same frames.

Candidate metrics only. Which of them count, and what "matches" means, is
the owner's call (see README.md); this prints them all so there is
something to argue about.

    python experiments/reproduce_v2e/diff.py                # out/maa_events.npz vs out/v2e_events.npz
    python experiments/reproduce_v2e/diff.py --b out/maa_events_noisy.npz --label-b "maa+noise"

Writes out/diff.md (the table) and out/diff.png (four panels).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_events, load_meta, read_frames_png  # noqa: E402
from tolerances import report  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
BLUE, ORANGE = "#2a78d6", "#eb6834"          # slot 1 = A (maa), slot 2 = B (v2e), fixed


def per_pixel(xs, ys, shape):
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (ys, xs), 1)
    return counts


def per_frame(ts, fps, n_frames):
    """Events per frame interval; interval k covers ((k-1)/fps, k/fps]."""
    k = np.ceil(ts * fps - 1e-9).astype(int)
    return np.bincount(np.clip(k, 0, n_frames), minlength=n_frames + 1)[: n_frames + 1]


def on_frame_instant(ts, fps, tol=1e-6):
    return np.abs(ts * fps - np.round(ts * fps)) < tol * fps


def by_intensity(xs, ys, mean_frame, duration, bins=10):
    """events / px / s in each decile of the pixel's mean source intensity."""
    edges = np.quantile(mean_frame, np.linspace(0, 1, bins + 1))
    edges[-1] += 1e-9
    which = np.digitize(mean_frame, edges[1:-1])
    counts = per_pixel(xs, ys, mean_frame.shape)
    rate = np.array([counts[which == b].sum() / max((which == b).sum(), 1) / duration
                     for b in range(bins)])
    return edges, rate


def summarise(name, xs, ys, ts, ps, meta, frames):
    fps, (H, W), T = meta["fps"], meta["shape"], meta["n_frames"]
    duration = (T - 1) / fps
    n = len(ts)
    return {
        "stream": name,
        "events": n,
        "ON share": (ps > 0).mean() if n else float("nan"),
        "events/px/s": n / (H * W) / duration,
        "pixels touched": (per_pixel(xs, ys, (H, W)) > 0).mean(),
        "on frame instants": on_frame_instant(ts, fps).mean() if n else float("nan"),
        "t first": ts.min() if n else float("nan"),
        "t last": ts.max() if n else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", type=Path, default=OUT / "maa_events.npz")
    ap.add_argument("--b", type=Path, default=OUT / "v2e_events.npz")
    ap.add_argument("--label-a", default="maa")
    ap.add_argument("--label-b", default="v2e")
    ap.add_argument("--frames", type=Path, default=OUT / "frames")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pass", dest="pass_name", choices=["match", "noisy"], default="match",
                    help="which comparison this is; picks which tolerances apply")
    args = ap.parse_args()

    meta = load_meta(args.a)
    fps, (H, W), T = meta["fps"], meta["shape"], meta["n_frames"]
    duration = (T - 1) / fps
    frames = read_frames_png(args.frames)
    mean_frame = frames.mean(axis=0)
    A, B = load_events(args.a), load_events(args.b)

    rows = [summarise(args.label_a, *A, meta, frames), summarise(args.label_b, *B, meta, frames)]
    cA, cB = per_pixel(A[0], A[1], (H, W)), per_pixel(B[0], B[1], (H, W))
    fA, fB = per_frame(A[2], fps, T), per_frame(B[2], fps, T)
    both = (cA > 0) & (cB > 0)
    pair = {
        "count ratio B/A": len(B[2]) / max(len(A[2]), 1),
        "per-pixel count corr": float(np.corrcoef(cA.ravel(), cB.ravel())[0, 1]),
        "per-frame count corr": float(np.corrcoef(fA, fB)[0, 1]),
        "pixels in A only": float(((cA > 0) & ~(cB > 0)).mean()),
        "pixels in B only": float((~(cA > 0) & (cB > 0)).mean()),
        "pixels in both": float(both.mean()),
    }

    # table
    keys = [k for k in rows[0] if k != "stream"]
    lines = ["| metric | " + " | ".join(r["stream"] for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for k in keys:
        cells = [f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for r in rows]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "| pair metric | value |", "|---|---|"]
    lines += [f"| {k} | {v:.4g} |" for k, v in pair.items()]
    verdict = report(
        measured={"count ratio": pair["count ratio B/A"],
                  "ON share": rows[1]["ON share"],
                  "per-pixel corr": pair["per-pixel count corr"],
                  "on frame instants": rows[1]["on frame instants"]},
        reference={"ON share": rows[0]["ON share"],
                   "on frame instants": rows[0]["on frame instants"]},
        pass_name=args.pass_name,
    )
    md = verdict + "\n\n" + "\n".join(lines)
    print(md)
    (args.out / "diff.md").write_text(md + "\n")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    # Sensor frames are wide (the demo crop is 3.4:1), so the three maps stack
    # vertically at full width under the two line panels.
    # Colourbars get their own narrow column so they do not shrink the maps.
    fig = plt.figure(figsize=(11, 11), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.3, 1, 1, 1], width_ratios=[1, 1, 1, 0.04],
                          hspace=0.45, wspace=0.3)
    ax_t = fig.add_subplot(gs[0, :2])
    ax_i = fig.add_subplot(gs[0, 2:])
    ax_a = fig.add_subplot(gs[1, :3])
    ax_b = fig.add_subplot(gs[2, :3])
    ax_d = fig.add_subplot(gs[3, :3])
    cax_ab = fig.add_subplot(gs[1:3, 3])
    cax_d = fig.add_subplot(gs[3, 3])

    k = np.arange(T + 1) / fps
    ax_t.plot(k, fA, color=BLUE, linewidth=1.5, label=args.label_a)
    ax_t.plot(k, fB, color=ORANGE, linewidth=1.5, label=args.label_b)
    ax_t.set_xlabel("time (s)")
    ax_t.set_ylabel("events per frame interval")
    ax_t.set_title("Events over time", fontsize=10, loc="left")
    ax_t.legend(frameon=False, fontsize=8, labelcolor=INK2)

    eA, rA = by_intensity(A[0], A[1], mean_frame, duration)
    eB, rB = by_intensity(B[0], B[1], mean_frame, duration)
    mid = 0.5 * (eA[1:] + eA[:-1])
    ax_i.plot(mid, rA, color=BLUE, linewidth=1.5, marker="o", markersize=3.5,
              markeredgecolor=SURFACE, label=args.label_a)
    ax_i.plot(mid, rB, color=ORANGE, linewidth=1.5, marker="o", markersize=3.5,
              markeredgecolor=SURFACE, label=args.label_b)
    ax_i.set_xlabel("pixel mean intensity (decile centres)")
    ax_i.set_ylabel("events / px / s")
    ax_i.set_title("Rate against brightness", fontsize=10, loc="left")
    ax_i.legend(frameon=False, fontsize=8, labelcolor=INK2)

    vmax = max(cA.max(), cB.max(), 1)
    for ax, c, label in ((ax_a, cA, args.label_a), (ax_b, cB, args.label_b)):
        im = ax.imshow(c, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{label}: events per pixel", fontsize=10, loc="left")
    cb = fig.colorbar(im, cax=cax_ab)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    d = cB - cA
    lim = max(abs(d).max(), 1)
    im = ax_d.imshow(d, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ax_d.set_title(f"{args.label_b} minus {args.label_a}", fontsize=10, loc="left")
    cb = fig.colorbar(im, cax=cax_d)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    for ax in (ax_t, ax_i):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)
    for ax in (ax_a, ax_b, ax_d):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(args.out / "diff.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out / 'diff.md'} and {args.out / 'diff.png'}")


if __name__ == "__main__":
    main()
