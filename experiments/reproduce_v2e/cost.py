"""Price the live candidates: does the difference change the reconstruction?

PLUMBING (Claude-written). A metric beyond tolerance says the two streams
differ. This says whether the difference is worth building for, by rebuilding
the scene from each stream and scoring against the source video.

Ground truth is the change in log intensity since frame 0, taken from the
same PNGs both simulators read, with simulate.py's eps. That is what the
events encode, and it shares reconstruct()'s zero, so no offset is fitted.

Three streams, which separate emission from timing:

    maa            as emitted: one event per full C crossed, spread evenly
                   across the interval (one event per crossing, stamped on
                   the frame boundary, before 2026-12-10)
    v2e snapped    v2e's events with timestamps snapped to the frame they
                   fall in, so its emission survives and its sub-frame
                   timing does not
    v2e            as emitted

maa against v2e-snapped is what still separates the two emitters (on the
September run, multi-event emission; since 2026-12-10, mainly v2e's
lin_log curve in the darks). v2e-snapped against v2e is the cost of v2e's
sub-frame timing alone. At frame-rate reconstruction every event inside an
interval lands in the same output frame, so timing within an interval is
nearly invisible here, for maa's spread as much as for v2e's.

    python experiments/reproduce_v2e/cost.py
    python experiments/reproduce_v2e/cost.py --alphas 0 1 2

Writes out/cost.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_events, load_meta, read_frames_png  # noqa: E402

from maa import reconstruct  # noqa: E402

EPS = 1e-6      # simulate.py's log epsilon; ground truth must use the same one


def snap(ts, fps):
    """Move each timestamp to the end of the frame interval it falls in.

    maa stamps an event from transition k at (k+1)/fps, so interval
    ((k)/fps, (k+1)/fps] maps to (k+1)/fps. ceil does exactly that, with a
    nudge so a timestamp already sitting on a boundary stays put.
    """
    return np.ceil(ts * fps - 1e-9) / fps


def magnitude_slope(events, truth_end, sensor_shape, threshold_c):
    """How much of the true log change the stream carries, as a gain.

    Sum every event's +-C per pixel over the whole clip and regress that on
    the true log change from the first frame to the last. 1.0 means the
    stream carries the full amplitude. Below 1.0 means it is systematically
    shrunk toward zero. One event per crossing with the reference snapped to
    the current value (maa before 2026-12-10) gave 0.45 on the headline
    window, because the part of a jump beyond the first threshold was thrown
    away. Stepping the reference keeps it, and what is left below 1.0 is the
    leftover under C that each pixel still holds when the clip ends, which
    mostly sits on the start side of the brightness.
    """
    net = np.zeros(sensor_shape)
    np.add.at(net, (events[1], events[0]), events[3] * threshold_c)
    slope = float(np.polyfit(truth_end.ravel(), net.ravel(), 1)[0])
    return slope, float(np.sqrt(((net - truth_end) ** 2).mean()))


def score(events, truth, *, sensor_shape, duration, threshold_c, out_fps, alpha):
    L = np.asarray(reconstruct(*events, sensor_shape=sensor_shape, duration=duration,
                               threshold_c=threshold_c, out_fps=out_fps, alpha=alpha))
    assert L.shape == truth.shape, (L.shape, truth.shape)
    return float(np.sqrt(((L - truth) ** 2).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--maa", type=Path, default=OUT / "maa_events.npz")
    ap.add_argument("--v2e", type=Path, default=OUT / "v2e_events.npz")
    ap.add_argument("--frames", type=Path, default=OUT / "frames")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 6.283])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    meta = load_meta(args.maa)
    fps, shape, T, c = meta["fps"], tuple(meta["shape"]), meta["n_frames"], meta["threshold"]
    duration = (T - 1) / fps
    frames = read_frames_png(args.frames)
    L = np.log(frames + EPS)
    truth = L[1:] - L[0]

    A = load_events(args.maa)
    B = load_events(args.v2e)
    Bs = (B[0], B[1], snap(B[2], fps), B[3])
    streams = [("maa", A), ("v2e snapped", Bs), ("v2e", B)]
    zeros = float(np.sqrt((truth ** 2).mean()))

    rows = {}
    for name, ev in streams:
        rows[name] = [score(ev, truth, sensor_shape=shape, duration=duration,
                            threshold_c=c, out_fps=fps, alpha=a) for a in args.alphas]

    head = ["# cost of the live candidates", "",
            f"{T} frames {shape[0]}x{shape[1]} @ {fps:g} fps, C = {c:g}. RMSE against "
            f"the true log-intensity change since frame 0, lower is better. "
            f"Outputting all zeros scores {zeros:.4f}.", "",
            "| stream | events | " + " | ".join(f"alpha {a:g}" for a in args.alphas) + " |",
            "|---|---|" + "---|" * len(args.alphas)]
    for name, ev in streams:
        head.append(f"| {name} | {len(ev[0])} | "
                    + " | ".join(f"{v:.4f}" for v in rows[name]) + " |")

    truth_end = truth[-1]
    head += ["", "**Magnitude carried.** Sum of +-C per pixel over the whole clip, "
             "regressed on the true log change from first frame to last. 1.0 is "
             "faithful; below 1.0 is systematically shrunk toward zero.", "",
             "| stream | gain | RMSE |", "|---|---|---|"]
    for name, ev in streams:
        if name == "v2e snapped":
            continue                    # snapping moves no event between pixels
        g, r = magnitude_slope(ev, truth_end, shape, c)
        head.append(f"| {name} | {g:.4f} | {r:.4f} |")

    best = int(np.argmin(rows["maa"]))
    multi = rows["maa"][best] - rows["v2e snapped"][best]
    sub = rows["v2e snapped"][best] - rows["v2e"][best]
    head += ["", f"At alpha {args.alphas[best]:g}, maa's best:", "",
             f"- what still separates the emitters (maa vs v2e snapped) is worth {multi:+.4f} RMSE "
             f"({multi / max(rows['maa'][best], 1e-12):+.1%} of maa's error)",
             f"- v2e's sub-frame timing is worth {sub:+.4f} RMSE on top of that "
             f"({sub / max(rows['maa'][best], 1e-12):+.1%})",
             "", "Positive means moving maa toward v2e would reduce the error."]
    md = "\n".join(head)
    print(md)
    (args.out / "cost.md").write_text(md + "\n")
    print(f"\nwrote {args.out / 'cost.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
