"""Watch it: what maa's events and v2e's events each rebuild, from the same frames.

PLUMBING (Claude-written). Reads one harness run folder (frames/ and
maa_events.npz from run_maa.py, v2e_events.npz from run_v2e.py), rebuilds the
scene from each event stream with YOUR maa.reconstruct(), and writes a video
with one row per simulator:

    maa:  source | events | reconstruction
    v2e:  source | events | reconstruction

    python experiments/reproduce_v2e/render.py --out experiments/reproduce_v2e/out/bad_apple

Two display choices, both there so the rows compare fairly:

- Each reconstruction starts from the first source frame. Events only carry
  change, so without that anchor the starting brightness is a guess, and a
  wrong guess would look like a simulator difference.
- Each reconstruction is turned back into plain intensity through its own
  simulator's brightness curve, then shown on the same 0-1 scale as the
  source. maa measures change in log(I + 1e-6) and v2e in lin_log (linear
  below 20 of 255, log above), so black to white spans 13.8 units for one and
  5.5 for the other. Shown in raw units, v2e would look washed out for no
  real reason.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo import add_audio, colorize, open_writer, side_by_side, to_video_frame  # noqa: E402
from common import OUT, load_events, load_meta, read_frames_png  # noqa: E402

from maa import reconstruct  # noqa: E402

EPS = 1e-6                        # maa: simulate.py's log(I + eps)
LIN_LOG_DN = 20.0                 # v2e: lin_log turns from linear to log at 20 DN
LIN_LOG_SLOPE = math.log(LIN_LOG_DN) / LIN_LOG_DN   # makes the two pieces meet


def maa_curve(frames):
    """[0, 1] intensity -> the units maa's events count in."""
    return np.log(frames + EPS)


def maa_inverse(L):
    return np.clip(np.exp(L) - EPS, 0.0, 1.0)


def v2e_curve(frames):
    """[0, 1] intensity -> the units v2e's events count in (v2ecore lin_log)."""
    dn = frames * 255.0
    return np.where(dn <= LIN_LOG_DN, dn * LIN_LOG_SLOPE,
                    np.log(np.maximum(dn, LIN_LOG_DN)))   # max() only silences log(0)


def v2e_inverse(Y):
    dn = np.where(Y <= math.log(LIN_LOG_DN), Y / LIN_LOG_SLOPE,
                  np.exp(np.minimum(Y, 50.0)))            # min() only guards overflow
    return np.clip(dn / 255.0, 0.0, 1.0)


def rebuild(events, frames, fps, C, alpha, curve, inverse):
    """reconstruct() -> anchored at the first frame -> [0, 1] intensity.

    One output per transition: row k shows the scene at source frame k+1, the
    same instant as the events panel beside it (see demo.py).
    """
    T, H, W = frames.shape
    L = np.asarray(reconstruct(*events, sensor_shape=(H, W), duration=T / fps,
                               threshold_c=C, out_fps=fps, alpha=alpha))[:T - 1]
    return inverse(L + curve(frames[0]))


def polarity_maps(events, shape, fps):
    """Events -> one {-1, 0, +1} map per transition.

    Transition k is the interval (k/fps, (k+1)/fps]. maa stamps every event at
    the interval's end; v2e spreads them inside it. demo.py's rounding would
    push half of v2e's events into the previous frame, so this bins by the
    interval instead. The 1e-6 keeps maa's exact end-stamps in their interval.
    """
    T, H, W = shape
    x, y, t, p = events
    k = np.ceil(t * fps - 1e-6).astype(np.intp) - 1
    ok = (k >= 0) & (k < T - 1)
    maps = np.zeros((T - 1, H, W), dtype=np.int8)
    maps[k[ok], y[ok], x[ok]] = np.sign(p[ok])
    return maps


def grey(img):
    g = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def label(text, width, height=16):
    strip = Image.new("RGB", (width, height), (24, 24, 24))
    ImageDraw.Draw(strip).text((4, 2), text, fill=(230, 230, 230),
                               font=ImageFont.load_default(size=11))
    return np.asarray(strip)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT, help="harness run folder")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="reconstruct()'s leak, 1/s, for both rows")
    ap.add_argument("--video", type=Path, default=None,
                    help="default <out>/side_by_side.mp4")
    args = ap.parse_args()

    meta = load_meta(args.out / "maa_events.npz")
    fps, C = float(meta["fps"]), float(meta["threshold"])
    frames = read_frames_png(args.out / "frames")
    T, H, W = frames.shape
    streams = {
        "maa": (load_events(args.out / "maa_events.npz"), maa_curve, maa_inverse),
        "v2e": (load_events(args.out / "v2e_events.npz"), v2e_curve, v2e_inverse),
    }

    source = frames[1:]
    held = np.abs(frames[0] - source).mean()
    print(f"{T} frames {W}x{H} @ {fps:g} fps, C = {C:g}, alpha = {args.alpha:g}")
    print("mean |error| against the source, 0-1 intensity (lower is better):")
    print(f"  {'no events at all (hold frame 0)':32s} {held:.3f}")
    rows = {}
    for name, (events, curve, inverse) in streams.items():
        recon = rebuild(events, frames, fps, C, args.alpha, curve, inverse)
        polarity = polarity_maps(events, frames.shape, fps)
        err = np.abs(recon - source).mean()
        print(f"  {name + f' ({len(events[0]):,} events)':32s} {err:.3f}")
        rows[name] = (f"{name}: {len(events[0]):,} events, mean error {err:.3f}",
                      polarity, recon)

    video = args.video or args.out / "side_by_side.mp4"
    writer = open_writer(video, fps)
    gap = np.full((2, 3 * W + 4, 3), 40, dtype=np.uint8)
    try:
        for k in range(T - 1):
            parts = []
            for i, (title, polarity, recon) in enumerate(rows.values()):
                if i:
                    parts.append(gap)
                panels = side_by_side(grey(source[k]), colorize(polarity[k], source[k]),
                                      grey(recon[k]))
                parts += [label(title, panels.shape[1]), panels]
            writer.append_data(to_video_frame(np.concatenate(parts, axis=0), video))
    finally:
        writer.close()
    print(f"wrote {T - 1} frames -> {video}")

    clip = Path(meta["input"])
    clip = clip if clip.is_absolute() else REPO / clip
    if clip.exists():
        add_audio(video, clip, (int(meta["start_frame"]) + 1) / fps)


if __name__ == "__main__":
    main()
