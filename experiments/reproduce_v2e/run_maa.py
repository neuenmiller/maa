"""maa side of the v2e comparison.

clip -> frames (the demo's crop/scale/start, so the headline window is one
command away) -> 8-bit quantised -> PNG dump for v2e -> simulate() ->
out/maa_events.npz, with a .json beside it recording every setting the v2e
side must match.

    python experiments/reproduce_v2e/run_maa.py --input data/clip.mp4 \
        --start-frame 2895 --max-frames 145 --crop 1920:560:0:445 --scale 5 --threshold 0.3

Add --noise for the noisy comparison; the clean one comes first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo import apply_noise, parse_crop, read_frames  # noqa: E402
from common import OUT, quantise, save_events, write_frames  # noqa: E402

from maa import simulate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--crop", type=str, default=None)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--out", type=Path, default=OUT)
    ns = ap.add_argument_group("sensor noise (opt-in; same knobs as the demo)")
    ns.add_argument("--noise", action="store_true")
    ns.add_argument("--seed", type=int, default=0)
    ns.add_argument("--bg-rate", type=float, default=0.1)
    ns.add_argument("--hot-fraction", type=float, default=0.007)
    ns.add_argument("--jitter-sigma", type=float, default=0.002)
    ns.add_argument("--refractory-dt", type=float, default=0.005)
    args = ap.parse_args()

    frames, fps = read_frames(args.input, args.max_frames, start=args.start_frame,
                              scale=args.scale, crop=parse_crop(args.crop))
    frames = quantise(frames)
    T, H, W = frames.shape
    args.out.mkdir(parents=True, exist_ok=True)
    write_frames(frames, args.out / "frames")
    print(f"{T} frames {H}x{W} @ {fps:g} fps -> {args.out / 'frames'}")

    events = simulate(frames, fps=fps, threshold_c=args.threshold)
    if args.noise:
        events = apply_noise(events, frames.shape, fps, args)

    name = "maa_events_noisy.npz" if args.noise else "maa_events.npz"
    save_events(
        args.out / name, *events,
        fps=fps, shape=[H, W], n_frames=T, threshold=args.threshold,
        input=str(args.input), start_frame=args.start_frame, crop=args.crop,
        scale=args.scale, noise=bool(args.noise),
    )
    xs, ys, ts, ps = events
    print(f"{len(xs)} events ({(ps > 0).mean():.1%} ON), "
          f"t in [{ts.min():.3f}, {ts.max():.3f}] s -> {args.out / name}")


if __name__ == "__main__":
    main()
