"""v2e side of the v2e comparison.

Builds the v2e command that matches run_maa.py's settings, reading them from
out/maa_events.json so the two sides cannot drift apart, runs it if a v2e
executable is reachable, and converts its text output into the shared .npz.

v2e needs PyTorch and lives best in its own venv (see README.md). From this
venv the script usually cannot import it, so:

    python experiments/reproduce_v2e/run_v2e.py --dry-run        # print the command
    python experiments/reproduce_v2e/run_v2e.py --v2e ../v2e/.venv/bin/v2e
    python experiments/reproduce_v2e/run_v2e.py --convert-only   # events.txt already there

Presets. `match` zeroes every v2e noise and bandwidth knob and sets both
thresholds to maa's C, so what is left is pixel-model structure. `clean`
and `noisy` are v2e's own presets, for a second and third diff later.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_meta, load_v2e_text, save_events  # noqa: E402


def build_command(v2e: str, meta: dict, out: Path, preset: str) -> list[str]:
    fps = float(meta["fps"])
    H, W = meta["shape"]
    cmd = [
        v2e,
        "-i", str(out / "frames"),
        "-o", str(out / "v2e"),
        "--overwrite",
        "--input_frame_rate", f"{fps:g}",
        "--disable_slomo",                     # timestamps at source resolution, as maa
        "--output_width", str(W), "--output_height", str(H),
        "--dvs_text", "events.txt",
        "--skip_video_output", "--no_preview",
        "--dvs_exposure", "duration", f"{1 / fps:g}",
    ]
    if preset == "match":
        c = meta["threshold"]
        cmd += [
            "--pos_thres", f"{c:g}", "--neg_thres", f"{c:g}",
            "--sigma_thres", "0",
            "--cutoff_hz", "0",                # no photoreceptor lowpass
            "--leak_rate_hz", "0",
            "--shot_noise_rate_hz", "0",
            "--refractory_period", "0",
        ]
    else:
        cmd += ["--dvs_params", preset]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--v2e", type=str, default=None,
                    help="v2e executable; default: whatever `v2e` is on PATH")
    ap.add_argument("--preset", choices=["match", "clean", "noisy"], default="match")
    ap.add_argument("--dry-run", action="store_true", help="print the command only")
    ap.add_argument("--convert-only", action="store_true",
                    help="skip running; convert out/v2e/events.txt")
    args = ap.parse_args()

    meta = load_meta(args.out / "maa_events.npz")
    text = args.out / "v2e" / "events.txt"

    if not args.convert_only:
        v2e = args.v2e or shutil.which("v2e")
        cmd = build_command(v2e or "v2e", meta, args.out, args.preset)
        print(" ".join(cmd))
        if args.dry_run:
            return
        if v2e is None:
            raise SystemExit("no v2e executable found; pass --v2e or run the "
                             "command above in the v2e venv, then --convert-only")
        subprocess.run(cmd, check=True)

    if not text.exists():
        raise SystemExit(f"{text} not found")
    xs, ys, ts, ps = load_v2e_text(text)
    save_events(args.out / "v2e_events.npz", xs, ys, ts, ps,
                preset=args.preset, source=str(text), **{f"maa_{k}": v for k, v in meta.items()})
    print(f"{len(xs)} v2e events ({(ps > 0).mean():.1%} ON), "
          f"t in [{ts.min():.3f}, {ts.max():.3f}] s -> {args.out / 'v2e_events.npz'}")


if __name__ == "__main__":
    main()
