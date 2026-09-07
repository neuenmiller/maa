"""Shared plumbing for the v2e comparison: one event-file layout, one frame dump.

PLUMBING (Claude-written). Both simulators must see the same pixels, so
run_maa.py quantises the prepared frames to 8 bits, simulates on that, and
writes the same frames out as PNGs for v2e to read. Everything downstream
speaks one format: an .npz holding the four SoA arrays maa already uses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"                    # gitignored scratch: frames, events, figures


def save_events(path: Path, xs, ys, ts, ps, **meta) -> None:
    np.savez_compressed(
        path,
        xs=np.asarray(xs, dtype=np.int32), ys=np.asarray(ys, dtype=np.int32),
        ts=np.asarray(ts, dtype=np.float64), ps=np.asarray(ps, dtype=np.int8),
    )
    if meta:
        Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_events(path: Path):
    z = np.load(path)
    return z["xs"], z["ys"], z["ts"], z["ps"]


def load_meta(path: Path) -> dict:
    return json.loads(Path(path).with_suffix(".json").read_text())


def load_v2e_text(path: Path):
    """v2e --dvs_text: one event per line, `t x y p`; t in seconds, p in {0, 1}.

    Header lines start with '#'. Polarity is mapped to maa's {-1, +1}.
    """
    a = np.loadtxt(path, comments="#", ndmin=2)
    if a.size == 0:
        return (np.array([], np.int32), np.array([], np.int32),
                np.array([], np.float64), np.array([], np.int8))
    ts = a[:, 0].astype(np.float64)
    xs = a[:, 1].astype(np.int32)
    ys = a[:, 2].astype(np.int32)
    ps = np.where(a[:, 3] > 0, 1, -1).astype(np.int8)
    return xs, ys, ts, ps


def quantise(frames: np.ndarray) -> np.ndarray:
    """[0, 1] float -> the [0, 1] float you get back from an 8-bit PNG."""
    return np.round(frames * 255.0) / 255.0


def write_frames(frames: np.ndarray, folder: Path) -> None:
    """Quantised [0, 1] stack -> zero-padded 8-bit PNGs, in order."""
    import imageio.v2 as imageio
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()
    for i, f in enumerate(frames):
        imageio.imwrite(folder / f"frame_{i:06d}.png",
                        np.round(f * 255.0).astype(np.uint8))


def read_frames_png(folder: Path) -> np.ndarray:
    import imageio.v2 as imageio
    files = sorted(folder.glob("frame_*.png"))
    return np.stack([imageio.imread(f).astype(np.float64) / 255.0 for f in files])
