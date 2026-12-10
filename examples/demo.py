"""First-light demo — video in, blue/red event video out.

PLUMBING (Claude-written, yours to read and tweak). This reads a high-fps
clip, hands the frames to YOUR ``maa.simulate()``, takes the per-pixel
polarity it returns, and paints it — blue where a pixel got brighter (ON),
red where it got darker (OFF) — into ``scratch/<clip name>.mp4``. The
gitignored ``scratch/`` default means an ordinary run can never overwrite the
committed ``results/demo.gif``. Pass ``--output results/demo.gif`` to do that
on purpose; the extension picks the format.

Any length of clip works: it is processed ``--chunk`` frames at a time and
each chunk is written out before the next is decoded, so memory stays flat
however long the clip runs. See ``iter_chunks()`` for what the chunk
boundaries cost.

The event logic in ``maa/simulate.py`` is YOURS to write. This file only does
the boring ends: decode video -> grayscale frames, and polarity -> coloured
video. The two meet in exactly two places — the ``simulate(...)`` call in
``main()`` and the ``to_polarity_frames()`` adapter below. If you pick a
different event representation, those are the only spots that change.

    # check the plumbing with no clip and no simulate() yet:
    python examples/demo.py --selftest

    # the real thing, once you have a clip and a simulate():
    python examples/demo.py --input data/clip.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import imageio.v2 as imageio

REPO = Path(__file__).resolve().parent.parent
SCRATCH = REPO / "scratch"   # gitignored; default home for every run's output

# Event polarity colours: blue and red, not the classic DVS green and red.
# Green and red are the pair that red-green colour blindness merges: under a
# deuteranopia simulation (Machado 2009) the old (0,200,0) / (220,0,0) pair
# is only 17 CIELAB units apart, where 40 or more is plainly distinct. This
# pair stays 88 or more apart under protan, deutan and tritan simulation.
# Both are kept light enough to show up on black: pure (0,0,255) blue
# measures only 2.4:1 contrast against black, and a protan viewer sees
# (220,0,0) red darker than a normal viewer does.
BLUE = np.array([70, 150, 255], dtype=np.uint8)  # ON  — pixel got brighter
RED = np.array([240, 50, 50], dtype=np.uint8)    # OFF — pixel got darker


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """RGB(A) uint8 frame -> float grayscale in [0, 1] (Rec. 601 luma).

    ``np.asarray`` rather than ``.astype``: imageio hands back its own ndarray
    subclass, and doing arithmetic on that subclass makes NumPy 2 print a
    DeprecationWarning for every frame. Converting to a plain array first
    avoids it.
    """
    f = np.asarray(frame, dtype=np.float64)
    if f.ndim == 2:                              # already single-channel
        g = f
    else:
        g = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return g / 255.0


def downscale(g: np.ndarray, k: int) -> np.ndarray:
    """Box-average a grayscale frame down by an integer factor.

    Averaging rather than decimating (``g[::k, ::k]``) matters here: plain
    decimation aliases high-frequency detail into flicker between frames, and
    simulate() would faithfully turn that flicker into events. Box-averaging
    low-passes first, so the events come from real motion.
    """
    if k <= 1:
        return g
    h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
    return g[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def parse_crop(spec: str | None):
    """``"w:h:x:y"`` -> ``(w, h, x, y)``, in ffmpeg's ``crop`` filter order.

    Same order as ffmpeg on purpose: the box is usually found by eye with
    ``ffmpeg -vf crop=...`` first, and retyping it in a different order is a
    reliable way to lose an afternoon.
    """
    if spec is None:
        return None
    try:
        w, h, x, y = (int(v) for v in spec.split(":"))
    except ValueError:
        raise SystemExit(f"--crop wants w:h:x:y (ffmpeg order); got {spec!r}.")
    return w, h, x, y


def crop_frame(g: np.ndarray, box) -> np.ndarray:
    """Crop a grayscale frame to a ``(w, h, x, y)`` box, clipped to the frame.

    Cropping happens before ``downscale`` so the box is in source pixels and
    stays valid when --scale changes. It matters for framing that broadcast
    footage makes hostile: a scoreboard overlay is static, so it emits no
    events and just sits there as dead grey, while a panning rail or a banner
    arch is a huge high-contrast edge that swamps the subject.
    """
    if box is None:
        return g
    w, h, x, y = box
    H, W = g.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x0 + w, W), min(y0 + h, H)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"--crop {w}:{h}:{x}:{y} selects nothing from a {W}x{H} frame.")
    return g[y0:y1, x0:x1]


def clip_fps(meta: dict, path: Path) -> float:
    """The clip's frame rate, from whichever form its container stores it in.

    Video files carry ``fps``. A GIF has no frame rate, only how long each
    frame stays up, as ``duration`` in milliseconds; the first frame's
    duration is taken as everyone's, which is right for the usual GIF and
    only approximate for one whose frames are timed unevenly. (For video,
    ``duration`` means the whole clip's length in seconds, hence the check on
    the extension.)
    """
    if meta.get("fps"):
        return float(meta["fps"])
    if path.suffix.lower() == ".gif" and meta.get("duration"):
        return 1000.0 / meta["duration"]
    raise SystemExit(f"{path}: can't tell its frame rate (no fps or frame duration).")


def iter_chunks(path: Path, size: int | None, max_frames: int | None = None,
                start: int = 0, scale: int = 1, crop=None):
    """Decode a video lazily, yielding ``(frames, fps)`` windows of ``size``
    transitions (``size + 1`` frames) each. ``size=None`` yields the whole clip
    as one window.

    Neighbouring windows share one frame: the last frame of one window is the
    first frame of the next. That way the transition across each boundary is
    simulated exactly once, and the windows' outputs join end to end with no
    frame dropped or repeated.

    What a boundary does cost: simulate() keeps a per-pixel reference level
    that it fires against, and each call starts that reference fresh from its
    first frame. At a boundary, a pixel's leftover sub-threshold change is
    therefore forgotten, so just after a boundary a pixel can fire earlier,
    later, or not at all compared with one whole-clip call. A clip shorter
    than ``--chunk`` has no boundaries; ``--chunk 0`` removes them everywhere,
    at the cost of holding the whole clip in memory.
    """
    reader = imageio.get_reader(str(path))
    fps = clip_fps(reader.get_meta_data(), path)
    window, taken = [], 0
    try:
        for i, frame in enumerate(reader):
            if i < start:
                continue
            if max_frames is not None and taken >= max_frames:
                break
            window.append(downscale(crop_frame(to_grayscale(frame), crop), scale))
            taken += 1
            if size is not None and len(window) == size + 1:
                yield np.stack(window), fps
                window = window[-1:]             # the frame both chunks share
    finally:
        reader.close()
    if taken < 2:
        raise SystemExit(f"{path}: need at least 2 frames, got {taken}.")
    if len(window) >= 2:                         # the leftover tail, if any
        yield np.stack(window), fps


def read_frames(path: Path, max_frames: int | None, start: int = 0, scale: int = 1,
                crop=None):
    """Decode a video into stacked [0,1] grayscale frames (+ its source fps)."""
    return next(iter_chunks(path, None, max_frames, start=start, scale=scale, crop=crop))


def to_polarity_frames(events, shape, fps) -> np.ndarray:
    """Adapter: whatever ``simulate()`` returns -> (T-1, H, W) int8 maps in
    {-1, 0, +1}.

    Accepts both simulate() contracts:
      - dense (T-1, H, W) polarity maps (the v0 contract) — passed through;
      - the sparse SoA stream, a 4-tuple of 1-D arrays (x, y, t, p) — binned
        back into per-transition maps. Timestamps follow the convention in
        tests/test_simulate.py: the frames k -> k+1 transition is stamped
        t = (k+1)/fps, so transition index = round(t * fps) - 1.
    ``np.sign`` means raw step *counts* still colour correctly.
    """
    T, H, W = shape
    if isinstance(events, (tuple, list)) and len(events) == 4:
        x, y, t, p = (np.asarray(a) for a in events)
        maps = np.zeros((T - 1, H, W), dtype=np.int8)
        k = np.rint(t * fps).astype(np.intp) - 1
        inside = (k >= 0) & (k < T - 1)
        if len(k) and not inside.any():
            raise SystemExit(
                f"every event bins to transitions {k.min()}..{k.max()}, all outside "
                f"0..{T - 2} — check the t = (k+1)/fps convention."
            )
        # Noise legitimately puts events outside the rendered window: background
        # activity is uniform over [0, duration] but the first renderable
        # transition is t = 1/fps, and jitter can nudge events past the last one.
        # Those events are real, just not visible in this frame-binned view.
        outside = int((~inside).sum())
        if outside:
            print(f"  {outside} events outside the rendered window, not drawn")
        k, y, x, p = k[inside], y[inside], x[inside], p[inside]
        maps[k, y.astype(np.intp), x.astype(np.intp)] = np.sign(p)
        return maps
    maps = np.asarray(events)
    if maps.ndim != 3:
        raise SystemExit(
            "demo expects (T-1, H, W) polarity maps or an (x, y, t, p) tuple; "
            f"got shape {maps.shape}. Adjust to_polarity_frames()."
        )
    return np.sign(maps).astype(np.int8)


def to_log_display(L: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Log-intensity frame -> RGB uint8 grayscale, windowed to [lo, hi].

    Reconstruction comes back in log units, unbounded in principle: drift can push
    a pixel far past white. Windowing to the *source* clip's log range keeps the
    reconstruction panel on the same scale as the original, so "too bright" looks
    too bright instead of being silently renormalised away.
    """
    x = np.clip((L - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    g = (x * 255.0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def side_by_side(*panels: np.ndarray) -> np.ndarray:
    """Stack equal-height RGB panels left to right with a thin separator."""
    h = panels[0].shape[0]
    sep = np.full((h, 2, 3), 40, dtype=np.uint8)
    out = []
    for i, panel in enumerate(panels):
        if i:
            out.append(sep)
        out.append(panel)
    return np.concatenate(out, axis=1)


def colorize(polarity: np.ndarray, base: np.ndarray | None) -> np.ndarray:
    """One polarity map (H, W in {-1,0,+1}) -> RGB uint8 frame.

    Background is the underlying frame, dimmed, so motion keeps its context;
    events are painted over it in blue (ON) / red (OFF).
    """
    h, w = polarity.shape
    if base is None:
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        dim = np.clip(base * 0.35 * 255.0, 0, 255).astype(np.uint8)
        rgb = np.repeat(dim[..., None], 3, axis=2)
    rgb[polarity > 0] = BLUE
    rgb[polarity < 0] = RED
    return rgb


def synthetic_polarity(n=24, h=120, w=160) -> np.ndarray:
    """A vertical bar sweeping right, for --selftest: blue leading edge, red
    trailing. Exercises the colour + GIF path with no clip and no simulate()."""
    maps = np.zeros((n, h, w), dtype=np.int8)
    for i in range(n):
        x = int((i / n) * (w - 1))
        maps[i, :, x] = 1                        # leading edge brightens (ON)
        if x - 6 >= 0:
            maps[i, :, x - 6] = -1               # trailing edge darkens (OFF)
    return maps


def make_sensor(sensor_shape, args):
    """Draw one sensor for the whole run: its RNG and its hot-pixel list.

    The hot-pixel list is built here, ONCE, rather than inside noise(): a
    camera's defective pixels are fixed for its lifetime, so re-drawing them
    per call would make them just another flavour of background activity —
    and would confound any sweep, since the sensor would change along with
    the knob under study. For the same reason a chunked run draws its sensor
    once and hands the same one to every chunk.
    """
    from maa.noise import make_hot_p

    H, W = sensor_shape
    rng = np.random.default_rng(args.seed)
    xs_hot, ys_hot, hot_rates = make_hot_p(
        rng, args.bg_rate, sensor_shape, hot_fraction=args.hot_fraction
    )
    print(f"  {len(xs_hot)} hot pixels ({args.hot_fraction:.3%} of {H*W}), "
          f"rates {hot_rates.min():.0f}-{hot_rates.max():.0f} Hz")
    return rng, (xs_hot, ys_hot, hot_rates)


def apply_noise(events, frames_shape, fps, args, sensor=None):
    """Pipe a clean event stream through maa.noise -> a noisy event stream.

    This function is the *caller* in the library/application split: it holds
    the facts about this particular recording (how big the sensor is, how long
    the clip runs) and hands them to the library, which knows nothing about
    clips. See maa/noise.py's parameter-order convention.

    ``sensor`` is what make_sensor() returns. Leave it out to draw a fresh
    one for this call, which is right for a single whole-clip call.
    """
    from maa.noise import noise

    T, H, W = frames_shape
    sensor_shape = (H, W)
    duration = T / fps
    rng, (xs_hot, ys_hot, hot_rates) = sensor or make_sensor(sensor_shape, args)

    before = len(events[0])
    noisy = noise(
        *events, rng,
        bg_rate=args.bg_rate, xs_hot=xs_hot, ys_hot=ys_hot, hot_rates=hot_rates,
        sigma=args.jitter_sigma, refractory_dt=args.refractory_dt,
        sensor_shape=sensor_shape, duration=duration,
    )
    print(f"  events: {before} clean -> {len(noisy[0])} noisy "
          f"({len(noisy[0]) / max(before, 1):.1f}x)")
    return noisy


def log_window(frames: np.ndarray) -> tuple[float, float]:
    """The source clip's own log-intensity range, used as the display window.

    Matches simulate.py's eps so the two agree on what "black" means.
    """
    L = np.log(frames + 1e-6)
    return float(L.min()), float(L.max())


def reconstruction_panels(events, frames: np.ndarray, in_fps: float, args,
                          window: tuple[float, float], carry=None):
    """Call YOUR maa.reconstruct() and turn its log frames into RGB panels.

    Returns ``(panels, carry)``. ``carry`` is the reconstruction's last frame
    before the display shift; hand it to the next chunk's call.

    Sampling is deliberately locked to the source frame rate rather than
    --out-fps: the events panel has one image per frame transition, so asking
    the reconstruction for anything else would leave the two panels drifting
    apart on the timeline. --out-fps stays what it always was, the output's
    playback speed.

    reconstruct() samples frame f at t = (f+1)/out_fps and transition k is
    stamped t = (k+1)/fps, so with out_fps == fps the two share an index
    exactly. There is one more reconstructed frame than there are transitions
    (T against T-1), so the trailing one is dropped, not the leading one.

    ``window`` is the display range, fixed once per run by the caller, so
    that brightness means the same thing in every chunk.
    """
    try:
        from maa.reconstruct import reconstruct
    except (ImportError, AttributeError):
        raise SystemExit(
            "maa.reconstruct.reconstruct() isn't implemented yet - that part is yours.\n"
            "Write the integrator in maa/reconstruct.py, then re-run with --reconstruct.\n"
            "Everything else in this demo works without it."
        )

    T, H, W = frames.shape
    L = np.asarray(reconstruct(
        *events,
        sensor_shape=(H, W),
        duration=T / in_fps,
        threshold_c=args.threshold,
        out_fps=in_fps,
        alpha=args.alpha,
    ))

    if L.ndim != 3 or L.shape[1:] != (H, W):
        raise SystemExit(
            f"reconstruct() returned shape {L.shape}; demo expects (n_frames, {H}, {W}). "
            "If you chose a different contract, adjust reconstruction_panels()."
        )
    if len(L) == T:
        L = L[:-1]
    elif len(L) != T - 1:
        raise SystemExit(
            f"reconstruct() returned {len(L)} frames; demo expects {T} or {T - 1} "
            f"for a {T}-frame clip at out_fps={in_fps}."
        )

    # Chunk boundary. Each reconstruct() call integrates from zero, but the scene
    # at this chunk's start is wherever the previous chunk left it. The fix
    # adds that leftover state, decayed by the leak for as long as each frame
    # is past the boundary. It matches one whole-clip call exactly, not
    # approximately, because reconstruct() is a sum of per-event terms that
    # each decay as exp(-alpha * age) (maa/reconstruct.py:32): the leftover
    # state is itself such a sum, so it decays the same way. If reconstruct()
    # stops being linear in its events, this line stops being exact.
    if carry is not None:
        since_boundary = np.arange(1, len(L) + 1) / in_fps
        L = L + carry * np.exp(-args.alpha * since_boundary)[:, None, None]

    # reconstruct() returns log intensity on its own scale, because events
    # carry no absolute reference (paper eq. 9: L = L^E + L(p,0) + mu, and
    # L(p,0) is unknowable). Untouched pixels therefore sit at 0, which is
    # intensity 1.0 -- above white for a clip normalised to [0, 1]. Recentring
    # on the clip's own log range is a display choice and belongs here, not in
    # the library.
    lo, hi = window
    offset = (lo + hi) / 2
    shown = L + offset
    clipped = float(((shown < lo) | (shown > hi)).mean())
    print(f"  reconstruction: log range [{shown.min():.2f}, {shown.max():.2f}], "
          f"{clipped:.1%} clipped")
    return [to_log_display(frame, lo, hi) for frame in shown], L[-1]


def write_gif(path: Path, rgb_frames, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), list(rgb_frames), fps=fps)
    print(f"wrote {len(rgb_frames)} frames -> {path}")


def open_writer(path: Path, fps: float):
    """An imageio writer for ``path``; the extension picks GIF or MP4.

    MP4 streams: each frame goes to ffmpeg as it arrives, so a whole feature
    film costs no more memory than one chunk. GIF can't: the encoder holds
    every frame until the file closes, which is fine for a few hundred frames
    and not for thousands.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gif":
        return imageio.get_writer(str(path), fps=fps)
    # macro_block_size=1: by default imageio stretches frames to a multiple of
    # 16 px, which would resample every event pixel. to_video_frame() already
    # guarantees the even sizes H.264 needs. -crf 18 is near-lossless, since
    # single-pixel events are exactly the detail a lossy encoder likes to drop.
    return imageio.get_writer(str(path), fps=fps, codec="libx264", quality=None,
                              macro_block_size=1, ffmpeg_params=["-crf", "18"])


def to_video_frame(rgb: np.ndarray, path: Path) -> np.ndarray:
    """Prepare one RGB frame for the writer. GIF frames pass through as-is.

    For MP4, every pixel is doubled into a 2x2 block. H.264 stores colour at
    half resolution (4:2:0 chroma subsampling), one colour value per 2x2
    block, so an unscaled one-pixel red event would smear into its neighbours
    and fade to brown. Doubled, each colour block is exactly one sensor
    pixel. Doubling also makes both sides even, which 4:2:0 requires.
    """
    if path.suffix.lower() == ".gif":
        return rgb
    return rgb.repeat(2, axis=0).repeat(2, axis=1)


def add_audio(video: Path, source: Path, offset_s: float) -> None:
    """Put the source clip's soundtrack under the rendered MP4, in sync.

    ``offset_s`` is the source time the first rendered frame shows. The video
    is copied, not re-encoded; the audio is re-encoded to AAC because not
    every source codec (Opus, say) is at home in an MP4. A source with no
    audio track leaves the video silent, and any ffmpeg failure leaves the
    silent video in place and says why.
    """
    import subprocess
    import imageio_ffmpeg

    silent = video.with_name(video.stem + ".silent" + video.suffix)
    video.replace(silent)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-i", str(silent), "-ss", f"{offset_s:.3f}", "-i", str(source),
           "-map", "0:v", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac",
           "-shortest", str(video)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        silent.replace(video)
        print(f"  audio not added (ffmpeg: {result.stderr.strip() or result.returncode})")
    else:
        silent.unlink()
        print("  soundtrack copied from the source (if it has one)")


def main() -> None:
    ap = argparse.ArgumentParser(description="video -> event video (first-light demo)")
    ap.add_argument("--input", type=Path, help="high-fps clip, e.g. data/clip.mp4")
    ap.add_argument("--output", type=Path, default=None,
                    help=".mp4 or .gif; default scratch/<clip name>.mp4 (gitignored)")
    ap.add_argument("--threshold", type=float, default=0.2,
                    help="contrast threshold C, in log units")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap frames read (handy while iterating)")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="skip this many frames before reading")
    ap.add_argument("--crop", type=str, default=None,
                    help="crop the source to w:h:x:y (ffmpeg order) before "
                         "downscaling; handy for cutting broadcast overlays "
                         "and background clutter out of the frame")
    ap.add_argument("--scale", type=int, default=1,
                    help="box-average downscale factor (4 turns 1080p into 270p)")
    ap.add_argument("--out-fps", type=float, default=None,
                    help="playback fps of the output; default is the source's, "
                         "which is also the only speed that keeps audio in sync")
    ap.add_argument("--chunk", type=int, default=300,
                    help="frames simulated per pass; memory scales with this, "
                         "not with clip length. 0 = whole clip in one pass")
    ap.add_argument("--selftest", action="store_true",
                    help="run the colour+GIF plumbing on a synthetic pattern; "
                         "no clip or simulate() needed")

    # --- optional sensor noise (maa.noise). Off by default: the clean stream
    # --- is the correctness oracle, so it stays the default path.
    ns = ap.add_argument_group("sensor noise (opt-in)")
    ns.add_argument("--noise", action="store_true",
                    help="pipe events through maa.noise before rendering")
    ns.add_argument("--seed", type=int, default=0,
                    help="RNG seed; same seed gives the same noise every run")
    ns.add_argument("--bg-rate", type=float, default=0.1,
                    help="background activity, events per pixel per second")
    ns.add_argument("--hot-fraction", type=float, default=0.007,
                    help="fraction of pixels that are hot (~0.7%% on real DVS)")
    ns.add_argument("--jitter-sigma", type=float, default=0.002,
                    help="timestamp jitter, seconds (keep well under 1/fps)")
    ns.add_argument("--refractory-dt", type=float, default=0.005,
                    help="per-pixel dead time after an event, seconds")

    # --- optional reconstruction (maa.reconstruct). Renders three panels:
    # --- original | events | reconstruction, all on one timeline.
    rc = ap.add_argument_group("reconstruction (opt-in)")
    rc.add_argument("--reconstruct", action="store_true",
                    help="integrate events back to intensity and show them side by side")
    rc.add_argument("--alpha", type=float, default=0.0,
                    help="leak rate, 1/s; 0 is pure integration, try 2*pi for the paper's value")
    args = ap.parse_args()

    if args.selftest:
        polarity = synthetic_polarity()
        rgb = [colorize(p, None) for p in polarity]
        write_gif(args.output or SCRATCH / "selftest.gif", rgb, args.out_fps or 25.0)
        return

    if args.input is None:
        raise SystemExit("give --input path/to/clip.mp4 (or --selftest).")
    if args.output is None:
        args.output = SCRATCH / f"{args.input.stem}.mp4"

    # Fail before decoding anything if simulate() isn't there yet.
    try:
        from maa.simulate import simulate
    except (ImportError, AttributeError):
        raise SystemExit(
            "maa.simulate.simulate() isn't implemented yet — that part is yours.\n"
            "Write the threshold-crossing loop in maa/simulate.py, then re-run.\n"
            "Until then, `python examples/demo.py --selftest` proves the plumbing."
        )

    chunks = iter_chunks(args.input, args.chunk or None, args.max_frames,
                         start=args.start_frame, scale=args.scale,
                         crop=parse_crop(args.crop))
    writer = sensor = window = carry = None
    first = args.start_frame        # source index of the current chunk's first frame
    written = 0
    try:
        for frames, in_fps in chunks:
            T, H, W = frames.shape
            if writer is None:
                # First chunk: settle everything that must hold for the whole
                # run, so the chunks join up. One output file and speed, one
                # sensor, one display window.
                out_fps = args.out_fps or in_fps
                print(f"{args.input}: {in_fps} fps, {W}x{H} after crop/scale "
                      f"-> {args.output} at {out_fps} fps")
                writer = open_writer(args.output, out_fps)
                if args.noise:
                    sensor = make_sensor((H, W), args)
                # Fixed from the first chunk, so a dark chunk later on looks
                # dark rather than being stretched to full range.
                window = log_window(frames)
                if args.reconstruct:
                    print(f"  reconstruction shown in window [{window[0]:.2f}, "
                          f"{window[1]:.2f}], shifted by {sum(window) / 2:+.2f}")

            # --- the seam: YOUR code. This is the one call into maa/simulate.py. ---
            events = simulate(frames, fps=in_fps, threshold_c=args.threshold)
            # --- end seam ---
            print(f"frames {first}-{first + T - 1}: {len(events[0]):,} events")

            if args.noise:
                events = apply_noise(events, frames.shape, in_fps, args, sensor)

            polarity = to_polarity_frames(events, frames.shape, in_fps)
            rgb = [colorize(p, frames[i + 1]) for i, p in enumerate(polarity)]

            if args.reconstruct:
                lo, hi = window
                # One row per transition k, so all three panels show the same
                # instant: the source frame k+1, the events that produced it,
                # the reconstruction.
                original = [to_log_display(np.log(f + 1e-6), lo, hi) for f in frames[1:]]
                recon, carry = reconstruction_panels(events, frames, in_fps, args,
                                                     window, carry)
                rgb = [side_by_side(o, e, r) for o, e, r in zip(original, rgb, recon)]

            for frame in rgb:
                writer.append_data(to_video_frame(frame, args.output))
            written += len(rgb)
            first += T - 1              # the next chunk starts on this one's last frame
    finally:
        if writer is not None:
            writer.close()
    print(f"wrote {written} frames -> {args.output}")

    # Rendered frame k shows source frame start+k+1, so that is where the
    # soundtrack starts. At any other playback speed the two would drift apart.
    if args.output.suffix.lower() == ".mp4":
        if out_fps == in_fps:
            add_audio(args.output, args.input, (args.start_frame + 1) / in_fps)
        else:
            print(f"  no audio: --out-fps {out_fps} differs from the source's {in_fps}")


if __name__ == "__main__":
    main()
