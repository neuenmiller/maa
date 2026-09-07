# reproduce_v2e

Run the same frames through maa and through v2e (Hu, Liu, Delbrück, CVPRW
2021), the reference implementation, and diff the two event streams. The
diff is the requirements list for the sophistication board in the top-level
README: it says which candidates move the output and which do not.

On the name: this is a comparison against a reference, not a reproduction
of v2e's published results. Kept as the roadmap names it; renaming is the
owner's call.

## Setup

v2e needs PyTorch and is not on PyPI. Give it its own venv so it stays out
of maa's (CPU torch is a few hundred MB):

```bash
python -m venv .venv-v2e && source .venv-v2e/bin/activate.fish
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
git clone https://github.com/SensorsINI/v2e ../v2e && pip install -e ../v2e
```

## Run

maa side, on the headline window. This also dumps the frames v2e will read:

```bash
python experiments/reproduce_v2e/run_maa.py --input data/replay-full_20260322_07_eng_2500kbps.mp4 --start-frame 2895 --max-frames 145 --crop 1920:560:0:445 --scale 5 --threshold 0.3
```

v2e side. `--dry-run` prints the command instead, to paste into the v2e venv:

```bash
python experiments/reproduce_v2e/run_v2e.py --v2e .venv-v2e/bin/v2e
```

The diff:

```bash
python experiments/reproduce_v2e/diff.py
```

Everything lands in `out/`, which is gitignored. Findings worth keeping go
in this file.

## What is matched

Both simulators see the same 8-bit PNG frames: `run_maa.py` quantises before
simulating and writes that array to disk. The `match` preset sets v2e's two
thresholds to maa's C and zeroes threshold variation, photoreceptor
bandwidth, leak rate, shot noise and refractory period, with SloMo off so
timestamps sit at source resolution. What is left is pixel-model structure.

Two differences are known going in, from v2e's code rather than from
running it:

- v2e's log is linear below 20 of 255 DN (`lin_log`); maa's is
  `log(I + 1e-6)` everywhere. The darkest decile will differ from that
  alone.
- v2e emits several events when one frame's change spans several
  thresholds, and spreads their timestamps across the frame interval. maa
  emits one and snaps the reference. The count ratio and the
  on-frame-instants row measure this.

## Metrics, all candidates

`diff.py` prints, per stream: event count, ON share, events/px/s, share of
pixels touched, share of timestamps on frame instants, first and last
timestamp. Pairwise: count ratio, per-pixel count correlation, per-frame
count correlation, pixels touched by one stream only. The figure shows
events over time, rate against source brightness by decile, and per-pixel
count maps with their difference.

Which of these count, and what tolerance means "matches", is decided before
the v2e side runs, not after.

## Predictions, before running

| candidate | shows up? | where in the diff | observed |
|---|---|---|---|
| per-pixel threshold variation (FPN) | | | |
| multiple events per over-threshold jump | | | |
| sub-frame timestamps | | | |
| shot noise | | | |
| intensity-dependent latency / bandwidth | | | |
| asymmetric ON/OFF thresholds | | | |
| dead pixels | | | |

Under `match` the noise rows are zeroed on the v2e side. They belong to a
second pass: `run_v2e.py --preset noisy` against `run_maa.py --noise`.

## Status

Smoke-tested with a fake v2e file (maa's own noisy stream written in v2e's
text format): loader, conversion and diff run end to end, and the
on-frame-instants share falls from 1.0 to 0.0004 under 2 ms jitter, as it
should. Real v2e has not been run yet.
