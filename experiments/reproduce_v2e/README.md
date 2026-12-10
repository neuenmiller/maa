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
git clone https://github.com/SensorsINI/v2e ../v2e && pip install --no-deps -e ../v2e
```

```bash
pip install torchvision numpy opencv-python-headless h5py tqdm engineering-notation argcomplete matplotlib numba plyer screeninfo scikit-image dv-processing --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

`--no-deps` on purpose: v2e's `requirements.txt` pulls Windows-only packages
(`pywin32`, `pywinpty`, `wincertstore`), a GUI toolkit (`wxPython`, `Gooey`)
and a whole Jupyter stack, none of which it needs to emulate events. Install
`torch` and `torchvision` from the same index or torchvision's compiled ops
fail to register against torch.

Three fixes were needed to run v2e 1.5.1 (commit cac6384) on Python 3.14 with
NumPy 2, all recorded here so they can be redone or reported upstream:

- `v2ecore/output/ae_text_output.py` used `np.float`, removed in NumPy 2.
  Changed to `float`, which is what NumPy's own error message recommends.
  Same for `np.int` in `v2ecore/ddd20_utils/ddd_h5_reader.py`.
- `v2ecore/v2e_utils.py` had a top-level `from tkinter import filedialog`
  that nothing in the file uses. Fedora ships tkinter as a separate system
  package, so this made a headless run impossible. Wrapped in try/except.
- `easygui` imports tkinter too, and v2e imports easygui at module load
  although it only calls it for the no-arguments file picker. Replaced with a
  small stub in the venv; `.venv-v2e/lib64/python3.14/site-packages/easygui.py`
  explains itself. Installing `python3-tkinter` removes the need for both.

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

## Watch it

`render.py` rebuilds the scene from both event streams with `reconstruct`
and writes a two-row video, maa over v2e, each row source | events |
reconstruction, with the clip's audio. Give each clip its own `--out` so
the headline run in `out/` stays put. On ten seconds of *Bad Apple!!*:

```bash
python experiments/reproduce_v2e/run_maa.py --input data/Bad_apple.mp4 --start-frame 1650 --max-frames 301 --scale 2 --threshold 0.2 --out experiments/reproduce_v2e/out/bad_apple
```

```bash
python experiments/reproduce_v2e/run_v2e.py --out experiments/reproduce_v2e/out/bad_apple --v2e .venv-v2e/bin/v2e
```

```bash
python experiments/reproduce_v2e/render.py --out experiments/reproduce_v2e/out/bad_apple
```

Both reconstructions start from the first source frame and are converted
back to plain intensity through their own simulator's brightness curve, so
the rows differ only in the events. The docstring says why each choice is
needed. It prints each row's mean error against the source next to a
do-nothing baseline (hold the first frame).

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
  thresholds, and spreads their timestamps across the frame interval. Until
  2026-12-10 maa emitted one and snapped the reference. Since then it emits
  one per full C crossed and spreads them too, though not the way v2e does.
  The count ratio and the on-frame-instants row measure this.

## Reading a verdict

v2e is a reference implementation, not ground truth. Its pixel model comes
out of measured DVS behaviour and is checked against real DAVIS recordings,
which is better than a guess and still not a camera; Joubert et al. 2021
(see READING.md) measured real pixels and found both ESIM's and v2e's models
wanting on latency and noise. So deference to v2e is per-mechanism, not
global, and what adjudicates in the end is silicon.

That said, the board is a list of omissions maa already admits to, taken
from the DVS literature rather than from v2e. So a difference is usually
maa's, and this diff prices each omission rather than discovering it. Three
cases, and the case decides the action:

1. **A mechanism that is physically real and independently documented.**
   Multi-event emission is the clear one: a pixel whose log intensity jumps
   three thresholds fires three events, and maa fired one and snapped. Built
   2026-12-10. Physics is the reason, not v2e, and the diff only says what it
   costs.
2. **A parameter choice with no physical claim behind it.** v2e's default
   shot-noise rate and threshold sigma are in this class. Record the number
   and drop it; a knob setting is not a requirement.
3. **Unexplained.** On a first run, a large difference no candidate accounts
   for is more likely a misconfigured v2e invocation than a model finding.
   Check the command before believing the number.

Both simulators are frame-derived, so on sub-frame timing they are wrong in
the same direction and the diff understates the gap to real silicon.

## Metrics, all candidates

`diff.py` prints, per stream: event count, ON share, events/px/s, share of
pixels touched, share of timestamps on frame instants, first and last
timestamp. Pairwise: count ratio, per-pixel count correlation, per-frame
count correlation, pixels touched by one stream only. The figure shows
events over time, rate against source brightness by decile, and per-pixel
count maps with their difference.

## Principal metrics

Decided 2026-09-07, before v2e runs. Four, one question each, independent of
one another:

| metric | question | candidate it points at | tolerance |
|---|---|---|---|
| count ratio (v2e / maa) | how many | multiple events per jump | 1.0, within a factor of 1.03 |
| ON share | which polarity | asymmetric thresholds, one-sided noise | maa's own share, plus or minus 0.017 |
| per-pixel count correlation | where | threshold variation, dead pixels | at least 0.980 |
| on-frame-instants share | when | sub-frame timestamps | exactly maa's own share; match pass only |

Bounds re-derived 2026-12-10, same method, because multi-event emission
changed the clean stream the floors are measured on. September's were 1.05,
0.023, 0.955 and exactly 1.0; `tolerances.py` keeps both.

The on-frame-instants row turned out to be the useful surprise. I expected
it to read 1.0 on the match pass, on the reasoning that `--disable_slomo`
removes sub-frame timing. It reads 0.0004. `--disable_slomo` only switches
off SuperSloMo frame interpolation; v2e's emulator still spreads an
interval's events across that interval on its own, so sub-frame timing is
testable on the match pass after all.

What has not changed is that the downstream check struggles to price it.
`reconstruct` sampled at the source frame rate only looks at frame
boundaries, so moving an event within an interval barely moves the answer.
`cost.py` measures this directly by snapping v2e's timestamps to the grid,
and the answer is -0.4% of maa's error, i.e. nothing. Pricing this candidate
properly means reconstructing above the source rate, where events inside one
interval land in different output frames.

Everything else `diff.py` prints is secondary: read it, do not decide on it.
The numbers live in `tolerances.py` with the sentence justifying each, and
`diff.py` prints the verdict.

Tolerances come from `noise_floor.py`, which pushes the clean stream through
maa's noise model once per seed and scores every result against the clean
stream and against the others. That gives two floors. Camera-to-camera is
the detection floor: below it a difference is indistinguishable from
re-rolling the seed. Noise-on-vs-off is the relevance floor: below it a
difference is smaller than a knob already in the codebase. Each tolerance
sits at the wider of the two, plus that floor's spread as margin.

A verdict is a status change on the sophistication board, not a pass or
fail. Within tolerance, the candidate stays `proposed` and the measured
number is recorded so nobody re-opens it. Beyond tolerance, the candidate is
live and goes to the downstream check: reconstruct from both streams and
score against ground truth. Only if the reconstruction moves does it become
`confirmed` and get built.

## Passes

A ladder. Each pass admits one more group of mechanisms, so the change from
one pass to the next says which group caused it.

| pass | command | what it admits |
|---|---|---|
| match | `--preset match` | multi-event emission, v2e's `lin_log` dark compression. Everything else equalised. |
| clean | `--preset clean --slomo` | plus sub-frame timestamps, v2e's own thresholds, bandwidth limit, small threshold spread |
| noisy | `--preset noisy --slomo`, against `run_maa.py --noise` | plus leak and shot noise |

Equalising the run removes candidates along with the noise, so `match` tests
fewer of them than the metric list suggests. Both thresholds are forced to
maa's C, so asymmetric ON/OFF thresholds cannot appear; `--sigma_thres 0`
removes threshold variation, so FPN cannot either. The ON-share and
per-pixel-correlation rows therefore say nothing about their named
candidates on this pass, whatever verdict they print. Both get answered on
the clean pass.

Sub-frame timestamps were expected to be excluded too, and are not:
`--disable_slomo` only switches off frame interpolation, and v2e's emulator
still distributes an interval's events within it. So `match` genuinely tests
two candidates, multi-event emission and sub-frame timing, and the
`cost.py` snapping ablation separates them.

Before the clean pass, check what v2e's default `--pos_thres` and
`--neg_thres` actually are. If they are equal, the asymmetric-thresholds row
closes on documentation rather than on an experiment.

## Predictions, before running

Owner's, written 2026-09-08, before v2e was installed.

| metric / candidate | prediction | observed |
|---|---|---|
| count ratio | about 3x, v2e higher; no strong sense yet | 1.463, right direction, high by 2x |
| ON share | v2e more balanced; maa is already near 0.5 so there is little room | 0.4957 against maa's 0.4918, more balanced as called, and within tolerance |
| per-pixel correlation | high; no reason for the events to land elsewhere | 0.9784, called correctly |
| on-frame-instants | not predicted | 0.0004; I predicted 1.0 and was wrong |
| biggest contributors | sub-frame timestamps and multi-event emission | half right: multi-event is worth 63% of maa's error, sub-frame timing worth nothing at this sampling rate |

The count-ratio guess is really a guess about how many thresholds a pixel
crosses between frames at 25 fps with C = 0.3.

## Status

The match pass has run twice against v2e 1.5.1: on 2026-09-08 with the old
single-event `simulate`, and on 2026-12-10 after multi-event emission and
spread timestamps landed. The clean and noisy passes have not run. Both
need `--slomo`, which is SuperSloMo frame interpolation on the CPU here.

Before v2e was installed the harness was smoke-tested with a fake v2e file,
maa's own noisy stream in v2e's text format. Loader, conversion, diff and
verdict ran end to end, and the count ratio and ON share landed exactly on
their bounds, as they must: the fake v2e was the noise model the
tolerances came from.

## Findings, match pass rerun, 2026-12-10

`simulate` now fires one event per full C crossed and steps its reference by
the C's that fired, and spreads a pixel's events evenly across the frame
interval with the last one on the frame. Same window, flags and v2e run as
September; September's outputs are in `out/before_multiemission/`.

| | maa, 2026-09-08 | maa, 2026-12-10 | v2e |
|---|---|---|---|
| events | 759,219 | 1,099,378 | 1,110,551 |
| count ratio, v2e / maa | 1.463 | 1.010 | |
| per-pixel count correlation | 0.9784 | 0.9992 | |
| gain (magnitude carried) | 0.4525 | 0.8942 | 0.8959 |
| best RMSE | 0.3302 at alpha 1 | 0.1212 at alpha 0 | 0.1215 at alpha 0 |

Predicted before the rerun: count ratio 1.0 plus or minus 0.1, gain 0.8 to
0.9. Both landed.

- The count gap is closed. 1.010 sits inside the 1.03 band, and the two
  streams now agree per pixel at 0.999.
- maa's error fell 63%, the figure September's attribution predicted, and
  now matches v2e's to 0.0003. The leak stopped paying: at alpha 1 maa scores
  0.2633, twice its alpha-0 error. In September the leak was suppressing
  maa's own defect.
- Gain is 0.89 for both, not 1.0. A stepped reference keeps whatever is
  under C when the clip ends, and it trails the brightness, so 79.7% of the
  pixels that moved at least C finish with their events short of the truth.
  Pixels that moved at least 3C reach 0.927. That is the resolution of a
  sensor that reports in steps of C, not a defect.
- What still separates the emitters (maa against v2e snapped) is worth
  -0.0003 RMSE here. v2e's linear darks are the remaining model difference,
  and this window is mostly bright turf.

**Same-instant bursts.** The first rerun stamped a pixel's whole burst at
k/fps, and maa's own noise model then threw away 28.5% of the stream.
Refractory (5 ms) keeps one event of a burst that shares a time, and jitter
spreads it by only about 2 ms. Noisy against clean went from 1.047 to 0.740;
32.1% of clean events are the second or later in their pixel's frame.
Spreading the burst fixes it. Through the noise model, against 1.0346 with
refractory off:

| where a pixel's n events go | lost to refractory |
|---|---|
| all on k/fps | 28.5% |
| evenly across the interval, last on k/fps (what `simulate` does) | 0.8% |
| v2e's: one step per frame, the interval over the frame's largest burst | 10.7% |

**Exact frame instants.** Written as `(k-1)/fps + (1/fps)*(slice/n)`, the
last event of a burst lands one rounding step after k/fps for 8.7% of
bursts, and `reconstruct`'s `<=` then counts it a frame late: RMSE 0.1279
instead of 0.1212. `simulate` computes `((k-1) + slice/n)/fps`, which for
the last event is the same single division as `k/fps`, so it lands exactly.
The spec runs at 2 fps, where 1/fps is exact, so the tests could not see it.

**On-frame-instants.** The reference is now maa's own share, 0.6792: one
event per pixel-frame that fired. v2e reads 0.0004, because its step is set
by the frame's largest burst, so even a lone event fires one step into the
interval. At frame-rate reconstruction the difference is worth nothing
(v2e snapped against as emitted: +0.0000).

**Bad Apple.** Ten seconds (frames 1650 to 1950, 240x180, C = 0.2), mean
error against the source in 0-1 intensity:

| stream | events | error |
|---|---|---|
| hold frame 0 | | 0.367 |
| maa, 2026-09-23 | 1,553,026 | 0.316 |
| maa, 2026-12-10 | 47,301,685 | 0.014 |
| v2e | 16,341,658 | 0.031 |

maa now fires 2.9x v2e's events, and the whole surplus sits where a
transition touches the dark range, where the two brightness curves differ:

| transition | maa | v2e | ratio |
|---|---|---|---|
| both frames below 20/255 | 14,481,901 | 1,116,385 | 12.97 |
| one below, one at or above | 31,047,323 | 13,497,914 | 2.30 |
| both at or above 20/255 | 1,772,461 | 1,727,359 | 1.03 |

Where both frames are in the range where both simulators take a log, the
counts agree to 3%, as on the race clip. Black to white is 69 C under
`log(I + 1e-6)` and 28 C under v2e's `lin_log`, and most of this clip is
black-white edges. So the lower error is not evidence that maa is the
better model here; it spends 2.9x the events on a dark response no real
pixel has. The dark curve is listed under Limitations in the top-level
README, documented rather than tuned.

## Findings, match pass, 2026-09-08 (before multi-event emission)

Superseded by the rerun above; kept because it is the measurement that
justified the change.

Headline window, 145 frames of 112x384 at 25 fps, C = 0.3. v2e 1.5.1 with
every noise and bandwidth knob zeroed and both thresholds set to 0.3.
Raw output in `out/diff.md`, `out/cost.md`, `out/diff.png`.

The two simulators agree on **where** and disagree on **how many**.

| | maa | v2e |
|---|---|---|
| events | 759,219 | 1,110,551 |
| ON share | 0.4918 | 0.4957 |
| pixels touched | 83.47% | 83.47% |
| pixels only one stream touched | 0 | 0 |
| per-pixel count correlation | | 0.9784 |
| per-frame count correlation | | 0.9882 |

Not one pixel fires in one stream and not the other. The threshold-crossing
logic agrees; the whole gap is event count per pixel and placement in time.

**Multiple events per jump: confirmed, and it is the dominant defect.** The
count ratio is 1.463, well beyond the 1.05 bound. The extra 351,332 events
are multi-event emission and not v2e's `lin_log` dark compression: they
correlate at 0.85 with maa's own per-pixel count and at -0.06 with pixel
brightness, and the ratio is flat at 1.34 to 1.54 across brightness deciles
with no monotonic trend.

The cost is large. Reconstructing from each stream and scoring against the
source video, each at its own best leak:

| stream | best alpha | RMSE |
|---|---|---|
| all zeros | | 0.3913 |
| maa | 1 | 0.3302 |
| v2e | 0 | 0.1215 |

maa's reconstruction of this clip is 16% better than a black frame. v2e's is
69% better. Adopting multi-event emission removes 63% of maa's error.

There is a second reading in that table worth keeping. maa needs a leak and
v2e does not. Snapping to a single event per crossing loses magnitude in a
way that accumulates, and the leak is maa paying to suppress its own defect.
Fix the emission and the leak stops earning its place on clean streams,
which also moves the alpha sweep's conclusions.

**Sub-frame timestamps: not confirmed here.** Snapping v2e's timestamps onto
the frame grid changes the score by -0.4%, i.e. snapping is fractionally
better. At frame-rate reconstruction the candidate is invisible by
construction. It is not refuted, it is unmeasured, and measuring it needs
reconstruction above the source rate.

**FPN, dead pixels, asymmetric thresholds, shot noise, bandwidth: untested.**
All are zeroed on v2e's side by the `match` preset. They belong to the clean
and noisy passes.

### Why a 1.46x count gap costs 63% of the error

The count ratio looks mild. The amplitude error it produces does not.

Sum every event's ±C per pixel across the whole clip and regress that on the
true log change from first frame to last:

| stream | gain | RMSE |
|---|---|---|
| maa | 0.4525 | 0.5056 |
| v2e | 0.8959 | 0.1427 |

maa carries 45% of the real magnitude. The missing events are not a random
46%, they are concentrated in the largest excursions, and losing them is
permanent: `simulate` snaps its reference to the current value after firing,
so whatever exceeded C in that frame is discarded rather than deferred. A
5C jump becomes one event and 80% of it is gone for good. Being a gain error
rather than noise, it also does not average out over time, which is why
maa's reconstruction needs a leak and v2e's does not.

The source frames predict all of this without either simulator. Per-frame
log jumps on this clip:

| percentile | jump |
|---|---|
| 50 | 0.07 C |
| 90 | 1.11 C |
| 95 | 1.77 C |
| 99 | 3.38 C |

11.1% of pixel-frames cross at least one threshold, 4.0% cross two, 1.5%
cross three. Among crossings the mean is 1.97 C, so a stepped-reset emitter
would fire 1.55 events per crossing against maa's 1. Measured ratio: 1.463.

Worth being honest about what v2e added here. The defect and its size were
both derivable from the video alone, and the ratio was predictable to within
6%. What v2e contributed is an independent implementation reaching gain
0.8959, which sets the target and shows the remaining 10% is where the hard
part starts.
