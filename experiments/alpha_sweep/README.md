# alpha sweep

How much leak should `reconstruct()` carry? `alpha=0` integrates and drifts.
`alpha>0` leaks toward zero, which bounds the drift and also forgets the
scene. One frozen clean stream, one noisy stream per background rate, a
reconstruction per alpha, scored as RMSE against the true log-intensity
change since frame 0 (same `eps` as `simulate`, same zero as `reconstruct`,
so nothing is fitted).

```bash
pip install -e ".[plot]"
python experiments/alpha_sweep/sweep.py            # ~1 min, synthetic scene
```

![alpha sweep](../../results/alpha_sweep.png)

Scene: 64x96 at 240 fps, 2 s, a soft blob crossing a graded background for
1.2 s and then holding still. Noise at demo defaults except jitter 0.5 ms and
refractory 1 ms (the frame interval is 4.2 ms; the demo's 5 ms eats real
events). Hot pixels follow the background rate the way `make_hot_p` defines
them. The sensor seed is fixed across levels, so it is one sensor getting
noisier, not a different sensor per row. Raw numbers in `sweep.csv`.

Rerun 2026-12-10 with multi-event emission. On this scene it changed
almost nothing: the clean stream gained 108 events (13,207 to 13,315),
because the soft edges keep most per-frame changes under one threshold.

| bg ev/px/s | best alpha (1/s) | RMSE at best | RMSE at alpha=0 |
|---|---|---|---|
| none | 0 | 0.081 | 0.081 |
| 0.03 | 0 | 0.105 | 0.105 |
| 0.1 | 0.25 | 0.192 | 0.201 |
| 0.3 | 2 | 0.328 | 0.484 |
| 1 | 32 | 0.371 | 1.48 |
| 3 | 256 (ladder edge) | 0.373 | 3.73 |
| 10 | 256 (ladder edge) | 0.375 | 8.58 |

## What it says

- The best alpha climbs with noise: 0 up to 0.03 ev/px/s, 0.25 at 0.1, 2 at
  0.3. The U is shallow at 0.1 and clear at 0.3.
- Outputting all zeros scores 0.372 on this scene, the horizontal line in
  the left panel. From 1 ev/px/s up nothing beats it. A leak large enough to
  kill the drift also kills the blob, and every curve converges on that line
  from above. Past that point the sweep measures how fast you can forget, not
  how well you can reconstruct.
- Hot pixels do most of the damage at realistic rates. With
  `--hot-fraction 0` the error at 0.1 ev/px/s drops from 0.192 to 0.110 and
  at 0.3 from 0.328 to 0.163, and the best alpha goes back to 0 at both. What the
  leak is fighting is 0.7 % of pixels at 50x the background rate with a
  Pareto tail, not the background itself.
- The clean floor is 0.081, not 0, and it is not a defect. At alpha 0 the
  reconstruction is exactly the reference, start + C x (ONs - OFFs), so the
  error is exactly the gap each pixel still holds below C: the part of a
  change too small to fire. Any threshold sensor carries it, and a smaller C
  shrinks it. No alpha touches it. (Until 2026-12-10 this bullet blamed
  `simulate`'s single-event snap; fixing the snap moved the floor by 0.001,
  so that was wrong.)
- Right panel, still phase: the scene is not changing, so with no leak all
  of the growth is integrated noise. With the leak the growth stops. What
  the blob itself does under the leak during the still phase is the question
  left open in the reconstruct reading notes; the panel answers it.

## Caveats

- One scene, one seed. The numbers move with contrast, speed and the noise
  realisation. The shape should not.
- RMSE over every pixel and frame, so the static background (most pixels)
  and the still phase (40 % of frames) weigh heavily. Scored on the blob
  alone, smaller alphas would win.
- `--input` accepts a clip. Until 2026-12-10 a 25 fps clip mostly measured
  `simulate`'s single-event loss. That loss is gone, so a real clip should
  now say something about the leak itself. Not yet run.
