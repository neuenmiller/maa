"""Event simulation from video.

Converts a high-fps intensity video into a stream of brightness-change
events. Each pixel emits an event or multiple when its log-intensity crosses a
contrast threshold C or a step change of C since its last event, carrying (x, y, t, polarity).
A pixel's events from one frame transition are spread evenly across the time between the two frames, the last one landing on the later frame.

This is the frame-interpolated approach: events are derived from
differences between (optionally upsampled) frames, not from a true
continuous photocurrent. See README Limitations.
"""

import numpy as np

def simulate(frames, fps, threshold_c):
    eps = 1e-6
    L = np.log(frames + eps)
    T, H, W = frames.shape
    x_series = []
    y_series = []
    t_series = []
    p_series = []

    latest_ref = L[0].copy()

    for i in range(1, T):
        frame = L[i]

        diff = frame - latest_ref
        event_per_p = np.trunc(diff / threshold_c).astype(np.int32)
        latest_ref += event_per_p * threshold_c

        ys, xs = np.nonzero(event_per_p)
        counts = event_per_p[ys, xs]
        n = np.abs(counts)

        # multi-emission
        ys = np.repeat(ys, n)
        xs = np.repeat(xs, n)
        ps = np.repeat(np.sign(counts), n)

        #spreading out multi-emission
        count_along = np.arange(len(xs))
        group_start = np.cumsum(n) - n
        group_start = np.repeat(group_start, n)
        slice_number = count_along - group_start + 1
        n_repeat = np.repeat(n, n)
        ts = ((i-1)/fps) + (1 / fps) * (slice_number / n_repeat)

        order = np.argsort(ts, kind="stable")
        xs, ys, ts, ps = xs[order], ys[order], ts[order], ps[order]

        x_series.append(xs)
        y_series.append(ys)
        t_series.append(ts)
        p_series.append(ps)

    return np.concatenate(x_series), np.concatenate(y_series), np.concatenate(t_series), np.concatenate(p_series)
