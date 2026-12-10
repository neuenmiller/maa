"""Contract tests for maa.simulate — sparse (x, y, t, p) event stream.

Run with:  pytest        (or: pytest tests/test_simulate.py)

The scenario and the expected events below are the SPEC — hand-computed by
the owner. Everything else here is plumbing (Claude-written): the same
assertions as before, reorganised into pytest test functions so failures
localise and the suite runs under one `pytest` invocation.

Contract simulate() must satisfy:
    simulate(frames, fps, threshold_c) -> (x, y, t, p)
    four equal-length 1-D arrays; x, y integer; t float (seconds); p signed
    int (+1/-1); a pixel's n events on the frame k -> k+1 transition split
    (k/fps, (k+1)/fps] into n equal slices, one event at the end of each,
    so the last (or only) one is stamped t = (k+1)/fps; output
    nondecreasing in t.
"""
import numpy as np
import pytest

from maa.simulate import simulate

# --- the spec (owner's) ---------------------------------------------------
# Three 1x3 frames — pixels A, B, C (intensity in [0,1]):
#   A: 0.3 -> 0.3 -> 0.3   constant            -> never fires
#   B: 0.2 -> 0.4 -> 0.4   doubles once, then steady
#   C: 0.4 -> 0.2 -> 0.2   halves once, then steady
frames = np.array([
    [[0.3, 0.2, 0.4]],
    [[0.3, 0.4, 0.2]],
    [[0.3, 0.4, 0.2]],
])

# A doubling is log(2) ~= 0.69 in log-space, comfortably above this threshold.
C = 0.5

# fps=2.0 deliberately: makes t = 0.5, which catches both "forgot to divide
# by fps" (t=1) and "multiplied instead" (t=2). fps=1.0 would hide either bug.
FPS = 2.0

# Worked out by hand:
#   transition 0 (frames 0->1, observed at frame 1, t = 1/2.0 = 0.5):
#     A steady -> nothing;  B doubled -> ON at (x=1,y=0);  C halved -> OFF at (x=2,y=0)
#   transition 1 (frames 1->2): nothing changed -> NO events. The reset test:
#     B and C are still bright/dark vs frame 0, but their reference moved when
#     they fired, so they must not fire again.
EXPECTED = [  # (x, y, t, p), sorted by (t, x)
    (1, 0, 0.5, +1),
    (2, 0, 0.5, -1),
]


# --- plumbing (Claude-written) --------------------------------------------
@pytest.fixture
def events():
    """simulate() on the spec scenario, unpacked to four numpy arrays."""
    result = simulate(frames, fps=FPS, threshold_c=C)
    assert isinstance(result, (tuple, list)) and len(result) == 4, (
        "simulate() must return a 4-tuple (x, y, t, p); "
        f"got {type(result).__name__}"
        + (f" of length {len(result)}" if hasattr(result, "__len__") else "")
        + ". A dense (T-1, H, W) map is the old contract."
    )
    return tuple(np.asarray(a) for a in result)


def test_returns_four_1d_arrays_of_equal_length(events):
    x, y, t, p = events
    for name, arr in (("x", x), ("y", y), ("t", t), ("p", p)):
        assert arr.ndim == 1, f"{name} should be 1-D, got shape {arr.shape}"
    assert len(x) == len(y) == len(t) == len(p), (
        f"arrays must be equal length, got "
        f"x:{len(x)} y:{len(y)} t:{len(t)} p:{len(p)}"
    )


def test_dtypes(events):
    x, y, t, p = events
    assert x.dtype.kind in "ui", f"x must be integer (indices), got {x.dtype}"
    assert y.dtype.kind in "ui", f"y must be integer (indices), got {y.dtype}"
    assert t.dtype.kind == "f", f"t must be float (seconds), got {t.dtype}"
    assert p.dtype.kind == "i", f"p must be signed int (holds -1), got {p.dtype}"


def test_time_is_nondecreasing(events):
    _, _, t, _ = events
    assert np.all(np.diff(t) >= 0), "events must come out in nondecreasing t order"


def test_matches_hand_computed_events(events):
    x, y, t, p = events
    order = np.lexsort((x, t))  # sort by (t, x); within-transition order is free
    got = list(zip(x[order].tolist(), y[order].tolist(),
                   t[order].tolist(), p[order].tolist()))
    # exact-count check doubles as the reset test: 3+ events => reset failed;
    # 1 or fewer => threshold test failed.
    assert len(got) == len(EXPECTED), (
        f"expected {len(EXPECTED)} events, got {len(got)}: {got}"
    )
    for (gx, gy, gt, gp), (ex, ey, et, ep) in zip(got, EXPECTED):
        assert (gx, gy, gp) == (ex, ey, ep) and np.isclose(gt, et), (
            f"event mismatch: got {(gx, gy, gt, gp)}, expected {(ex, ey, et, ep)}"
        )


# --- multi-emission spec (owner's, 2026-10-27) ----------------------------
# The rule being specified: one event per full C crossed, and the reference
# steps by the C's that fired instead of snapping to the current brightness.
# Each case is one pixel over three frames, brightness written as log
# intensity in multiples of C, expected events as (ON, OFF) counts per
# transition. "below threshold" is a guard: it passes on the snapping code
# too. The rest describe the new rule and fail on the snapping code.
MULTI_C = 0.5
MULTI_CASES = {
    # name               log brightness (x C)   (ON, OFF) per transition
    "2.7C then steady": ([0, 2.7, 2.7],        [(2, 0), (0, 0)]),
    "exactly 2C":       ([0, 2, 2],            [(2, 0), (0, 0)]),
    "falls back to 0":  ([0, 2.7, 0],          [(2, 0), (0, 2)]),
    "below threshold":  ([0, 0.9, 0.8],        [(0, 0), (0, 0)]),
    "OFF mirror":       ([0, -2.7, -2.7],      [(0, 2), (0, 0)]),
    "leftover carries": ([0, 2.7, 3.2],        [(2, 0), (1, 0)]),
}
# The A/B/C spec above holds unchanged under this rule (owner, 2026-10-27):
# B's jump is log(2)/0.5 = 1.39 C, one full C, so one ON and no repeat.


# --- plumbing (Claude-written) --------------------------------------------
# simulate() logs its input as log(I + 1e-6), so a frame built as
# exp(L) - 1e-6 comes back as exactly L. Without that, "exactly 2C" lands
# about 1e-6 C short of the boundary and tests float noise instead of the
# rule. The -2.0 offset keeps intensities inside [0, 1]; with C = 0.5 every
# whole multiple of C used above survives the round trip exactly.
SIM_EPS = 1e-6     # must match eps inside simulate()
LOG_OFFSET = -2.0


def frames_from_log(columns, c):
    """(T, 1, N) intensity frames whose log is LOG_OFFSET + columns * c."""
    L = LOG_OFFSET + np.asarray(columns, dtype=float).T * c
    return (np.exp(L) - SIM_EPS)[:, None, :]


def counts_per_transition(x, t, p, pixel, n_transitions):
    """(ON, OFF) for one pixel, per transition. An event belongs to
    transition k when k-1 < t*fps <= k: today's stamping at k/fps, and any
    later spreading that stays inside the interval."""
    k = np.ceil(t * FPS - 1e-9).astype(int)
    mine = x == pixel
    return [(int(np.sum(mine & (k == i) & (p == 1))),
             int(np.sum(mine & (k == i) & (p == -1))))
            for i in range(1, n_transitions + 1)]


@pytest.mark.parametrize("levels, expected", list(MULTI_CASES.values()),
                         ids=list(MULTI_CASES))
def test_multi_emission(levels, expected):
    x, _, t, p = (np.asarray(a) for a in
                  simulate(frames_from_log([levels], MULTI_C), FPS, MULTI_C))
    got = counts_per_transition(x, t, p, 0, len(expected))
    assert got == expected, (
        f"(ON, OFF) per transition: got {got}, expected {expected}"
    )


def test_multi_emission_pixels_are_independent():
    """All cases side by side in one 1xN image give the same answers."""
    levels = [lv for lv, _ in MULTI_CASES.values()]
    x, _, t, p = (np.asarray(a) for a in
                  simulate(frames_from_log(levels, MULTI_C), FPS, MULTI_C))
    for pixel, (name, (_, expected)) in enumerate(MULTI_CASES.items()):
        got = counts_per_transition(x, t, p, pixel, len(expected))
        assert got == expected, (
            f"{name} (pixel {pixel}): got {got}, expected {expected}"
        )


# --- burst timing spec (owner's, 2026-12-10) ------------------------------
# The rule being specified: a pixel's n events in transition k share the
# interval ((k-1)/fps, k/fps] equally, each at the end of its 1/n slice, so
# the last lands on the frame and a lone event stays at k/fps. A pixel's
# times depend on its own n only. Brightness as in MULTI_CASES (multiples
# of MULTI_C), expected events as (pixel, t, polarity). Both cases fail on
# the same-stamp code, which puts a whole burst at k/fps.
TIMING_CASES = {
    # name                log brightness per pixel (x C)   (pixel, t, p)
    "3 ON in frame 1->2": ([[0, 0, 3]],
                           [(0, 2/3, +1), (0, 5/6, +1), (0, 1.0, +1)]),
    "Q left of P":        ([[0, 0, -1], [0, 0, 3]],
                           [(0, 1.0, -1),
                            (1, 2/3, +1), (1, 5/6, +1), (1, 1.0, +1)]),
}
# "Q left of P" also checks order. The arrays come out of simulate pixel by
# pixel, so with Q first, spreading without reordering puts Q's event at 1.0
# ahead of P's at 2/3 and t runs backwards.


@pytest.mark.parametrize("levels, expected", list(TIMING_CASES.values()),
                         ids=list(TIMING_CASES))
def test_burst_timing(levels, expected):
    x, _, t, p = (np.asarray(a) for a in
                  simulate(frames_from_log(levels, MULTI_C), FPS, MULTI_C))
    # 1e-9 slack: two events tied at k/fps may differ by a rounding error.
    assert np.all(np.diff(t) >= -1e-9), f"t runs backwards: {t.tolist()}"
    got = sorted(zip(x.tolist(), t.tolist(), p.tolist()))
    want = sorted(expected)
    assert len(got) == len(want), f"expected {len(want)} events, got {got}"
    for g, w in zip(got, want):
        assert (g[0], g[2]) == (w[0], w[2]) and g[1] == pytest.approx(w[1]), (
            f"(pixel, t, p): got {got}, expected {want}"
        )


# --- exact frame instants (owner's rule, 2026-12-10) ----------------------
# A pixel's last (or only) event of transition k lands on k/fps bit for bit,
# not just close to it: reconstruct() bins with an exact `<=`, so an event one
# rounding step late counts a frame late. The spec above runs at 2 fps, where
# 1/fps is exact in binary and no formula can miss; 25 and 30 fps are not.
# Three pixels swing up and back every frame, firing bursts of 1, 2 and 3 in
# each of 60 transitions. No swing sits near a multiple of C, and the start
# level survives the round trip exactly, so the counts cannot wobble and only
# the timing is under test.
EXACT_SWINGS = [1.2, 2.5, 3.5]     # x C above the start, on odd frames
EXACT_FRAMES = 61


@pytest.mark.parametrize("fps", [25.0, 30.0])
def test_last_event_lands_exactly_on_the_frame(fps):
    levels = [[s * (k % 2) for k in range(EXACT_FRAMES)] for s in EXACT_SWINGS]
    x, _, t, _ = (np.asarray(a) for a in
                  simulate(frames_from_log(levels, MULTI_C), fps, MULTI_C))
    k = np.ceil(t * fps - 1e-9).astype(int)
    misses = []
    for pixel in range(len(EXACT_SWINGS)):
        for i in range(1, EXACT_FRAMES):
            mine = t[(x == pixel) & (k == i)]
            assert len(mine) > 0, f"pixel {pixel} fired nothing in transition {i}"
            if mine.max() != i / fps:
                misses.append((pixel, i, float(mine.max())))
    assert not misses, (
        f"{len(misses)} bursts miss k/fps exactly, e.g. (pixel, k, t) {misses[:3]}"
    )
