"""Tolerances for the four principal metrics. Owner's spec, decided 2026-09-08.

A verdict here is a status change on the sophistication board in the
top-level README, not a pass or fail of the harness. Nothing exits non-zero,
because nothing has gone wrong: two different pixel models are expected to
differ, and the only question is whether they differ enough to justify
building something.

    within tolerance  the diff cannot justify that candidate; it stays
                      `proposed`, with the measured number recorded so the
                      next person does not re-open it
    beyond tolerance  the candidate is live: it goes to the downstream check
                      (reconstruct from both streams, score against ground
                      truth) and becomes `confirmed` only if the
                      reconstruction actually moves

Every bound is an interval with its reference, and carries the sentence
that justifies it. Numbers come from noise_floor.py on the headline window
with five seeds. Each sits at the level of the WIDER of the two floors,
plus that floor's spread as margin: camera-to-camera (the detection floor,
below which a difference is indistinguishable from re-rolling the seed) for
the correlation, noise-on-vs-off (the relevance floor, below which a
difference is smaller than a knob already in the codebase) for the rest.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    name: str
    shape: str                  # factor | absolute | floor | exact
    bound: float
    candidate: str
    why: str
    passes: tuple = ("match", "noisy")

    def check(self, measured: float, reference: float | None = None):
        """-> (verdict, the interval as text). Verdict is 'within' or 'beyond'."""
        if self.shape == "factor":            # scale-free quantity, multiplicative band
            lo, hi = 1 / self.bound, self.bound
        elif self.shape == "absolute":        # fixed 0-1 scale, band around the reference
            if reference is None:
                raise ValueError(f"{self.name} needs a reference")
            lo, hi = reference - self.bound, reference + self.bound
        elif self.shape == "floor":           # one-sided: better than the floor is not a finding
            lo, hi = self.bound, float("inf")
        elif self.shape == "exact":
            lo = hi = self.bound
        else:
            raise ValueError(self.shape)
        text = (f">= {lo:.4g}" if hi == float("inf") else
                f"= {lo:.4g}" if lo == hi else f"{lo:.4g} to {hi:.4g}")
        ok = (lo - 1e-9) <= measured <= (hi + 1e-9)
        return ("within" if ok else "beyond"), text


PRINCIPAL = [
    Tolerance(
        name="count ratio",
        shape="factor", bound=1.05,
        candidate="multiple events per over-threshold jump",
        why="maa's own noise model moves the count by 4.7% (level 1.047, spread "
            "0.001 across seeds). A difference smaller than a knob already in "
            "the codebase does not justify a new feature. Rounded up from 1.048.",
    ),
    Tolerance(
        name="ON share",
        shape="absolute", bound=0.023,
        candidate="asymmetric ON/OFF thresholds",
        why="the noise model shifts the share from 0.4918 to 0.515, i.e. 0.023, "
            "and seeds move it by 0.0005. Same relevance argument as the count. "
            "Symmetric although the noise is all-ON, because that bias belongs "
            "in the reference (clean maa on the match pass, noisy maa on the "
            "noisy pass) and v2e can differ either way.",
    ),
    Tolerance(
        name="per-pixel corr",
        shape="floor", bound=0.955,
        candidate="per-pixel threshold variation (FPN), dead pixels",
        why="two cameras of the same model agree only to 0.9585-0.9646 on where "
            "events land, so here the detection floor is the wider one: asking "
            "v2e to agree with maa better than maa agrees with itself is "
            "meaningless. Floor at the minimum less its spread.",
    ),
    Tolerance(
        name="on frame instants",
        shape="exact", bound=1.0,
        candidate="sub-frame timestamps",
        why="maa stamps every event at k/fps by construction, so anything below "
            "1.0 is sub-frame timing and no band is needed. Not checked on the "
            "noisy pass: jitter alone drives it to 0.0004 on both sides.",
        passes=("match",),
    ),
]


def report(measured: dict, reference: dict, pass_name: str) -> str:
    """The verdict table plus the reasoning behind each bound, as markdown."""
    head = [f"**Principal metrics, {pass_name} pass**", "",
            "| metric | measured | tolerance | verdict | candidate |",
            "|---|---|---|---|---|"]
    notes, live = [], []
    for t in PRINCIPAL:
        value = measured[t.name]
        if pass_name not in t.passes:
            head.append(f"| {t.name} | {value:.4g} | not checked on the "
                        f"{pass_name} pass | - | {t.candidate} |")
            continue
        verdict, text = t.check(value, reference.get(t.name))
        head.append(f"| {t.name} | {value:.4g} | {text} | {verdict} | {t.candidate} |")
        if verdict == "beyond":
            live.append(t.candidate)
        notes.append(f"- **{t.name}** {text}. {t.why}")
    tail = ["", "Live candidates, for the downstream check: "
            + (", ".join(dict.fromkeys(live)) if live else "none.")]
    return "\n".join(head + tail + [""] + notes)
