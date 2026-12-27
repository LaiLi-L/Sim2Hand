"""Phase accumulation on the ticks actually observable by the host."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, ulp


@dataclass(frozen=True)
class Sample:
    target: float
    actual: float
    missed: int
    ordinal: int


class Clock:
    """Use source ticks for fixed dt, absolute simulation deadlines for variable dt.

    The initial condition is outside (0,T]. A jump to k contributes at most one
    observed sample, never invented copies of missing states.
    """

    def __init__(self, base, target, *, variable=False, legacy_deadlines=False):
        source, rate = Fraction(str(base)), Fraction(str(target))
        if not 0 < rate <= source:
            raise ValueError(
                "record_hz must be positive and <= the observable source rate"
            )
        self.p, self.q = (rate / source).as_integer_ratio()
        self.period = 1 / rate
        self.base = float(source)
        self.variable = variable
        self.deadline_ulps = 0 if legacy_deadlines else 2
        self.reset()

    def reset(self, tick=0, sim_time=0.0):
        self.begin_tick = self.tick = tick
        self.origin = self.time = float(sim_time)
        self.count = self.missed = self.deadline = 0
        self.missing_ticks = 0

    def advance(self, tick, sim_time=None):
        if not isinstance(tick, int) or tick <= self.tick:
            raise ValueError(
                "Repeated or reversed source tick. Start a new segment after reset."
            )
        t = (
            self.origin + (tick - self.begin_tick) / self.base
            if sim_time is None
            else float(sim_time)
        )
        if not isfinite(t) or t <= self.time:
            raise ValueError(
                "Simulation time did not advance. Skip paused steps or reset the segment."
            )
        if self.variable:
            if sim_time is None:
                raise ValueError("Variable dt requires observed simulation time")
            elapsed = Fraction(str(t)) - Fraction(str(self.origin))
            due, remainder = divmod(elapsed, self.period)
            # An accumulated float (e.g. six 1/60 steps) can land just below
            # its deadline. Never borrow a meaningful fraction of a period.
            if self.deadline_ulps and float(self.period - remainder) <= min(
                self.deadline_ulps * max(ulp(t), ulp(self.origin)),
                1e-6 * float(self.period),
            ):
                due += 1
        else:
            if sim_time is not None:
                # Use the actual tick distance, including any unobserved ticks.
                # PhysX can accumulate a single-precision dt in a double clock.
                expected = (tick - self.begin_tick) / self.base
                tolerance = max(1e-6, 1e-6 * expected, 2 * ulp(t), 2 * ulp(self.origin))
                if abs((t - self.origin) - expected) > tolerance:
                    raise ValueError(
                        f"Fixed-rate clock mismatch at tick {tick}: expected "
                        f"{expected:g} s since segment start, got {t - self.origin:g} s. "
                        "Check clock.hz or declare clock.variable=True for variable dt."
                    )
            due = (tick - self.begin_tick) * self.p // self.q
        self.missing_ticks += tick - self.tick - 1
        self.tick, self.time = tick, t
        if due <= self.deadline:
            return None
        missed = due - self.deadline - 1
        self.deadline, self.count = due, self.count + 1
        self.missed += missed
        return Sample(self.origin + float(due * self.period), t, missed, due)
