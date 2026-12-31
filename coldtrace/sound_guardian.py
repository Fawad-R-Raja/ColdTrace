"""Exposure-budget guardian with a provable bound.

Paper: Section 10, Bounding Cumulative Exposure.

Three components replace those of :mod:`coldtrace.guardian`, which bounds exposure
empirically but not by construction:

* a **one-sided observer** (Proposition 1). The gain switches on the sign of the
  innovation, so the estimate warms at least as fast as any admissible food node
  and cools at most as slowly. Given a bracket tau_up <= tau_f <= tau_down and
  T_hat(0) >= T_f(0), the error T_hat - T_f never becomes negative, in continuous
  time and under forward Euler with dt <= tau_up.

* a **sound reserve**. No single-exponential recovery estimate is sound on this
  population, because the air time constant is not negligible against the food's.
  The reserve is instead the crossing time of the two-node system under the
  thermostatic recovery law the guardian itself commands, evaluated at the worst
  corner of a parameter box and saturating at the budget.

* a **defrost-aware override**. The adversary holds command authority, not
  firmware, so a commanded defrost and the controller's own scheduled defrost are
  distinguishable. With ``honour_defrost`` the guardian refuses the first through
  its command filter and leaves the second alone, rather than suppressing
  maintenance indefinitely.

The accumulator is selectable: ``release_frac < 0`` never hands back (the
latching policy the paper adopts), otherwise control returns once the committed
total falls below ``release_frac * budget``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .attacks import Commands
from .defences import Actuation, Defence
from .params import Config, DefenceSpec

# Corner of the parameter box that maximises recovery time. Four of these six
# directions follow from the comparison theorem for cooperative systems; the two
# acting through the food node, C_food and h_af, are verified numerically against
# full enumeration of all 64 corners (paper Section 10.5).
WORST_CORNER = {"C_air": +1, "C_food": +1, "UA": +1, "h_af": -1,
                "Q_comp": -1, "T_room": +1}


def recovery_hours(p: Dict[str, float], Tf0: float, cap_h: float, setpoint: float,
                   hysteresis: float, theta: float, q_extra: float = 0.0,
                   dt: float = 10.0) -> float:
    """Exposure a hard re-chill from ``Tf0`` costs, capped at ``cap_h``.

    Integrates the two-node plant under the guardian's own recovery law, with the
    compressor held on while the air is above ``setpoint - hysteresis``, rather
    than with the compressor pinned on, which recovers about 0.8 h faster in the
    median and would make the reserve anti-conservative. ``q_extra`` is a steady
    heat load standing for door openings during the recovery.
    """
    Ta = Tf = Tf0
    hours = 0.0
    for _ in range(int(cap_h * 3600 / dt)):
        comp = Ta > setpoint - hysteresis
        q = p["h_af"] * (Tf - Ta)
        Ta += (p["UA"] * (p["T_room"] - Ta) + q - p["Q_comp"] * comp + q_extra) / p["C_air"] * dt
        Tf += -q / p["C_food"] * dt
        if Tf > theta:
            hours += dt / 3600
        else:
            return hours
    return cap_h


def worst_door_duty(cfg: Config, window_h: float = 2.0) -> float:
    """Largest share of any ``window_h`` interval spent with the door open."""
    d = cfg.controller.door_duration_min / 60.0
    openings = sorted(cfg.controller.door_openings)
    if not openings:
        return 0.0
    worst = max(sum(1 for o in openings if a - window_h / 2 <= o <= a + window_h / 2)
                for a in openings) * d / window_h
    return min(worst, 1.0)


@dataclass
class Reserve:
    """Monotone lookup of committed re-chill exposure against the estimate."""
    grid: np.ndarray
    table: np.ndarray
    budget_h: float

    def __call__(self, T_hat: float, theta: float) -> float:
        """Committed re-chill exposure at ``T_hat``, never below the true value.

        The table is sampled at ``points`` knots and the true reserve rises almost
        vertically where a re-chill stops fitting inside the budget. Interpolating
        across that cliff reads low, measured at up to 1.72 h of a 2 h budget on
        every appliance tested, which makes the trip condition fire late and breaks
        the upper bound the guarantee rests on. Taking the first knot at or above
        ``T_hat`` is conservative by construction, since the table is non-decreasing.
        """
        if T_hat <= theta:
            return 0.0
        j = int(np.searchsorted(self.grid, T_hat, side="left"))
        if j >= len(self.table):
            return float(self.budget_h)
        return float(self.table[j])


def build_reserve(cfg: Config, spec: DefenceSpec, box_frac: float = 0.10,
                  points: int = 60, top_C: float = 25.0) -> Tuple[Reserve, float, float]:
    """Precompute the reserve table and the observer bracket for one appliance.

    Returns ``(reserve, tau_up_h, tau_down_h)``. The table is built once per
    appliance and interpolated at run time, so the controller does no integration.
    """
    P = cfg.plant
    nominal = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA,
               "h_af": P.h_af, "Q_comp": P.Q_comp, "T_room": P.T_room}
    box = {k: ((1 - box_frac) * v, (1 + box_frac) * v) for k, v in nominal.items()}
    corner = {k: box[k][1] if WORST_CORNER[k] > 0 else box[k][0] for k in nominal}
    q_door = worst_door_duty(cfg) * P.Q_door
    grid = np.linspace(spec.food_limit_C, top_C, points)
    table = np.maximum.accumulate(np.array([
        recovery_hours(corner, float(T), spec.budget_h, cfg.controller.setpoint,
                       cfg.controller.hysteresis, spec.food_limit_C, q_door)
        for T in grid]))
    tau_up = box["C_food"][0] / box["h_af"][1] / 3600
    tau_down = box["C_food"][1] / box["h_af"][0] / 3600
    return Reserve(grid, table, spec.budget_h), tau_up, tau_down


class SoundGuardian(Defence):
    """Guardian of Algorithm 5: one-sided observer, sound reserve, windowed budget."""

    def __init__(self, spec: DefenceSpec, setpoint_normal: float, hysteresis: float,
                 dt_s: float, reserve: Reserve, tau_up_h: float, tau_down_h: float,
                 window_h: float = 24.0, bins: int = 96, release_frac: float = -1.0,
                 honour_defrost: bool = True, t_room: float | None = None,
                 record_ledger: bool = False):
        super().__init__(spec, setpoint_normal, hysteresis, dt_s)
        self.reserve = reserve
        self.tau_up, self.tau_down = tau_up_h, tau_down_h
        self.window_h, self.n_bins = window_h, bins
        self.release_frac, self.honour_defrost = release_frac, honour_defrost
        self.t_room = t_room
        self.T_hat: float | None = None
        self.T_air_max = -float("inf")
        # One slot more than the window holds, so the retained span is never shorter
        # than window_h: a ring of n_bins slots covers only window_h - bin_h, which
        # discards exposure up to one bin early and reads below the true window total.
        self.bins = np.zeros(bins + 1)
        self._bin: int | None = None
        self.hold = False
        self.guard = False
        self.trips: List[float] = []
        self.releases: List[float] = []
        # The reserve's own prediction at the moment of the first trip, kept so
        # that what the mechanism believed can be compared with what followed.
        self.reserve_at_first_intervention: float | None = None
        self.state_at_first_intervention: tuple[float, float] | None = None
        # Off in normal use. When set, each step appends the time, the ledger's
        # own reading and the accrual indicator, so the binned ledger can be
        # checked against an exact trailing-window integral of the same
        # indicator on a live run rather than on a synthetic sequence.
        self.record_ledger = record_ledger
        self.ledger_trace: List[Tuple[float, float, float]] = []
        self.guard_steps = 0
        self.steps = 0

    # --- observer and budget -------------------------------------------------
    def _observe(self, T_air: float) -> None:
        self.T_air_max = max(self.T_air_max, T_air)
        if self.T_hat is None:
            # e(0) >= 0 is the premise of Proposition 1. With t_room given, the
            # initial estimate is an upper bound on any core the plant can hold.
            # Without it, the estimate assumes a core at or below the air it sees,
            # which holds only if the appliance is commissioned cold-soaked.
            self.T_hat = (max(self.T_air_max, self.t_room) if self.t_room is not None
                          else T_air + self.spec.margin_C)
        tau = self.tau_up if T_air > self.T_hat else self.tau_down
        self.T_hat += (T_air - self.T_hat) * self.dt / (tau * 3600)

    def _accrue(self, t_h: float) -> float:
        bin_h = self.window_h / self.n_bins
        b = int(t_h / bin_h)                         # absolute bin, not a phase
        j = b % (self.n_bins + 1)
        if b != self._bin:                           # entering a bin: clear what aged out
            self.bins[j] = 0.0
            self._bin = b
        if self.T_hat + self.spec.margin_C > self.spec.food_limit_C:
            self.bins[j] += self.dt / 3600
        return float(self.bins.sum())

    # --- hooks ---------------------------------------------------------------
    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        if not (self.hold or self.guard):
            return cmds
        sp = cmds.setpoint
        if sp is not None and sp > self.sp:
            sp = None
        return Commands(setpoint=sp, compressor_off=False, heater_on=False)

    def override(self, t_h, T_air, act):
        s = self.spec
        self._observe(T_air)
        accrued = self._accrue(t_h)
        if self.record_ledger:
            over = float(self.T_hat + s.margin_C > s.food_limit_C)
            self.ledger_trace.append((t_h, accrued, over))
        committed = accrued + self.reserve(self.T_hat, s.food_limit_C)
        self.hold = committed >= s.budget_h * s.hold_frac
        if not self.guard and committed >= s.budget_h:
            self.guard = True
            self.trips.append(t_h)
            self.interventions.append(t_h)
            if self.reserve_at_first_intervention is None:
                self.reserve_at_first_intervention = float(
                    self.reserve(self.T_hat, s.food_limit_C))
                self.state_at_first_intervention = (float(T_air), float(self.T_hat))
        elif self.guard and 0.0 <= self.release_frac and committed < self.release_frac * s.budget_h:
            self.guard = False
            self.releases.append(t_h)
        self.steps += 1
        self.guard_steps += int(self.guard)
        # Exempt only heat the controller itself scheduled. Inferring provenance from
        # the heater bit and the clock cannot distinguish a remote defrost command
        # issued inside a scheduled window from the scheduled defrost itself.
        if self.guard and not (self.honour_defrost and act.heater_scheduled):
            act = Actuation(compressor=T_air > self.sp - self.hyst, heater=False)
        return act


def make_sound_guardian(cfg: Config, spec: DefenceSpec | None = None, *,
                        box_frac: float = 0.10, release_frac: float = -1.0,
                        honour_defrost: bool = True, window_h: float = 24.0,
                        bins: int = 96, room_bound: bool = False,
                        record_ledger: bool = False) -> SoundGuardian:
    """Build the guardian for one appliance, reserve table and bracket included."""
    spec = spec or DefenceSpec("sound guardian", kind="none")
    reserve, tau_up, tau_down = build_reserve(cfg, spec, box_frac)
    return SoundGuardian(spec, cfg.controller.setpoint, cfg.controller.hysteresis,
                         cfg.sim.dt_s, reserve, tau_up, tau_down, window_h, bins,
                         release_frac, honour_defrost,
                         cfg.plant.T_room if room_bound else None, record_ledger)


def observer_trace(air: Sequence[float], Tf0: float, tau_up_h: float,
                   tau_down_h: float, dt: float = 10.0) -> np.ndarray:
    """Run the switched-gain observer over a recorded air trace (for Prop. 1 tests)."""
    out = np.empty(len(air))
    h = Tf0
    for k, Ta in enumerate(air):
        tau = tau_up_h if Ta > h else tau_down_h
        h += (Ta - h) * dt / (tau * 3600)
        out[k] = h
    return out
