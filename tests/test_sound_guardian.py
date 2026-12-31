"""Tests for the guardian of paper Section 10, Bounding Cumulative Exposure.

These check the properties the paper claims, not merely that the code runs:
Proposition 1 (the observer cannot read low), the soundness and monotonicity of
the reserve, the worst-corner claim, and the defrost-authority split.
"""
from __future__ import annotations

import numpy as np
import pytest
from itertools import product

from coldtrace.params import AttackSpec, DefenceSpec, load_config
from coldtrace.simulate import simulate
from coldtrace.sound_guardian import (WORST_CORNER, build_reserve, make_sound_guardian,
                                      observer_trace, recovery_hours, worst_door_duty)
from coldtrace.sweep import apply_sample, latin_hypercube, load_ranges

CFG = load_config("configs/literature.json")
THETA = 4.44


def population(n=12, seed=1):
    ranges, fixed = load_ranges("configs/sweep.json")
    samples = [{**fixed, **s} for s in latin_hypercube(400, ranges, seed)]
    return [apply_sample(CFG, samples[i]) for i in range(n)]


# --- Proposition 1 -------------------------------------------------------
@pytest.mark.parametrize("attack", [None,
                                    AttackSpec("A2", setpoint=12.0),
                                    AttackSpec("A3", compressor_off=True)])
def test_observer_never_reads_below_truth(attack):
    """With tau_f bracketed, the estimate never falls below the true food core."""
    none = DefenceSpec("none", kind="none")
    for cfg in population():
        P = cfg.plant
        tau_f = P.C_food / P.h_af / 3600
        tr = simulate(cfg, attack, none)
        # air as the food node sees it: pre-update, so shift the trace by one step
        air = np.concatenate(([P.T_init_air], tr.T_air[:-1]))
        # sanity: the bracket collapsed onto tau_f must reproduce the plant exactly
        exact = observer_trace(air, P.T_init_food, tau_f, tau_f)
        assert np.abs(exact - tr.T_food).max() < 1e-9
        for lo, hi in [(0.8, 1.25), (0.5, 2.0)]:
            est = observer_trace(air, P.T_init_food, lo * tau_f, hi * tau_f)
            assert (est - tr.T_food).min() >= -1e-9


def test_fitted_observer_does_read_below_truth():
    """The property is not automatic: a fitted single-gain observer violates it."""
    none = DefenceSpec("none", kind="none")
    worst = 0.0
    for cfg in population():
        P = cfg.plant
        tr = simulate(cfg, AttackSpec("A2", setpoint=12.0), none)
        air = np.concatenate(([P.T_init_air], tr.T_air[:-1]))
        est = observer_trace(air, P.T_init_food, 4.65, 4.65)
        worst = min(worst, float((est - tr.T_food).min()))
    assert worst < -0.5


# --- the reserve ---------------------------------------------------------
def test_reserve_is_monotone_and_saturates():
    spec = DefenceSpec("g", kind="none")
    for cfg in population(6):
        reserve, _, _ = build_reserve(cfg, spec)
        assert np.all(np.diff(reserve.table) >= 0)
        assert reserve.table.max() <= spec.budget_h + 1e-12
        assert reserve(THETA - 1.0, THETA) == 0.0


def test_worst_corner_attains_the_maximum_over_the_box():
    """The single corner must dominate all 64, or the reserve is unsound."""
    spec = DefenceSpec("g", kind="none")
    keys = list(WORST_CORNER)
    for cfg in population(5):
        P = cfg.plant
        nominal = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA,
                   "h_af": P.h_af, "Q_comp": P.Q_comp, "T_room": P.T_room}
        box = {k: (0.9 * v, 1.1 * v) for k, v in nominal.items()}
        corner = {k: box[k][1] if WORST_CORNER[k] > 0 else box[k][0] for k in keys}
        args = (8.0, 6.0, cfg.controller.setpoint, cfg.controller.hysteresis, THETA)
        best = recovery_hours(corner, *args)
        for combo in product(*[box[k] for k in keys]):
            assert recovery_hours(dict(zip(keys, combo)), *args) <= best + 1e-9


def test_thermostatic_recovery_is_slower_than_a_pinned_compressor():
    """Using the guardian's own recovery law matters; pinning the compressor is optimistic."""
    P = population(1)[0].plant
    p = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA,
         "h_af": P.h_af, "Q_comp": P.Q_comp, "T_room": P.T_room}
    cfg = population(1)[0]
    thermo = recovery_hours(p, 8.0, 24.0, cfg.controller.setpoint,
                            cfg.controller.hysteresis, THETA)
    pinned = recovery_hours(p, 8.0, 24.0, -50.0, 0.0, THETA)   # compressor always on
    assert thermo >= pinned - 1e-9


# --- defrost authority ---------------------------------------------------
def test_honouring_guardian_lets_scheduled_defrost_through():
    cfg = population(1)[0]
    g = make_sound_guardian(cfg, honour_defrost=True)
    tr = simulate(cfg, None, g)
    none = simulate(cfg, None, DefenceSpec("none", kind="none"))
    assert tr.heater.sum() == none.heater.sum()


def test_suppressing_guardian_removes_defrost():
    cfg = population(1)[0]
    g = make_sound_guardian(cfg, honour_defrost=False)
    tr = simulate(cfg, None, g)
    none = simulate(cfg, None, DefenceSpec("none", kind="none"))
    if g.trips:
        assert tr.heater.sum() < none.heater.sum()


def test_commanded_defrost_is_refused_once_holding():
    """A1 is defeated even while scheduled defrost is honoured."""
    cfg = population(1)[0]
    a1 = AttackSpec("A1", heater_on=True)
    guarded = simulate(cfg, a1, make_sound_guardian(cfg, honour_defrost=True))
    plain = simulate(cfg, a1, DefenceSpec("none", kind="none"))
    assert (guarded.T_food > THETA).sum() <= (plain.T_food > THETA).sum()


# --- accumulator ---------------------------------------------------------
def test_latching_never_releases_and_window_can():
    cfg = population(1)[0]
    latch = make_sound_guardian(cfg, release_frac=-1.0)
    simulate(cfg, AttackSpec("A2", setpoint=12.0), latch)
    assert latch.releases == []
    win = make_sound_guardian(cfg, release_frac=0.8)
    simulate(cfg, AttackSpec("A2", setpoint=12.0), win)
    assert win.guard_steps <= latch.guard_steps


def test_door_duty_is_bounded():
    for cfg in population(8):
        assert 0.0 <= worst_door_duty(cfg) <= 1.0


def test_reserve_lookup_never_reads_low():
    """The reserve lookup must never fall below the true re-chill cost.

    The table is sampled at 60 knots, and the true reserve rises almost
    vertically where a re-chill stops fitting inside the budget. Interpolating
    across that rise can under-estimate by up to 1.72 h of a 2 h budget, so the
    lookup takes the first knot at or above the estimate instead. The bound rests
    on this lookup being an upper bound: a lookup that reads low invalidates the
    evaluation rather than a single run.
    """
    import numpy as np
    from coldtrace.sound_guardian import (build_reserve, recovery_hours,
                                          worst_door_duty, WORST_CORNER)
    from coldtrace.params import DefenceSpec
    from coldtrace.reproduce import build_population

    _, _, _, long = build_population()
    spec = DefenceSpec("sound guardian", kind="none")
    theta, B = spec.food_limit_C, spec.budget_h

    for i in (0, 97, 186, 311):      # four appliances spread across the population
        c = long[i]
        reserve, _, _ = build_reserve(c, spec, 0.10)
        P = c.plant
        nominal = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA,
                   "h_af": P.h_af, "Q_comp": P.Q_comp, "T_room": P.T_room}
        box = {k: (0.9 * v, 1.1 * v) for k, v in nominal.items()}
        corner = {k: box[k][1] if WORST_CORNER[k] > 0 else box[k][0] for k in nominal}
        q_door = worst_door_duty(c) * P.Q_door
        # sample BETWEEN the knots, where the lookup actually has to decide
        for T in np.linspace(reserve.grid[0], reserve.grid[-1], 60 * 7):
            got = reserve(float(T), theta)
            true_r = min(recovery_hours(corner, float(T), B, c.controller.setpoint,
                                        c.controller.hysteresis, theta, q_door), B)
            assert got >= true_r - 1e-9, (
                f"appliance {i}: reserve read {got:.6f} h at {T:.4f} C, "
                f"true cost {true_r:.6f} h (short by {true_r - got:.6f} h)")


# --- defrost provenance ---------------------------------------------------
def test_guard_delivers_only_scheduled_heat():
    """Under guard the heater runs only if the controller scheduled the defrost.

    The attacker holds command authority, so a remote defrost command can arrive
    inside a scheduled window and on the very step the guardian first trips, when
    the command filter has already run against the previous step's flags. Keying
    the exemption on the heater bit and the clock cannot tell that command apart
    from the controller's own defrost; keying it on provenance can.
    """
    from coldtrace.defences import Actuation
    from coldtrace.params import DefenceSpec
    from coldtrace.sound_guardian import make_sound_guardian

    cfg = population(1)[0]
    g = make_sound_guardian(cfg)
    g.guard = True
    a0, b0 = cfg.controller.defrost_windows[0]
    t = (a0 + b0) / 2                      # inside a scheduled window

    commanded = g.override(t, 6.0, Actuation(compressor=False, heater=True,
                                             heater_scheduled=False))
    assert not commanded.heater, "a remote defrost command was honoured under guard"

    g2 = make_sound_guardian(cfg)
    g2.guard = True
    scheduled = g2.override(t, 6.0, Actuation(compressor=False, heater=True,
                                              heater_scheduled=True))
    assert scheduled.heater, "the controller's own defrost was suppressed"


def test_attacker_defrost_at_the_trip_step_is_refused():
    """A1 running through a whole simulation never adds heat the schedule did not.

    Checks the invariant over every step of a run rather than at one constructed
    instant, including the step at which the guardian first takes the actuators.
    """
    import numpy as np
    from coldtrace.params import AttackSpec
    from coldtrace.simulate import simulate
    from coldtrace.sound_guardian import make_sound_guardian

    for cfg in population(4):
        g = make_sound_guardian(cfg)
        tr = simulate(cfg, AttackSpec("A1", heater_on=True, compressor_off=True), g)
        if not g.trips:
            continue
        sched = np.zeros_like(tr.t_h, dtype=bool)
        for w0, w1 in cfg.controller.defrost_windows:
            sched |= (tr.t_h >= w0) & (tr.t_h < w1)
        held = tr.t_h >= g.trips[0]
        assert not (tr.heater & held & ~sched).any(), \
            "heat delivered under guard outside every scheduled window"


# --- the accumulator ------------------------------------------------------
def test_accumulator_never_reads_below_an_exact_sliding_window():
    """The binned ledger must bound the true trailing-window total from above.

    A ring of exactly N bins, each cleared when re-entered, retains only
    W - W/N of history, so exposure leaves the ledger up to one bin early and the
    total reads low. The bound the mechanism rests on needs the opposite error.
    Driven here against an exact integral of the same indicator sequence.
    """
    import numpy as np
    from coldtrace.params import DefenceSpec
    from coldtrace.sound_guardian import make_sound_guardian

    cfg = population(1)[0]
    g = make_sound_guardian(cfg)
    W, dt_h = g.window_h, g.dt / 3600.0
    steps = int(round(3 * W / dt_h))
    rng = np.random.default_rng(1)
    # alternating bursts of exposure and recovery, so bins fill unevenly
    over = rng.random(steps) < 0.4
    over[: int(0.3 * steps)] = True

    binned, ind = [], []
    for k in range(steps):
        t = k * dt_h
        g.T_hat = (g.spec.food_limit_C + 1.0) if over[k] else (g.spec.food_limit_C - 1.0)
        binned.append(g._accrue(t))
        ind.append(float(over[k]))

    cs = np.concatenate(([0.0], np.cumsum(ind) * dt_h))
    k_w = int(round(W / dt_h))
    exact = cs[1:] - cs[np.maximum(np.arange(steps) + 1 - k_w, 0)]
    diff = np.asarray(binned) - exact
    full = np.arange(steps) >= k_w

    assert diff[full].min() >= -1e-9, (
        f"ledger read below the true window total by {-diff[full].min():.4f} h")
    assert diff[full].max() <= W / g.n_bins + 1e-9, (
        f"ledger over-reported by more than one bin: {diff[full].max():.4f} h")
