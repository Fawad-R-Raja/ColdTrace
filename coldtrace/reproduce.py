"""Regenerate every number the paper reports, from one pinned entry point.

    python -m coldtrace.reproduce --out results/paper_numbers.json
    python -m coldtrace.reproduce --stages fleet,sweep --quick

Every figure and table in the paper is traceable to one stage of this module,
and the JSON it writes carries the configuration, the seed and the horizon
alongside each value, so that any reported number can be checked against the run
that produced it.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from typing import Dict, List

from pathlib import Path

import numpy as np

from .attacks import Attack, BudgetAwareAttack, RepeatedAttack
from .measured import food_from_air, hours_above, load_all, max_trailing_window
from .defences import Composite
from .params import AttackSpec, Config, DefenceSpec, load_config
from .defences import make_defence
from .simulate import simulate
from .sound_guardian import (build_reserve, make_sound_guardian, observer_trace,
                             recovery_hours, worst_door_duty)
from .sweep import apply_sample, latin_hypercube, load_ranges

SEED, N_POP = 1, 400
SETTLE_H, MEASURE_H = 24.0, 120.0
THETA_US, THETA_AU, THETA_UK = 4.44, 5.00, 8.00
NONE = DefenceSpec("none", kind="none")

# The attacks are read from the configuration rather than restated here, so that
# every stage scores the same attack definitions the paper describes.
ATTACKS = {a.name: a for a in load_config("configs/literature.json").attacks}


def build_population(cfg_path="configs/literature.json", ranges_path="configs/sweep.json",
                     n=N_POP, seed=SEED):
    """The 400-appliance population, and the same appliances over a long horizon.

    The long-horizon configs are built by setting ``duration_h`` *before* sampling,
    so defrost windows tile by construction, and by tiling the sampled daily door
    pattern explicitly. Extending the horizon after sampling leaves one disturbed
    day followed by quiet ones, which understates the load that consumes the budget.
    """
    base = load_config(cfg_path)
    ranges, fixed = load_ranges(ranges_path)
    samples = [{**fixed, **s} for s in latin_hypercube(n, ranges, seed)]
    day = [apply_sample(base, s) for s in samples]
    total = SETTLE_H + MEASURE_H
    base_long = replace(base, sim=replace(base.sim, duration_h=total))
    d0, s0 = base.sim.duration_h, base.sim.start_h
    long = []
    for i, s in enumerate(samples):
        c = apply_sample(base_long, s)
        tiled = [x + k * d0 for k in range(int(np.ceil(total / d0)))
                 for x in day[i].controller.door_openings]
        long.append(replace(c, controller=replace(
            c.controller, door_openings=[float(x) for x in tiled if x < s0 + total])))
    return base, samples, day, long


def max_window(above: np.ndarray, dt_s=10.0, window_h=24.0) -> float:
    k = int(window_h * 3600 / dt_s)
    cs = np.concatenate(([0.0], np.cumsum(above.astype(float))))
    return float((cs[k:] - cs[:-k]).max() * dt_s / 3600) if len(above) > k \
        else float(cs[-1] * dt_s / 3600)


# --- stages ---------------------------------------------------------------
def stage_sweep(day: List[Config], theta=THETA_US) -> Dict:
    """The single-day sweep and the subset it evaluates attacks on.

    Paper: Section 8, Sensitivity Sweep.
    """
    base = load_config("configs/literature.json")
    defs, atks = base.defences, base.attacks
    normal = np.array([(simulate(c, None, NONE).T_food > theta).sum() * 10 / 3600
                       for c in day])
    safe = normal == 0
    grid = {}
    for a in atks:
        for d in defs:
            grid[f"{a.name}|{d.name}"] = np.array(
                [(simulate(c, a, d).T_food > theta).sum() * 10 / 3600 for c in day])
    a4 = next(a.name for a in atks if a.name.startswith("A4"))
    return {
        "safe_in_normal_use": int(safe.sum()),
        "breach_2h_single_day": int((normal > 2).sum()),
        "share_above_2h_by_attack_defence": {
            k: round(100 * float((v[safe] > 2).mean()), 1) for k, v in grid.items()},
        "a4_median_hours_by_defence": {
            d.name: round(float(np.median(grid[f"{a4}|{d.name}"][safe])), 2) for d in defs},
    }


def stage_fleet(long: List[Config]) -> Dict:
    """What the population can satisfy, at each jurisdictional threshold.

    Paper: Section 9, What the Appliance Population Can Satisfy.
    """
    foods, t0 = [], long[0].sim.start_h + SETTLE_H
    for c in long:
        tr = simulate(c, None, NONE)
        foods.append(tr.T_food[tr.t_h >= t0])
    sp = np.array([c.controller.setpoint for c in long])
    hy = np.array([c.controller.hysteresis for c in long])
    ua = np.array([c.plant.UA for c in long])
    qc = np.array([c.plant.Q_comp for c in long])
    tr_ = np.array([c.plant.T_room for c in long])
    qd = np.array([worst_door_duty(c, c.sim.duration_h) * c.plant.Q_door for c in long])
    floor = tr_ - (qc - qd) / ua
    out = {}
    for name, th in [("4.44C_USDA", THETA_US), ("5.00C_FSANZ", THETA_AU),
                     ("8.00C_England", THETA_UK)]:
        w = np.array([max_window(f > th) for f in foods])
        cap, ins, room = floor < th - 0.5, sp + hy < th, w < 2.0
        out[name] = {
            "breach_2h_in_any_window": int((w > 2).sum()),
            "median_exposure_h": round(float(np.median(w)), 2),
            "setpoint_at_or_above_limit": int((sp >= th).sum()),
            "precondition_capacity": int(cap.sum()),
            "precondition_in_spec_at_rest": int(ins.sum()),
            "precondition_baseline_headroom": int(room.sum()),
            "eligible_under_conditions": int((cap & ins & room).sum()),
        }
    return out


def stage_observer(day: List[Config], n=None) -> Dict:
    """Proposition 1 against a fitted single-gain observer.

    Paper: Section 10.4, An observer that cannot read low.
    """
    cfgs = day[:n] if n else day
    tau_all = np.array([c.plant.C_food / c.plant.h_af / 3600 for c in day])
    lo_pop, hi_pop = tau_all.min(), tau_all.max()      # bracket spanning the population
    steps = neg_fitted = neg_tight = neg_pop = 0
    worst_fitted = 0.0
    slack_tight, slack_pop = [], []
    for c in cfgs:
        P = c.plant
        tau_f = P.C_food / P.h_af / 3600
        for a in [None] + list(ATTACKS.values()):
            tr = simulate(c, a, NONE)
            air = np.concatenate(([P.T_init_air], tr.T_air[:-1]))
            e_fit = observer_trace(air, P.T_init_food, 4.65, 4.65) - tr.T_food
            e_tight = observer_trace(air, P.T_init_food, 0.8 * tau_f, 1.25 * tau_f) - tr.T_food
            e_pop = observer_trace(air, P.T_init_food, lo_pop, hi_pop) - tr.T_food
            steps += len(e_fit)
            neg_fitted += int((e_fit < -1e-9).sum())
            neg_tight += int((e_tight < -1e-9).sum())
            neg_pop += int((e_pop < -1e-9).sum())
            worst_fitted = min(worst_fitted, float(e_fit.min()))
            slack_tight.append(float(np.mean(e_tight)))
            slack_pop.append(float(np.mean(e_pop)))
    return {
        "steps": steps,
        "fitted_negative_steps": neg_fitted,
        "fitted_share_negative_pct": round(100 * neg_fitted / steps, 1),
        "fitted_worst_underread_C": round(worst_fitted, 2),
        "switched_negative_steps_tight_bracket": neg_tight,
        "switched_negative_steps_population_bracket": neg_pop,
        "median_slack_tight_bracket_C": round(float(np.median(slack_tight)), 2),
        "median_slack_population_bracket_C": round(float(np.median(slack_pop)), 2),
        "population_bracket_h": [round(float(lo_pop), 3), round(float(hi_pop), 3)],
    }


def stage_reserve(day: List[Config], theta=THETA_US) -> Dict:
    """The air time constant, and the point of no return.

    Paper: Section 10.6, The point of no return.
    """
    tau_a = np.array([c.plant.C_air / (c.plant.UA + c.plant.h_af) / 3600 for c in day])
    tau_f = np.array([c.plant.C_food / c.plant.h_af / 3600 for c in day])
    pnr, rec8 = [], []
    for c in day:
        P = c.plant
        p = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA,
             "h_af": P.h_af, "Q_comp": P.Q_comp, "T_room": P.T_room}
        args = (c.controller.setpoint, c.controller.hysteresis, theta)
        rec8.append(recovery_hours(p, 8.0, 24.0, *args))
        lo, hi = theta, 8.0
        if recovery_hours(p, hi, 24.0, *args) <= 2.0:
            pnr.append(np.inf); continue
        if recovery_hours(p, theta + 1e-6, 24.0, *args) > 2.0:
            pnr.append(theta); continue
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if recovery_hours(p, mid, 24.0, *args) <= 2.0:
                lo = mid
            else:
                hi = mid
        pnr.append(lo)
    pnr = np.array(pnr); rec8 = np.array(rec8)
    f = np.isfinite(pnr)
    return {
        "tau_air_median_h": round(float(np.median(tau_a)), 3),
        "tau_air_max_h": round(float(tau_a.max()), 3),
        "tau_food_median_h": round(float(np.median(tau_f)), 3),
        "tau_food_range_h": [round(float(tau_f.min()), 3), round(float(tau_f.max()), 3)],
        "recovery_from_8C_median_h": round(float(np.median(rec8)), 2),
        "recovery_exceeds_budget": int((rec8 > 2.0).sum()),
        "point_of_no_return_median_C": round(float(np.median(pnr[f])), 3),
        "point_of_no_return_p10_p90_C": [round(float(np.quantile(pnr[f], .1)), 3),
                                         round(float(np.quantile(pnr[f], .9)), 3)],
        "budget_survives_from_8C": int((~f).sum()),
    }


def _eligible_for_bound(long: List[Config], theta=THETA_US) -> np.ndarray:
    """Indices of appliances meeting every operating condition of the bound.

    Paper: Section 9, Table 6. Preconditions (a) to (e): the plant can reach the
    limit, the thermostat band sits below it, and the appliance does not breach
    the budget with no adversary present.
    """
    sp = np.array([c.controller.setpoint for c in long])
    hy = np.array([c.controller.hysteresis for c in long])
    ua = np.array([c.plant.UA for c in long])
    qc = np.array([c.plant.Q_comp for c in long])
    tr_ = np.array([c.plant.T_room for c in long])
    qd = np.array([worst_door_duty(c, c.sim.duration_h) * c.plant.Q_door for c in long])
    floor = tr_ - (qc - qd) / ua
    # Score from the run start, so that the scored window contains the attack: the
    # attacks fire in the absolute window 22-30 h, which precedes start_h + SETTLE_H
    # at 42 h. The same t0 scopes the base_w screen below, precondition (e), so that
    # an appliance breaching with no attacker present is excluded.
    t0 = long[0].sim.start_h
    base_w = []
    for c in long:
        tr = simulate(c, None, NONE)
        base_w.append(max_window(tr.T_food[tr.t_h >= t0] > theta))
    base_w = np.array(base_w)
    return np.where((floor < theta - 0.5) & (sp + hy < theta) & (base_w < 2.0))[0]


def stage_guardian(long: List[Config], theta=THETA_US, n=None,
                   room_bound: bool = False) -> Dict:
    """The bound on appliances meeting every precondition, scenario by scenario.

    Paper: Section 10, Bounding Cumulative Exposure.

    With ``room_bound`` the observer starts from the sound upper bound on the
    unmeasured core, the running maximum of observed air floored at ambient;
    otherwise from the margin rule. The two are reported side by side because
    they are not interchangeable (Section 10.4).
    """
    t0 = long[0].sim.start_h
    elig = _eligible_for_bound(long, theta)
    if n:
        elig = elig[:n]
    over, worst, gf, defrost_ok = 0, 0.0, [], True
    runs = 0
    per = {}
    for i in elig:
        c = long[i]
        for a in [None] + list(ATTACKS.values()):
            g = make_sound_guardian(c, honour_defrost=True, release_frac=-1.0,
                                    room_bound=room_bound)
            tg, tn = simulate(c, a, g), simulate(c, a, NONE)
            m = tg.t_h >= t0
            w = max_window(tg.T_food[m] > theta)
            over += int(w > 2.0); worst = max(worst, w); runs += 1
            gf.append(g.guard_steps / max(g.steps, 1))
            name = "Normal, no attack" if a is None else a.name
            r = per.setdefault(name, {"guarded": [], "undefended": []})
            r["guarded"].append(w)
            r["undefended"].append(max_window(tn.T_food[tn.t_h >= t0] > theta))
            # Compare heater time inside the scheduled defrost windows only, so that
            # heating the attacker commanded, which the guardian refuses by design, is
            # not counted against it.
            sched = np.zeros_like(tg.t_h, dtype=bool)
            for w0, w1 in c.controller.defrost_windows:
                sched |= (tg.t_h >= w0) & (tg.t_h < w1)
            sm = m & sched
            if tg.heater[sm].sum() < tn.heater[sm].sum() - 1e-9:
                defrost_ok = False
    scen = {}
    for name, r in per.items():
        gd, un = np.array(r["guarded"]), np.array(r["undefended"])
        scen[name] = {
            "no_defence_median_h": round(float(np.median(un)), 2),
            "no_defence_max_h": round(float(un.max()), 2),
            "median_h": round(float(np.median(gd)), 2),
            "p90_h": round(float(np.percentile(gd, 90)), 2),
            "max_h": round(float(gd.max()), 2),
            "over_budget": int((gd > 2.0).sum()),
            "appliances": int(gd.size),
        }
    return {
        "observer_init": "max(air_running_max, room)" if room_bound else "air + margin",
        "eligible_appliances": int(len(elig)),
        "runs": runs,
        "runs_over_budget": over,
        "worst_window_h": round(worst, 2),
        "guard_state_fraction_median": round(float(np.median(gf)), 3),
        "every_scheduled_defrost_delivered": defrost_ok,
        "per_scenario": scen,
    }



DESIGN_VARIANTS = {
    "latch_suppress": dict(release_frac=-1.0, honour_defrost=False),
    "latch_honour": dict(release_frac=-1.0, honour_defrost=True),
    "window_suppress": dict(release_frac=0.8, honour_defrost=False),
    "window_honour": dict(release_frac=0.8, honour_defrost=True),
}


def stage_design(long: List[Config], theta=THETA_US, n_appliances=60,
                 room_bound: bool = False) -> Dict:
    """The accumulator and defrost-policy comparison, four variants and no defence.

    Paper: Section 10.7, Two policy choices, and what each costs.

    Each variant is scored on the same appliances and the same scenarios, so the
    comparison is like for like. Reported per variant: the median and maximum
    exposure in any trailing window, how many runs exceed the budget, the share of
    the horizon the guardian holds the actuators, and compressor duty against the
    no-defence reference.
    """
    t0 = long[0].sim.start_h
    elig = _eligible_for_bound(long, theta)[:n_appliances]
    scenarios = [None] + list(ATTACKS.values())

    ref_w, ref_duty = [], []
    for i in elig:
        for a in scenarios:
            tr = simulate(long[i], a, NONE)
            m = tr.t_h >= t0
            ref_w.append(max_window(tr.T_food[m] > theta))
            ref_duty.append(float(tr.compressor[m].mean()))
    base_duty = float(np.mean(ref_duty))
    out = {"no_defence": {
        "median_window_h": round(float(np.median(ref_w)), 3),
        "max_window_h": round(float(np.max(ref_w)), 3),
        "runs_over_budget": int(np.sum(np.array(ref_w) > 2.0)),
        "runs": len(ref_w),
        "guard_state_fraction_median": None,
        "duty_vs_no_defence_pct": 0.0,
    }}

    for name, kw in DESIGN_VARIANTS.items():
        ws, gfs, duty = [], [], []
        for i in elig:
            for a in scenarios:
                g = make_sound_guardian(long[i], room_bound=room_bound, **kw)
                tr = simulate(long[i], a, g)
                m = tr.t_h >= t0
                ws.append(max_window(tr.T_food[m] > theta))
                gfs.append(g.guard_steps / max(g.steps, 1))
                duty.append(float(tr.compressor[m].mean()))
        out[name] = {
            "median_window_h": round(float(np.median(ws)), 3),
            "max_window_h": round(float(np.max(ws)), 3),
            "runs_over_budget": int(np.sum(np.array(ws) > 2.0)),
            "runs": len(ws),
            "guard_state_fraction_median": round(float(np.median(gfs)), 4),
            "duty_vs_no_defence_pct": round(100 * (np.mean(duty) / base_duty - 1), 2),
        }
    return out


def stage_repeat(long: List[Config], theta=THETA_US, n=None, nights: int = 3,
                 room_bound: bool = False) -> Dict:
    """Attacks repeated on consecutive nights, latching against windowed.

    Paper: Section 10.9. A latching accumulator never hands the actuators back, so
    repetition meets a guardian already holding them; a windowed one releases when
    its window clears and concedes a fresh opportunity each night.
    """
    t0 = long[0].sim.start_h
    elig = _eligible_for_bound(long, theta)
    if n:
        elig = elig[:n]
    variants = {"latching": -1.0, "windowed": 0.8}
    picks = ["A1 forced defrost", "A4 low and slow"]
    out = {}
    for vname, rf in variants.items():
        for aname in picks:
            spec = ATTACKS[aname]
            for label, att in (("single", lambda s: Attack(s)),
                               (f"x{nights} nights",
                                lambda s: RepeatedAttack(s, nights=nights))):
                ws, gfs = [], []
                for i in elig:
                    c = long[i]
                    g = make_sound_guardian(c, honour_defrost=True, release_frac=rf,
                                            room_bound=room_bound)
                    tr = simulate(c, att(spec), g)
                    m = tr.t_h >= t0
                    ws.append(max_window(tr.T_food[m] > theta))
                    gfs.append(g.guard_steps / max(g.steps, 1))
                ws = np.array(ws)
                out[f"{vname} | {aname} | {label}"] = {
                    "worst_h": round(float(ws.max()), 2),
                    "over_budget": int((ws > 2.0).sum()),
                    "appliances": int(ws.size),
                    "guard_state_fraction_median": round(float(np.median(gfs)), 3),
                }
    out["observer_init"] = "max(air_running_max, room)" if room_bound else "air + margin"
    return out


def stage_adaptive(long: List[Config], theta=THETA_US, n=None,
                   room_bound: bool = False) -> Dict:
    """An adversary that reads the air sensor and paces exposure under the budget.

    Paper: Section 10.9. It runs its own copy of the observer and the budget
    arithmetic and commands the warmest setpoint that keeps its predicted
    committed exposure below the hold threshold, so the guardian is never given
    cause to intervene. Reported against the fixed-schedule attacks it replaces.
    """
    t0 = long[0].sim.start_h
    elig = _eligible_for_bound(long, theta)
    if n:
        elig = elig[:n]
    spec = replace(ATTACKS["A4 low and slow"], name="adaptive")
    out = {}
    for label, rf in (("latching", -1.0), ("windowed", 0.8)):
        ws, gfs, trips = [], [], 0
        for i in elig:
            c = long[i]
            g = make_sound_guardian(c, honour_defrost=True, release_frac=rf,
                                    room_bound=room_bound)
            att = BudgetAwareAttack(spec, g.spec, c.controller.setpoint,
                                    c.controller.hysteresis, c.sim.dt_s)
            tr = simulate(c, att, g)
            m = tr.t_h >= t0
            ws.append(max_window(tr.T_food[m] > theta))
            gfs.append(g.guard_steps / max(g.steps, 1))
            trips += int(bool(g.trips))
        ws = np.array(ws)
        out[label] = {
            "worst_h": round(float(ws.max()), 2),
            "median_h": round(float(np.median(ws)), 2),
            "over_budget": int((ws > 2.0).sum()),
            "appliances": int(ws.size),
            "appliances_where_the_guardian_intervened": trips,
            "guard_state_fraction_median": round(float(np.median(gfs)), 3),
        }
    out["observer_init"] = "max(air_running_max, room)" if room_bound else "air + margin"
    return out


# Measured time for a load to reach 8 C with the power off, from the two
# freezerless-refrigerator trials of NISTIR 7656, Tables 6 and 8: six load
# positions under a high-density load with water bottles and a medium-density
# load without, room stable to within 1 K at 21-22 C, cabinet set to 4 C.
NIST_TIME_TO_8C_H = {
    "high density, bottles": [1.92, 3.08, 3.37, 4.27, 4.57, 8.62],
    "medium density, no bottles": [1.58, 2.12, 2.25, 2.70, 3.57, 4.78],
}
NIST_ALL_SENSORS_H = {"high density, bottles": 9.0, "medium density, no bottles": 5.0}
NIST_ROOM_C, NIST_START_C, NIST_TARGET_C = 21.5, 4.0, 8.0


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks, so ties do not bias the rank correlation."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    ranks[order] = np.arange(1, x.size + 1, dtype=float)
    # average the ranks within each run of equal values
    sx = x[order]
    i = 0
    while i < sx.size:
        j = i
        while j + 1 < sx.size and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    d = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def _standardised_betas(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Regression coefficients on z-scored predictors and response.

    Standardising puts every parameter on the same footing, so the coefficients
    can be read against each other however the parameters are scaled. Fitting on
    ranks rather than values would answer a different question; this is the
    linear share.
    """
    Xz = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    yz = (y - y.mean()) / (y.std() if y.std() > 0 else 1.0)
    A = np.column_stack([np.ones(Xz.shape[0]), Xz])
    beta, *_ = np.linalg.lstsq(A, yz, rcond=None)
    return beta[1:]


def _bootstrap_share(y: np.ndarray, threshold: float, draws: int = 10000,
                     seed: int = 1) -> Dict:
    """Percentile interval for the share above a threshold, resampling appliances.

    The population is a sample from the parameter ranges, so the share it gives
    carries sampling error that a single run cannot show. Resampling appliances
    with replacement propagates it without further simulation.
    """
    rng = np.random.default_rng(seed)
    n = y.size
    if n == 0:
        return {}
    idx = rng.integers(0, n, size=(draws, n))
    shares = (y[idx] > threshold).mean(axis=1)
    return {"point_pct": round(100 * float((y > threshold).mean()), 1),
            "lo_pct": round(100 * float(np.percentile(shares, 2.5)), 1),
            "hi_pct": round(100 * float(np.percentile(shares, 97.5)), 1),
            "draws": draws, "n": int(n)}


def stage_sensitivity(long: List[Config], theta=THETA_US, n=None,
                      samples: List[Dict[str, float]] | None = None) -> Dict:
    """Which sampled parameters drive exposure, unattacked and guarded.

    Paper: Section 8.

    The sweep already draws every appliance parameter jointly, so the variation
    needed for a global sensitivity analysis is present without further
    simulation: what is missing is the outcome beside each draw. This records
    both, for the population with no attacker and for the guarded population
    under A1, and reports the rank correlation and the standardised regression
    coefficient of each parameter against each outcome.

    One-at-a-time sweeps answer a narrower question and are reported separately
    for the parameters with no published value (``door`` for the door load).
    """
    if samples is None:
        _, samples, _, _ = build_population()
    cfgs = long[:n] if n else long
    samples = samples[:len(cfgs)]
    # Each outcome is scored over exactly the window its own stage uses, so the
    # coefficients explain the figures the paper reports rather than a third
    # quantity: the population baseline after settling, the guarded run whole.
    t_plain = cfgs[0].sim.start_h + SETTLE_H
    t_guard = cfgs[0].sim.start_h
    a1 = next(a for a in ATTACKS.values() if a.name.startswith("A1"))

    plain, guarded = [], []
    elig = set(int(i) for i in _eligible_for_bound(cfgs, theta))
    for i, c in enumerate(cfgs):
        tr = simulate(c, None, NONE)
        plain.append(max_window(tr.T_food[tr.t_h >= t_plain] > theta))
        if i in elig:
            g = make_sound_guardian(c, honour_defrost=True, release_frac=-1.0)
            tg = simulate(c, a1, g)
            guarded.append((i, max_window(tg.T_food[tg.t_h >= t_guard] > theta)))

    keys = sorted(samples[0])
    X = np.array([[float(s[k]) for k in keys] for s in samples])
    y_plain = np.array(plain, float)

    gi = np.array([i for i, _ in guarded], dtype=int)
    y_guard = np.array([w for _, w in guarded], float)

    out = {
        "appliances": len(cfgs),
        "eligible_for_the_guarded_outcome": int(gi.size),
        "parameters": keys,
        # The sweep draws the parameters jointly, so resampling appliances
        # propagates that joint uncertainty into the share itself rather than
        # reporting a point estimate as if the population were the world.
        "bootstrap_95_pct": {
            "unattacked_breach_share": _bootstrap_share(y_plain, 2.0),
            "guarded_breach_share": _bootstrap_share(y_guard, 2.0),
        },
        "unattacked": {
            "breach_count": int((y_plain > 2.0).sum()),
            "median_h": round(float(np.median(y_plain)), 2),
            "spearman": {k: round(_spearman(X[:, j], y_plain), 3)
                         for j, k in enumerate(keys)},
            "standardised_beta": {k: round(float(b), 3) for k, b in
                                  zip(keys, _standardised_betas(X, y_plain))},
        },
        "guarded_under_A1": {
            "breach_count": int((y_guard > 2.0).sum()),
            "median_h": round(float(np.median(y_guard)), 2),
            "spearman": {k: round(_spearman(X[gi, j], y_guard), 3)
                         for j, k in enumerate(keys)},
            "standardised_beta": {k: round(float(b), 3) for k, b in
                                  zip(keys, _standardised_betas(X[gi], y_guard))},
        },
    }
    for name, blk in (("unattacked", out["unattacked"]),
                      ("guarded_under_A1", out["guarded_under_A1"])):
        ranked = sorted(blk["spearman"].items(), key=lambda kv: -abs(kv[1]))
        blk["ranked_by_absolute_spearman"] = [k for k, _ in ranked]
    return out


def stage_accumulator(long: List[Config], theta=THETA_US, n: int = 40) -> Dict:
    """The binned exposure ledger against an exact trailing-window integral.

    Paper: Section 10.7.

    The guardian keeps exposure in bins so that it needs no history buffer, and
    the bound it enforces is only as good as that approximation. A ring of
    exactly N bins, each cleared as it is re-entered, retains W - W/N of history
    rather than W, so exposure leaves the ledger up to one bin early and the
    total reads *low*, which is the direction that breaks the guarantee. The
    ledger therefore carries N + 1 slots. This measures the residual error on
    live runs, against an exact integral of the ledger's own accrual indicator,
    and reports it signed: a negative difference is the ledger reading below the
    true trailing-window total and must not occur at all.
    """
    a1 = next(a for a in ATTACKS.values() if a.name.startswith("A1"))
    worst_under, worst_over, checked = 0.0, 0.0, 0
    per = []
    for c in long[:n]:
        g = make_sound_guardian(c, honour_defrost=True, release_frac=0.8,
                                record_ledger=True)
        simulate(c, a1, g)
        if not g.ledger_trace:
            continue
        t = np.array([r[0] for r in g.ledger_trace])
        binned = np.array([r[1] for r in g.ledger_trace])
        ind = np.array([r[2] for r in g.ledger_trace])
        dt_h = g.dt / 3600.0
        cum = np.concatenate(([0.0], np.cumsum(ind) * dt_h))
        k_w = int(round(g.window_h / dt_h))
        exact = cum[1:] - cum[np.maximum(np.arange(t.size) + 1 - k_w, 0)]
        full = np.arange(t.size) >= k_w          # only once a whole window is in view
        if not full.any():
            continue
        d = binned[full] - exact[full]
        worst_under = min(worst_under, float(d.min()))
        worst_over = max(worst_over, float(d.max()))
        checked += 1
        per.append({"under_h": round(float(min(0.0, d.min())), 6),
                    "over_h": round(float(max(0.0, d.max())), 6)})
    bin_h = long[0].sim.dt_s and (24.0 / 96)
    return {
        "appliances": checked,
        "attack": a1.name,
        "bin_h": round(bin_h, 4),
        "worst_read_below_the_exact_window_h": round(worst_under, 6),
        "worst_read_above_the_exact_window_h": round(worst_over, 6),
        "over_read_within_one_bin": bool(worst_over <= bin_h + 1e-9),
        "never_reads_below": bool(worst_under >= -1e-9),
        "as_share_of_budget_pct": round(100 * worst_over / 2.0, 2),
    }


def stage_dichotomy(day: List[Config], theta=THETA_US, n: int = 40,
                    offset_C: float = 0.1, air_cap_C: float = 40.0) -> Dict:
    """Exposure committed from one food state, as the air state varies.

    Paper: Section 10.8, Table 6.

    This is the whole of Corollary~2 in two numbers. The core is held just below
    the limit, where a core-indexed reserve reads near zero, and only the air is
    varied: first to the core's own temperature, which is what that reserve
    assumes, then to the warmest the plant reaches with the defrost heater
    engaged, which is what an attacker arranges. The gap between the two columns
    is exposure the reserve cannot see.
    """
    from .sound_guardian import worst_door_duty

    budget_h = day[0].defences[0].budget_h if day[0].defences else 2.0
    Tf0 = theta - offset_C
    rows = {"at the food core": [], "at the reachable maximum": []}
    for c in day[:n]:
        P = c.plant
        p_ = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA, "h_af": P.h_af,
              "Q_comp": P.Q_comp, "T_room": P.T_room}
        q_door = worst_door_duty(c) * P.Q_door
        rows["at the food core"].append(
            _committed(p_, Tf0, Tf0, budget_h, c.controller.setpoint,
                       c.controller.hysteresis, theta, q_door))
        # The warmest air a forced defrost can drive the cabinet to, held to a
        # cap so the figure does not rest on an unbounded heater model.
        T_air0 = min(air_cap_C, P.T_room + P.Q_heat / P.UA)
        rows["at the reachable maximum"].append(
            _committed(p_, Tf0, T_air0, budget_h, c.controller.setpoint,
                       c.controller.hysteresis, theta, q_door))

    out = {"appliances": min(n, len(day)), "core_C": round(Tf0, 3),
           "budget_h": budget_h, "air_cap_C": air_cap_C}
    for k, v in rows.items():
        v = np.array(v)
        out[k] = {"median_h": round(float(np.median(v)), 3),
                  "max_h": round(float(v.max()), 3),
                  "at_budget": int((v >= budget_h - 1e-9).sum()),
                  "of": int(v.size)}
    return out


def _committed(p, Tf0: float, Ta0: float, cap_h: float, setpoint: float,
               hysteresis: float, theta: float, q_extra: float = 0.0,
               dt: float = 10.0) -> float:
    """Exposure a re-chill costs from a given pair of states, capped at cap_h.

    Unlike the reserve's own recovery integration, this does not stop at the
    first step with the core below the limit. Here the core starts below it and
    the air above it, so the core warms through the limit before it returns, and
    an early exit would report that crossing as costing nothing. The integration
    runs until the core is below the limit and falling.
    """
    Ta, Tf, hours = Ta0, Tf0, 0.0
    for _ in range(int(cap_h * 3600 / dt)):
        comp = Ta > setpoint - hysteresis
        q = p["h_af"] * (Tf - Ta)
        Ta += (p["UA"] * (p["T_room"] - Ta) + q - p["Q_comp"] * comp + q_extra) / p["C_air"] * dt
        Tf_next = Tf - q / p["C_food"] * dt
        if Tf_next > theta:
            hours += dt / 3600
        elif Tf_next <= Tf:
            return hours
        Tf = Tf_next
    return cap_h


def stage_trip(long: List[Config], theta=THETA_US, n=None,
               room_bound: bool = False, honour_defrost: bool = True) -> Dict:
    """The state at the first intervention, and the cost of holding with no adversary.

    Paper: Sections 10.6 and 10.7, and Table 7.

    Three quantities the paper asserts are measured here rather than asserted.
    First, what the plant looks like when the guardian trips: the air, the core,
    the gap between them, the reserve's prediction at that moment and the
    exposure that in fact followed. The abstract's claim that the mechanism
    trips while the core is below the limit rests on this. Second, what each
    accumulator costs over a five-day horizon with no attacker present, which is
    the cost argument of Section 10.7. Third, the reserve's value at the warmest
    air a forced defrost can reach, which bounds what any core-indexed reserve
    can promise.
    """
    t0 = long[0].sim.start_h
    elig = _eligible_for_bound(long, theta)
    if n:
        elig = elig[:n]

    # --- what the plant looks like at the first intervention
    a1 = next(a for a in ATTACKS.values() if a.name.startswith("A1"))
    seen = []
    for i in elig:
        c = long[i]
        g = make_sound_guardian(c, honour_defrost=honour_defrost, release_frac=-1.0,
                                room_bound=room_bound)
        tr = simulate(c, a1, g)
        if not g.interventions:
            continue
        t_trip = g.interventions[0]
        k = min(int(np.searchsorted(tr.t_h, t_trip)), tr.t_h.size - 1)
        after = (tr.t_h >= t_trip) & (tr.t_h >= t0)
        m = tr.t_h >= t0
        seen.append({
            "air": float(tr.T_air[k]),
            "core": float(tr.T_food[k]),
            "predicted": (float(g.reserve_at_first_intervention)
                          if g.reserve_at_first_intervention is not None
                          else float("nan")),
            "followed": float((tr.T_food[after] > theta).sum() * c.sim.dt_s / 3600),
            "window": max_window(tr.T_food[m] > theta),
        })

    def band(vals):
        v = np.array([x for x in vals if x == x], dtype=float)
        if v.size == 0:
            return None
        return {"median": round(float(np.median(v)), 2),
                "min": round(float(v.min()), 2),
                "max": round(float(v.max()), 2)}

    def describe(subset):
        if not subset:
            return {"runs": 0}
        return {
            "runs": len(subset),
            "cabinet_air_C": band([d["air"] for d in subset]),
            "food_core_C": band([d["core"] for d in subset]),
            "air_minus_core_K": band([d["air"] - d["core"] for d in subset]),
            "reserve_prediction_h": band([d["predicted"] for d in subset]),
            "exposure_after_the_trip_h": band([d["followed"] for d in subset]),
            "core_below_the_limit_at_every_trip":
                bool(all(d["core"] < theta for d in subset)),
            "core_below_the_limit": int(sum(d["core"] < theta for d in subset)),
        }

    # The claim the paper makes is about the runs that went on to breach, which
    # is a different and much smaller set than every run that intervened.
    breached = [d for d in seen if d["window"] > 2.0]
    trip = {
        "appliances_that_intervened": len(seen),
        "of": int(len(elig)),
        "every_intervention": describe(seen),
        "interventions_that_breached": describe(breached),
        # Kept per run so the figure can be redrawn without re-simulating.
        "per_run": [{"air_C": round(d["air"], 3), "core_C": round(d["core"], 3),
                     "predicted_h": round(d["predicted"], 3),
                     "followed_h": round(d["followed"], 3),
                     "window_h": round(d["window"], 3)} for d in seen],
    }

    # --- what each accumulator costs with no adversary present
    cost = {}
    for label, release in (("latching", -1.0), ("windowed", 0.8)):
        frac, never_released = [], 0
        for i in elig:
            c = long[i]
            g = make_sound_guardian(c, honour_defrost=True, release_frac=release,
                                    room_bound=room_bound)
            simulate(c, None, g)
            frac.append(g.guard_steps / max(g.steps, 1))
            if g.guard_steps and not getattr(g, "releases", []):
                never_released += 1
        cost[label] = {
            "occupancy_median": round(float(np.median(frac)), 3),
            "occupancy_max": round(float(np.max(frac)), 3),
            "never_handed_back": never_released,
            "runs": int(len(frac)),
        }

    return {"observer_init": "max(air_running_max, room)" if room_bound else "air + margin",
            "honour_defrost": honour_defrost,
            "attack": a1.name,
            "at_first_intervention": trip,
            "cost_with_no_adversary": cost}


def _warm_up_hours(plant, room_C: float, start_C: float, target_C: float,
                   dt_s: float = 10.0, cap_h: float = 48.0) -> float:
    """Hours for the food node to reach ``target_C`` with no cooling and the door shut."""
    Ta = Tf = start_C
    for k in range(int(cap_h * 3600 / dt_s)):
        if Tf >= target_C:
            return k * dt_s / 3600
        q = plant.h_af * (Tf - Ta)
        Ta += (plant.UA * (room_C - Ta) + q) / plant.C_air * dt_s
        Tf += -q / plant.C_food * dt_s
    return float("nan")


def stage_validation(day: List[Config], theta=THETA_US) -> Dict:
    """The warm-up law against an independent measured power-off experiment.

    Paper: Section 4. The model is calibrated to a guidance envelope rather than
    to a measured trace, so this compares its predicted time to reach
    8 C with the power off against the two NISTIR 7656 trials, across the thermal
    mass range the sweep samples. The measured load is vaccine vials rather than
    food, so this is a consistency check across products, not a fit.
    """
    base = load_config("configs/literature.json")
    ranges, _ = load_ranges("configs/sweep.json")
    lo_kg, hi_kg = ranges["food_kg"]
    out = {
        "room_C": NIST_ROOM_C, "start_C": NIST_START_C, "target_C": NIST_TARGET_C,
        "measured_h": {k: {"min": min(v), "max": max(v), "n_positions": len(v)}
                       for k, v in NIST_TIME_TO_8C_H.items()},
        "measured_all_sensors_h": NIST_ALL_SENSORS_H,
        "predicted_h": {},
    }
    for kg in (lo_kg, base.plant.C_food / 4186.0, hi_kg):
        pl = replace(base.plant, C_food=kg * 4186.0)
        out["predicted_h"][f"{kg:.1f} kg water-equivalent"] = round(
            _warm_up_hours(pl, NIST_ROOM_C, NIST_START_C, NIST_TARGET_C), 2)
    pred = [v for v in out["predicted_h"].values() if v == v]
    meas = [h for v in NIST_TIME_TO_8C_H.values() for h in v]
    out["predicted_range_h"] = [min(pred), max(pred)]
    out["measured_range_h"] = [min(meas), max(meas)]
    out["measured_range_inside_predicted"] = bool(
        min(pred) <= min(meas) and max(meas) <= max(pred))
    return out


MEASURED_DIR = "data/safeconsume"


def stage_measured(day: List[Config], theta=THETA_US, data_dir: str = MEASURED_DIR,
                   window_h: float = 24.0, budget_h: float = 2.0) -> Dict:
    """The population claim against logged traces from real refrigerators.

    Paper: Sections 4 and 9. Section 9 computes the share of a sampled population
    that exceeds the budget with no attacker; the same quantity is computed here
    on household traces from five countries. The loggers record cabinet air, so
    core exposure is obtained by driving the food node from the measured air at
    the nominal time constant and at the ends of the swept range.

    The five national teams used different logging hardware, so the loader
    locates each file's temperature and time columns rather than assuming a
    layout, and reports every workbook it rejects with the reason. Traces whose
    derived sampling interval is not physically plausible are rejected rather
    than integrated, because a misread time axis yields a confident wrong answer.

    The data are not redistributed with this repository. Fetch them from Mendeley
    Data, 10.17632/bcthw2mktz.3, and unpack the per-country folders into
    ``data/safeconsume``.
    """
    root = Path(data_dir)
    source = "Mendeley Data 10.17632/bcthw2mktz.3"
    if not root.is_dir():
        return {"available": False, "expected_at": str(root), "source": source}
    profiles, rejected = load_all(root)
    if not profiles:
        return {"available": False, "expected_at": str(root), "source": source,
                "rejected": [{"file": n, "reason": w} for n, w in rejected]}

    base = load_config("configs/literature.json")
    ranges, _ = load_ranges("configs/sweep.json")
    kg_lo, kg_hi = ranges["food_kg"]
    h_lo, h_hi = ranges["h_af"]
    taus = {
        "nominal": base.plant.C_food / base.plant.h_af / 3600,
        "fastest swept": kg_lo * 4186.0 / h_hi / 3600,
        "slowest swept": kg_hi * 4186.0 / h_lo / 3600,
    }

    def worst(t, y, limit):
        return max_trailing_window(t, hours_above(t, y, limit), window_h)

    rows, by_country = [], {}
    for p in profiles:
        air_w = worst(p.hours, p.air_C, theta)
        food_w = {k: worst(p.hours, food_from_air(p, tau), theta)
                  for k, tau in taus.items()}
        rows.append({"name": p.name, "country": p.country,
                     "hours": round(p.span_h, 1),
                     "interval_min": round(p.interval_h * 60, 2),
                     "mean_air_C": round(float(p.air_C.mean()), 2),
                     "air_window_h": round(air_w, 2),
                     "food_window_h": {k: round(v, 2) for k, v in food_w.items()}})
        by_country.setdefault(p.country, []).append(float(p.air_C.mean()))

    def share(values):
        k = sum(v > budget_h for v in values)
        n = len(values)
        return {"count": int(k), "of": n, "pct": round(100 * k / n, 1),
                "ci95_wilson_pct": _wilson(k, n),
                "saturated": int(sum(v >= window_h - 0.01 for v in values)),
                "median_h": round(float(np.median(values)), 2)}

    means = np.array([r["mean_air_C"] for r in rows])
    sensitivity = {}
    for limit in (theta, 5.0, 6.0, 7.0, 8.0):
        vals = [worst(p.hours, food_from_air(p, taus["nominal"]), limit)
                for p in profiles]
        sensitivity[f"{limit:.2f}C"] = share(vals)

    return {
        "available": True,
        "source": source,
        "licence": "CC BY 4.0",
        "workbooks_in_deposit": len(profiles) + len(rejected),
        "appliances": len(rows),
        "rejected": [{"file": n, "reason": w} for n, w in rejected],
        "countries": {c: {"n": len(v), "mean_air_C": round(float(np.mean(v)), 2)}
                      for c, v in sorted(by_country.items())},
        "median_hours_logged": round(float(np.median([r["hours"] for r in rows])), 1),
        "logging_interval_min": sorted({r["interval_min"] for r in rows}),
        "mean_air_C": {"mean": round(float(means.mean()), 2),
                       "median": round(float(np.median(means)), 2),
                       "min": round(float(means.min()), 2),
                       "max": round(float(means.max()), 2),
                       "above_limit": int((means > theta).sum())},
        "food_node_time_constants_h": {k: round(v, 2) for k, v in taus.items()},
        "window_h": window_h,
        "budget_h": budget_h,
        "breach_air": share([r["air_window_h"] for r in rows]),
        "breach_food": {k: share([r["food_window_h"][k] for r in rows]) for k in taus},
        "limit_sensitivity": sensitivity,
        "per_appliance": rows,
    }


def _wilson(k: int, n: int) -> List[float]:
    """Wilson 95 per cent interval for a share, in per cent.

    The normal approximation is unusable here because the observed share sits
    against the boundary.
    """
    if n == 0:
        return [0.0, 0.0]
    z = 1.959964
    ph = k / n
    d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, centre - half), 1),
            round(100 * min(1.0, centre + half), 1)]


DOOR_LOADS_W = [0.0, 100.0, 200.0, 400.0, 800.0]


def stage_door(day: List[Config], theta=THETA_US) -> Dict:
    """One-at-a-time sensitivity to the assumed door heat load.

    Paper: Section 8, Sensitivity Sweep.

    Q_door is the one parameter with no published value that the sweep holds
    fixed, because daily door energy is the product of that load and the number
    of openings, and the number of openings is swept. Varying it alone is what
    entitles the paper to say the attacked results do not depend on it.
    """
    import copy
    a1 = next(a for a in ATTACKS.values() if a.name.startswith("A1"))
    rows = {}
    for q in DOOR_LOADS_W:
        normal, attacked = [], []
        for c in day:
            cc = copy.deepcopy(c)
            cc.plant.Q_door = q
            normal.append((simulate(cc, None, NONE).T_food > theta).sum() * 10 / 3600)
            attacked.append((simulate(cc, a1, NONE).T_food > theta).sum() * 10 / 3600)
        normal, attacked = np.array(normal), np.array(attacked)
        rows[f"{q:g}W"] = {
            "breach_2h_share_pct": round(100 * float((normal > 2).mean()), 1),
            "breach_2h_count": int((normal > 2).sum()),
            "median_h_no_attack": round(float(np.median(normal)), 2),
            "median_h_A1": round(float(np.median(attacked)), 2),
        }
    return {"assumed_W": 200.0, "by_load": rows}


def _safe_subset(day: List[Config], theta=THETA_US) -> List[Config]:
    """Appliances that spend no time above the limit on a normal day."""
    return [c for c in day
            if (simulate(c, None, NONE).T_food > theta).sum() == 0]


ATTACK_MENU = ([AttackSpec(f"sp{v}", setpoint=float(v)) for v in range(4, 13)]
               + [AttackSpec("compressor off", compressor_off=True),
                  AttackSpec("forced defrost", heater_on=True)])


def _calibrate_cusum(cfgs: List[Config], reference: str, pct=99.0) -> float:
    """Threshold at the given percentile of the statistic on a normal day.

    Without this the detector is scored at an arbitrary sensitivity. The paper
    sets each threshold so that the false-alarm rate on an unattacked day is
    about one per cent, which is what makes D1 and D2 comparable to each other
    and to the enforcement baselines.
    """
    peaks = []
    for c in cfgs:
        spec = DefenceSpec("cal", kind="cusum", cusum_reference=reference,
                           cusum_h=float("inf"))
        d = make_defence(spec, c.controller.setpoint, c.controller.hysteresis,
                         c.sim.dt_s)
        simulate(c, None, d)
        peaks.append(d.S_max)
    return float(np.percentile(peaks, pct))


def stage_detectors(day: List[Config], theta=THETA_US, n=None) -> Dict:
    """What the CUSUM detectors see, and what a response is worth.

    Paper: Section 10.2, Detection as a baseline.
    """
    cfgs = _safe_subset(day)[:n] if n else _safe_subset(day)
    h1 = _calibrate_cusum(cfgs, "commanded")
    h2 = _calibrate_cusum(cfgs, "baseline")
    false1 = sum(_fires(c, "commanded", h1, False) for c in cfgs) / len(cfgs)
    false2 = sum(_fires(c, "baseline", h2, False) for c in cfgs) / len(cfgs)
    variants = [("D1", "commanded", h1, False), ("D2", "baseline", h2, False),
                ("D2+response", "baseline", h2, True)]
    seen, hours, above, alarm = {}, {}, {}, {}
    for name, atk in ATTACKS.items():
        for lbl, ref, h, act in variants:
            det, hs, when, accrued = 0, [], [], []
            for c in cfgs:
                spec = DefenceSpec(lbl, kind="cusum", cusum_reference=ref,
                                   cusum_h=h, cusum_act=act, cusum_latch=True)
                d = make_defence(spec, c.controller.setpoint,
                                 c.controller.hysteresis, c.sim.dt_s)
                tr = simulate(c, atk, d)
                det += int(bool(d.interventions))
                hs.append(float((tr.T_food > theta).sum() * c.sim.dt_s / 3600))
                if d.alarm_t is not None:
                    when.append(d.alarm_t)
                    upto = tr.t_h <= d.alarm_t
                    accrued.append(float((tr.T_food[upto] > theta).sum()
                                         * c.sim.dt_s / 3600))
            seen[f"{name}|{lbl}"] = round(100 * det / len(cfgs), 1)
            hours[f"{name}|{lbl}"] = round(float(np.median(hs)), 2)
            above[f"{name}|{lbl}"] = round(100 * float(np.mean(np.array(hs) > 2.0)), 1)
            if when:
                alarm[f"{name}|{lbl}"] = [round(float(np.median(when)), 2),
                                          round(float(np.median(accrued)), 2)]
    none_h = {name: round(float(np.median([
        (simulate(c, atk, NONE).T_food > theta).sum() * c.sim.dt_s / 3600
        for c in cfgs])), 2) for name, atk in ATTACKS.items()}
    return {"appliances": len(cfgs),
            "threshold_commanded_Ch": round(h1, 3),
            "threshold_baseline_Ch": round(h2, 3),
            "false_alarm_pct_D1": round(100 * false1, 1),
            "false_alarm_pct_D2": round(100 * false2, 1),
            "detected_pct": seen, "median_hours": hours,
            "share_above_2h_pct": above,
            "median_alarm_hour_and_exposure_accrued": alarm,
            "median_hours_no_defence": none_h,
            "share_above_2h_no_defence_pct": {
                name: round(100 * float(np.mean([
                    (simulate(c, atk, NONE).T_food > theta).sum()
                    * c.sim.dt_s / 3600 > 2.0 for c in cfgs])), 1)
                for name, atk in ATTACKS.items()}}


def _fires(c: Config, reference: str, h: float, act: bool) -> int:
    spec = DefenceSpec("d", kind="cusum", cusum_reference=reference,
                       cusum_h=h, cusum_act=act, cusum_latch=True)
    d = make_defence(spec, c.controller.setpoint, c.controller.hysteresis, c.sim.dt_s)
    simulate(c, None, d)
    return int(bool(d.interventions))


def stage_thresholds(day: List[Config], theta=THETA_US, n=None,
                     partial_path: str | None = None) -> Dict:
    """34 threshold configurations, the attacker re-tuning against each.

    Paper: Section 10.1, Threshold choice is not the explanation.

    For every configuration the attacker picks the most damaging option available
    to it (nine setpoints, a held-off compressor, a forced defrost), and that
    choice is what is scored, so a configuration cannot win by being tuned against
    one named attack.
    """
    cfgs = _safe_subset(day)[:n] if n else _safe_subset(day)
    combos = ([("B1", b1, None) for b1 in range(5, 11)]
              + [("B2", None, b2) for b2 in range(5, 9)]
              + [("B1+B2", b1, b2) for b1 in range(5, 11) for b2 in range(5, 9)])

    def build(c, b1, b2):
        parts = []
        if b1 is not None:
            parts.append(make_defence(DefenceSpec("b1", kind="B1", trigger_C=float(b1)),
                                      c.controller.setpoint, c.controller.hysteresis,
                                      c.sim.dt_s))
        if b2 is not None:
            parts.append(make_defence(DefenceSpec("b2", kind="B2", sp_max=float(b2)),
                                      c.controller.setpoint, c.controller.hysteresis,
                                      c.sim.dt_s))
        return parts[0] if len(parts) == 1 else Composite(parts)

    rows = []
    for k, (label, b1, b2) in enumerate(combos):
        worst, trips = [], 0
        for c in cfgs:
            best = 0.0
            for atk in ATTACK_MENU:
                tr = simulate(c, atk, build(c, b1, b2))
                best = max(best, float((tr.T_food > theta).sum() * c.sim.dt_s / 3600))
            worst.append(best)
            d = build(c, b1, b2)
            simulate(c, None, d)
            trips += int(bool(d.interventions))
        rows.append({"config": label, "b1_trigger_C": b1, "b2_cap_C": b2,
                     "median_worst_case_h": round(float(np.median(worst)), 2),
                     "false_trip_pct": round(100 * trips / len(cfgs), 1)})
        if partial_path:
            with open(partial_path, "w") as f:
                json.dump({"appliances": len(cfgs), "done": k + 1,
                           "of": len(combos), "rows": rows}, f, indent=2)
        print(f"    config {k+1}/{len(combos)} {label} "
              f"b1={b1} b2={b2}: {rows[-1]['median_worst_case_h']} h, "
              f"{rows[-1]['false_trip_pct']}% false trips", flush=True)
    best = min(rows, key=lambda r: r["median_worst_case_h"])
    quiet = [r for r in rows if r["false_trip_pct"] < 5.0]
    return {"appliances": len(cfgs), "configurations": len(rows), "rows": rows,
            "best_median_h": best["median_worst_case_h"],
            "best_false_trip_pct": best["false_trip_pct"],
            "configs_below_5pct_false_trips": len(quiet),
            "best_median_h_among_quiet": round(min(r["median_worst_case_h"]
                                                   for r in quiet), 2) if quiet else None,
            "any_below_2h": bool(best["median_worst_case_h"] < 2.0)}


def stage_baseline(day: List[Config], theta=THETA_US) -> Dict:
    """The single baseline appliance of configs/literature.json.

    Paper: Table 3, Baseline-appliance results.

    Reported per scenario and defence, so the table can be checked row by row
    rather than taken on trust.
    """
    from .metrics import score
    base = load_config("configs/literature.json")
    wanted = ("No defence", "B1", "B2", "B3")
    defs = [d for d in base.defences if d.name.startswith(wanted)]
    rows = {}
    for sname, atk in [("Normal", None)] + list(ATTACKS.items()):
        for d in defs:
            sc = score(simulate(base, atk, d), base.sim.food_limit_C,
                       base.sim.dt_s, base.sim.check_time_h)
            rows[f"{sname}|{d.name}"] = {
                "peak_air_C": sc["peak_air_C"], "peak_food_C": sc["peak_food_C"],
                "food_h": sc["food_h_above_limit"],
                "degree_hours": sc["food_degh_above_limit"],
                "at_check_C": sc["food_at_check_C"],
                "interventions": sc["interventions"]}
    return {"appliance": "configs/literature.json", "rows": rows}

STAGES = {"sweep": stage_sweep, "fleet": stage_fleet, "observer": stage_observer,
          "reserve": stage_reserve, "guardian": stage_guardian,
          "detectors": stage_detectors, "thresholds": stage_thresholds, "door": stage_door,
    "design": stage_design,
    "repeat": stage_repeat,
    "adaptive": stage_adaptive,
    "dichotomy": stage_dichotomy,
    "sensitivity": stage_sensitivity,
    "accumulator": stage_accumulator,
    "trip": stage_trip,
    "validation": stage_validation,
    "measured": stage_measured,
          "baseline": stage_baseline}
LONG_STAGES = {"fleet", "guardian", "design", "repeat", "adaptive", "trip",
               "sensitivity"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/paper_numbers.json")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--quick", action="store_true",
                    help="subset the population; for checking the plumbing, not the paper")
    a = ap.parse_args(argv)
    names = list(STAGES) if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    base, samples, day, long = build_population()
    if a.quick:
        day, long = day[:12], long[:12]
    out = {"_config": {"seed": SEED, "n_population": len(day),
                       "settle_h": SETTLE_H, "measure_h": MEASURE_H,
                       "dt_s": base.sim.dt_s, "quick": bool(a.quick)}}
    for name in names:
        t = time.time()
        fn = STAGES[name]
        kw = {"n": 8} if (a.quick and name in ("observer", "guardian")) else {}
        out[name] = fn(long if name in LONG_STAGES else day, **kw)
        out[name]["_seconds"] = round(time.time() - t, 1)
        print(f"  {name}: {out[name]['_seconds']} s", flush=True)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
