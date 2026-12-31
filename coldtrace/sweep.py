"""Sensitivity sweep (paper Algorithm 4): Latin-hypercube samples of fridge
parameters, each run against every attack and defence.
Usage: python -m coldtrace.sweep configs/literature.json configs/sweep.json -n 400 -o results/sweep.csv"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .experiment import write_csv
from .metrics import score
from .params import Config, load_config
from .simulate import simulate


def latin_hypercube(n: int, ranges: Dict[str, Tuple[float, float]], seed: int) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = list(ranges)
    u = np.empty((n, len(names)))
    for j in range(len(names)):  # one stratum per sample, shuffled per parameter
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return [{k: ranges[k][0] + u[i, j] * (ranges[k][1] - ranges[k][0]) for j, k in enumerate(names)}
            for i in range(n)]


def apply_sample(base: Config, s: Dict[str, float]) -> Config:
    c = copy.deepcopy(base)
    P, C, S = c.plant, c.controller, c.sim
    for k in ["UA", "T_room", "Q_comp", "Q_heat", "h_af"]:
        if k in s:
            setattr(P, k, float(s[k]))
    if "food_kg" in s:
        P.C_food = float(s["food_kg"]) * 4186.0
    if "C_air_kJ" in s:
        P.C_air = float(s["C_air_kJ"]) * 1000.0
    if "setpoint" in s:
        C.setpoint = float(s["setpoint"])
        P.T_init_air = P.T_init_food = C.setpoint
    if "defrost_interval_h" in s:  # defrosts every interval, first one at a sampled phase
        iv = float(s["defrost_interval_h"])
        dur = float(s.get("defrost_min", 25.0)) / 60
        phase = float(s.get("defrost_phase", 0.0)) * iv
        starts = np.arange(S.start_h + phase, S.start_h + S.duration_h, iv)
        C.defrost_windows = [(float(a), float(a + dur)) for a in starts]
    if "doors_per_day" in s:  # spread openings over awake hours, outside the attack window
        n = int(round(s["doors_per_day"]))
        awake = np.r_[np.linspace(18.0, 22.0, 64, endpoint=False), np.linspace(31.0, 42.0, 176, endpoint=False)]
        C.door_openings = [float(x) for x in awake[np.linspace(0, len(awake) - 1, n).astype(int)]] if n > 0 else []
        C.door_duration_min = float(s.get("door_open_min", C.door_duration_min))
    return c


def run_sweep(base: Config, ranges: Dict[str, Tuple[float, float]], n: int, seed: int = 1,
              fixed: Dict[str, float] | None = None,
              include_normal: bool = True, progress: bool = False) -> List[dict]:
    samples = latin_hypercube(n, ranges, seed)
    scenarios = ([("Normal (no attack)", None)] if include_normal else []) + [(a.name, a) for a in base.attacks]
    rows = []
    for i, s in enumerate(samples):
        cfg = apply_sample(base, {**(fixed or {}), **s})
        for sname, spec in scenarios:
            for d in cfg.defences:
                tr = simulate(cfg, spec, d)
                sc = score(tr, cfg.sim.food_limit_C, cfg.sim.dt_s, cfg.sim.check_time_h)
                rows.append({"sample": i, **{k: round(v, 4) for k, v in s.items()},
                             "scenario": sname, "defence": d.name,
                             "duty": round(float(tr.compressor.mean()), 3), **sc})
        if progress and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} samples", flush=True)
    return rows


def load_ranges(path: str | Path) -> Tuple[Dict[str, Tuple[float, float]], dict]:
    raw = json.loads(Path(path).read_text())
    return {k: tuple(v) for k, v in raw["ranges"].items()}, raw.get("fixed", {})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Latin-hypercube sensitivity sweep.")
    ap.add_argument("config")
    ap.add_argument("ranges")
    ap.add_argument("-n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-o", "--out", default="results/sweep.csv")
    a = ap.parse_args(argv)
    ranges, fixed = load_ranges(a.ranges)
    rows = run_sweep(load_config(a.config), ranges, a.n, a.seed, fixed=fixed, progress=True)
    write_csv(rows, a.out)
    print(f"wrote {len(rows)} runs to {a.out}")


if __name__ == "__main__":
    main()
