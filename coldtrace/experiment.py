"""Runs every attack against every defence and writes the results table."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

from .metrics import score
from .params import Config
from .simulate import Trace, simulate


def run_grid(cfg: Config, include_normal: bool = True) -> Tuple[List[dict], Dict[Tuple[str, str], Trace]]:
    scenarios = ([("Normal (no attack)", None)] if include_normal else []) + \
                [(a.name, a) for a in cfg.attacks]
    rows, traces = [], {}
    for sname, spec in scenarios:
        for d in cfg.defences:
            tr = simulate(cfg, spec, d)
            traces[(sname, d.name)] = tr
            rows.append({"scenario": sname, "defence": d.name,
                         **score(tr, cfg.sim.food_limit_C, cfg.sim.dt_s, cfg.sim.check_time_h)})
    return rows, traces


def write_csv(rows: List[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
