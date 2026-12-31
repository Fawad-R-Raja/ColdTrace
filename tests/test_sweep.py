"""Tests: Latin-hypercube sampling and applying samples to a config."""
from pathlib import Path

import numpy as np

from coldtrace import load_config
from coldtrace.sweep import apply_sample, latin_hypercube, load_ranges

CFG = Path(__file__).resolve().parents[1] / "configs"


def test_latin_hypercube_covers_each_range_once_per_stratum():
    ranges = {"a": (0.0, 1.0), "b": (10.0, 20.0)}
    s = latin_hypercube(50, ranges, seed=3)
    for k, (lo, hi) in ranges.items():
        v = np.array([x[k] for x in s])
        assert v.min() >= lo and v.max() <= hi
        strata = np.floor((v - lo) / (hi - lo) * 50).astype(int)
        assert sorted(strata) == list(range(50))


def test_same_seed_same_samples():
    ranges, _ = load_ranges(CFG / "sweep.json")
    assert latin_hypercube(5, ranges, 7) == latin_hypercube(5, ranges, 7)


def test_apply_sample_sets_values():
    base = load_config(CFG / "literature.json")
    c = apply_sample(base, {"UA": 0.9, "food_kg": 10, "defrost_interval_h": 12, "defrost_min": 30,
                            "defrost_phase": 0.5, "doors_per_day": 10, "door_open_min": 0.5})
    assert c.plant.UA == 0.9
    assert c.plant.C_food == 10 * 4186.0
    assert len(c.controller.defrost_windows) == 2
    assert abs((c.controller.defrost_windows[0][1] - c.controller.defrost_windows[0][0]) * 60 - 30) < 1e-9
    assert len(c.controller.door_openings) == 10
    assert base.plant.UA == 1.2  # base config untouched
