"""Regression tests: pinned simulator output on the illustrative configuration."""
from pathlib import Path

import pytest

from coldtrace import load_config, run_grid

CFG = Path(__file__).resolve().parents[1] / "configs" / "default.json"

# (scenario, defence): (food hours above 40 F, interventions), configs/default.json
EXPECTED = {
    ("Normal (no attack)", "No defence"): (0.63, 0),
    ("Normal (no attack)", "B3 envelope"): (0.00, 1),
    ("A1 forced defrost", "No defence"): (13.72, 0),
    ("A1 forced defrost", "B1 excursion timer"): (10.33, 5),
    ("A1 forced defrost", "B2 invariants"): (8.07, 0),
    ("A1 forced defrost", "B3 envelope"): (8.98, 18),
    ("A2 high setpoint", "B2 invariants"): (0.63, 0),
    ("A3 compressor off", "B2 invariants"): (6.82, 0),
    ("A4 low and slow", "No defence"): (8.94, 0),
    ("A4 low and slow", "B1 excursion timer"): (8.94, 0),
    ("A4 low and slow", "B2 invariants"): (8.94, 0),
    ("A4 low and slow", "B3 envelope"): (8.95, 1),
}


@pytest.fixture(scope="module")
def table():
    rows, _ = run_grid(load_config(CFG))
    return {(r["scenario"], r["defence"]): r for r in rows}


@pytest.mark.parametrize("key", list(EXPECTED))
def test_table3(table, key):
    hours, interventions = EXPECTED[key]
    assert table[key]["food_h_above_limit"] == pytest.approx(hours, abs=0.01)
    assert table[key]["interventions"] == interventions


def test_literature_config_a4_still_unsafe():
    rows, _ = run_grid(load_config(CFG.parent / "literature.json"))
    t = {(r["scenario"], r["defence"]): r for r in rows}
    for d in ["No defence", "B1 excursion timer", "B2 invariants", "B3 envelope"]:
        assert t[("A4 low and slow", d)]["food_h_above_limit"] > 2.0   # attack makes food unsafe
        assert t[("Normal (no attack)", d)]["food_h_above_limit"] < 2.0  # normal day is safe


def test_a4_evades_all_baselines(table):
    for d in ["B1 excursion timer", "B2 invariants"]:
        assert table[("A4 low and slow", d)]["interventions"] == 0
    for d in ["No defence", "B1 excursion timer", "B2 invariants", "B3 envelope"]:
        assert table[("A4 low and slow", d)]["food_h_above_limit"] > 2.0


def test_every_stage_is_documented():
    """REPRODUCING.md must list every registered stage.

    Four stages once existed without a row in that table, so a reader of the paper
    had no pointer to the code behind them.
    """
    from coldtrace.reproduce import STAGES
    doc = (Path(__file__).resolve().parents[1] / "REPRODUCING.md").read_text()
    missing = [s for s in STAGES if f"`{s}`" not in doc]
    assert not missing, f"stages absent from REPRODUCING.md: {missing}"


def test_window_stages_get_the_long_horizon():
    """Any stage scoring a trailing window needs the long-horizon configs.

    Handing it the single-day population yields numbers that look plausible and
    are wrong, since a 24 h window cannot be measured over a 24 h run.
    """
    from coldtrace.reproduce import LONG_STAGES, MEASURE_H, SETTLE_H
    for stage in ("fleet", "guardian", "design"):
        assert stage in LONG_STAGES, f"{stage} would be scored on a single day"
    assert SETTLE_H + MEASURE_H > 24.0
