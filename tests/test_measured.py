"""The measured-trace loader, against the layouts the deposit actually uses."""

import numpy as np
import pytest

from coldtrace import measured as M


def test_a_date_column_beside_a_clock_column_gives_the_real_spacing():
    """A date and a clock in separate cells must combine, not read as midnight.

    One national team wrote the calendar date in one column and the time of day
    in the next. Read alone, the date column puts every reading of a day at the
    same instant, which collapses the sampling interval to zero and moves the
    exposure integral onto a step function with daily jumps.
    """
    dates = [f"{1 + i // 24:02d}/03/2018" for i in range(72)]
    clocks = [f"{i % 24:02d}:00:01" for i in range(72)]
    grid = {}
    for r, (d, c) in enumerate(zip(dates, clocks), start=5):
        grid[(r, "A")] = d
        grid[(r, "B")] = c
        grid[(r, "C")] = "5.0"
    hours = M._times(grid, "C", list(range(5, 77)))
    assert hours is not None
    assert np.isclose(np.median(np.diff(hours)), 1.0)
    assert np.isclose(hours[-1] - hours[0], 71.0)


def test_a_date_only_column_does_not_satisfy_the_datetime_parse():
    """Otherwise it short-circuits the date-plus-clock pairing above."""
    assert M._parse_datetimes([f"{1 + i:02d}/03/2018" for i in range(30)]) is None
    assert M._parse_datetimes([f"0{1 + i}/03/2018 0{i}:30:00" for i in range(8)]) is not None


def test_an_unreadable_time_axis_is_rejected_not_integrated(tmp_path):
    """A misread time axis yields a confident wrong answer, so it must not pass.

    The interval check is the only thing standing between a column read as the
    wrong quantity and an exposure figure computed from it.
    """
    assert M._MIN_INTERVAL_H < 1.0 / 60 * 2 < M._MAX_INTERVAL_H
    assert not (M._MIN_INTERVAL_H <= 0.0 <= M._MAX_INTERVAL_H)
    assert not (M._MIN_INTERVAL_H <= 6.0 <= M._MAX_INTERVAL_H)


def test_exposure_is_the_time_above_the_limit():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 10.0, 10.0, 0.0])
    cum = M.hours_above(t, y, 5.0)
    # Crossing halfway up, a full hour above, then crossing halfway down.
    assert np.isclose(cum[-1], 0.5 + 1.0 + 0.5)


def test_the_trailing_window_never_exceeds_its_own_width():
    t = np.linspace(0.0, 100.0, 1001)
    cum = M.hours_above(t, np.full_like(t, 20.0), 4.44)
    assert M.max_trailing_window(t, cum, 24.0) <= 24.0 + 1e-9


def test_the_food_node_lags_the_air_it_is_driven_by():
    t = np.arange(0.0, 48.0, 0.1)
    air = np.where(t < 24.0, 0.0, 20.0)
    prof = M.Profile("p", "X", t, air, "C", None, 0)
    core = M.food_from_air(prof, tau_h=4.65)
    at_step = int(np.searchsorted(t, 24.0))
    assert core[at_step] < air[at_step]
    assert core[-1] < air[-1]
    # One time constant after the step the core has covered about 1 - 1/e of it.
    one_tau = int(np.searchsorted(t, 24.0 + 4.65))
    assert 0.55 < core[one_tau] / 20.0 < 0.70
