"""Harm metrics on food core temperature: hours and degree-hours above the limit."""
from __future__ import annotations

import numpy as np

from .simulate import Trace


def score(tr: Trace, food_limit_C: float, dt_s: float, check_time_h: float) -> dict:
    over = tr.T_food > food_limit_C
    i_check = int(np.argmin(np.abs(tr.t_h - check_time_h)))
    return {
        "peak_air_C": round(float(tr.T_air.max()), 1),
        "peak_food_C": round(float(tr.T_food.max()), 1),
        "food_h_above_limit": round(float(over.sum() * dt_s / 3600), 2),
        "food_degh_above_limit": round(float(np.clip(tr.T_food - food_limit_C, 0, None).sum() * dt_s / 3600), 1),
        "food_at_check_C": round(float(tr.T_food[i_check]), 1),
        "interventions": len(tr.interventions),
    }


def cumulative_exposure_h(tr: Trace, food_limit_C: float, dt_s: float) -> np.ndarray:
    return np.cumsum(tr.T_food > food_limit_C) * dt_s / 3600  # running total, never resets


def mean_kinetic_temperature(T_C, delta_H: float = 83144.0, R: float = 8.314) -> float:
    """Arrhenius-weighted cumulative thermal challenge (ICH Q1A(R2), USP <1079.2>).
    Has no threshold: every degree of warming counts. Default delta_H is the ICH value."""
    T = np.asarray(T_C, dtype=float) + 273.15
    return delta_H / R / (-np.log(np.mean(np.exp(-delta_H / (R * T))))) - 273.15


def degradation_rate_ratio(mkt_a_C: float, mkt_b_C: float,
                           delta_H: float = 83144.0, R: float = 8.314) -> float:
    """How many times faster Arrhenius degradation runs at mkt_a than at mkt_b."""
    return float(np.exp(-delta_H / R * (1 / (mkt_a_C + 273.15) - 1 / (mkt_b_C + 273.15))))
