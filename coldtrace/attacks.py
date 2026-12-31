"""Attacker model: remote commands sent during the attack window."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .params import AttackSpec


@dataclass
class Commands:
    setpoint: Optional[float] = None
    compressor_off: bool = False
    heater_on: bool = False


class Attack:
    def __init__(self, spec: Optional[AttackSpec]):
        self.spec = spec

    def commands(self, t_h: float, T_air: Optional[float] = None) -> Commands:
        s = self.spec
        if s is None or not (s.start_h <= t_h < s.end_h):  # outside window: no commands
            return Commands()
        return Commands(setpoint=s.setpoint, compressor_off=s.compressor_off,
                        heater_on=s.heater_on)


class RepeatedAttack(Attack):
    """The same commands issued on several consecutive nights."""

    def __init__(self, spec: AttackSpec, nights: int = 3, period_h: float = 24.0):
        super().__init__(spec)
        self.windows = [(spec.start_h + i * period_h, spec.end_h + i * period_h)
                        for i in range(nights)]

    def commands(self, t_h: float, T_air: Optional[float] = None) -> Commands:
        s = self.spec
        if not any(a <= t_h < b for a, b in self.windows):
            return Commands()
        return Commands(setpoint=s.setpoint, compressor_off=s.compressor_off,
                        heater_on=s.heater_on)


class BudgetAwareAttack(Attack):
    """An adversary that knows the guardian's policy and paces exposure beneath it.

    It reads the cabinet air sensor, since remote command authority implies
    telemetry access in this threat model, and runs its own copy of the guardian's
    observer and budget arithmetic. At each step it commands the warmest setpoint
    whose predicted committed exposure stays below ``aim`` times the budget, so the
    guardian is never given cause to take the actuators. It cannot do better than
    its own copy of the estimate, so a conservative observer bounds the adversary
    as well as the plant.
    """

    def __init__(self, spec, dspec, sp_normal: float, hyst: float, dt_s: float,
                 warm_sp: float = 12.0, aim: float = 0.95):
        super().__init__(spec)
        self.d = dspec
        self.sp_normal, self.hyst, self.dt = sp_normal, hyst, dt_s
        self.warm_sp, self.aim = warm_sp, aim
        self.T_hat = None
        self.E = 0.0

    def _cool_cost_h(self) -> float:
        d = self.d
        T_cold = self.sp_normal - self.hyst
        if self.T_hat is None or self.T_hat <= d.food_limit_C:
            return 0.0
        if d.food_limit_C <= T_cold:
            return float("inf")
        return d.tau_cool_h * math.log((self.T_hat - T_cold) / (d.food_limit_C - T_cold))

    def commands(self, t_h: float, T_air: Optional[float] = None) -> Commands:
        s = self.spec
        if T_air is not None:                   # mirror the guardian's observer
            if self.T_hat is None:
                self.T_hat = T_air
            self.T_hat += (T_air - self.T_hat) * self.dt / (self.d.tau_warm_h * 3600)
            if self.T_hat + self.d.margin_C > self.d.food_limit_C:
                self.E += self.dt / 3600
        if s is None or not (s.start_h <= t_h < s.end_h):
            return Commands()
        committed = self.E + self._cool_cost_h()
        # back off below the hold threshold, so command authority is never withdrawn
        ceiling = self.d.budget_h * self.d.hold_frac * self.aim
        if committed >= ceiling:
            return Commands(setpoint=self.sp_normal)
        return Commands(setpoint=self.warm_sp)
