"""The exposure-budget guardian.

Paper: Section 10, Bounding Cumulative Exposure.

Three properties the baselines lack: it remembers exposure across excursions and
never resets it; it estimates the food temperature it cannot measure, from the air
sensor alone; and it acts on that estimate rather than on the command path, so it
is indifferent to which legitimate command caused the warming.

Trip rule: take control while there is still budget left to cool down in. The
guardian holds back a reserve equal to the exposure that re-chilling from the
current estimated food temperature would itself cost, so the budget bounds total
exposure and not just exposure up to the alarm."""
from __future__ import annotations

import math

from .attacks import Commands
from .defences import Actuation, Defence


class Guardian(Defence):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.T_hat = None      # observer estimate of food core, degC
        self.E = 0.0           # accrued exposure estimate, hours above the limit
        self.guard = False     # latched: cooling hard
        self.hold = False      # refusing warming commands
        self.trip_t = None
        self.log = []          # (t_h, T_hat, E, R) at every step, for error analysis
        self.trip_E = None     # accrued exposure estimate at the guard trip
        self.trip_R = None     # reserve predicted at the guard trip

    # --- observer and budget ------------------------------------------------
    def _cool_cost_h(self) -> float:
        """Hours the food would stay above the limit if we cooled hard from now."""
        s = self.spec
        T_cold = self.sp - self.hyst           # air under hard cooling
        if self.T_hat is None or self.T_hat <= s.food_limit_C:
            return 0.0
        if s.food_limit_C <= T_cold:           # cooling cannot reach the limit
            return float("inf")
        return s.tau_cool_h * math.log((self.T_hat - T_cold) / (s.food_limit_C - T_cold))

    def _update(self, T_air: float) -> None:
        s = self.spec
        if self.T_hat is None:
            self.T_hat = T_air
        self.T_hat += (T_air - self.T_hat) * self.dt / (s.tau_warm_h * 3600)
        if self.T_hat + s.margin_C > s.food_limit_C:
            self.E += self.dt / 3600           # never reset

    # --- hooks --------------------------------------------------------------
    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        if not (self.hold or self.guard):
            return cmds
        sp = cmds.setpoint                      # refuse anything that warms the cabinet
        if sp is not None and sp > self.sp:
            sp = None
        return Commands(setpoint=sp, compressor_off=False, heater_on=False)

    def override(self, t_h, T_air, act):
        self._update(T_air)
        R = self._cool_cost_h()
        committed = self.E + R
        self.log.append((t_h, self.T_hat, self.E, R))
        if not self.hold and committed >= self.spec.budget_h * self.spec.hold_frac:
            self.hold = True                    # stop accepting warming commands
        if not self.guard and committed >= self.spec.budget_h:
            self.guard = True                   # take the actuators
            self.trip_t = t_h
            self.trip_E, self.trip_R = self.E, R
            self.interventions.append(t_h)
        if self.guard:                          # latched: no hand-back
            act = Actuation(compressor=T_air > self.sp - self.hyst, heater=False)
        return act
