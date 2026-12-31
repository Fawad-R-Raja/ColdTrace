"""CUSUM anomaly detectors as defences, D1 and D2.
D1 compares cabinet air with the commanded setpoint; D2 with the owner's habitual
setpoint. Each raises one alarm and, if act_on_alarm, enters a safe mode."""
from __future__ import annotations

from .defences import Actuation, Defence
from .params import DefenceSpec


class Cusum(Defence):
    """One-sided CUSUM on (T_air - reference - slack), accumulated in degC h.

    reference "commanded": tracks the setpoint actually in force, so a plant that
    obeys an attacker's legal setpoint looks healthy.
    reference "baseline": tracks the owner's habitual setpoint, so any sustained
    warming accumulates, whoever commanded it."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.S = 0.0            # CUSUM statistic, degC h
        self.S_max = 0.0
        self.alarm_t = None
        self.safe = False
        self._sp_eff = self.sp

    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        self._sp_eff = self.sp if cmds.setpoint is None else cmds.setpoint
        return cmds

    def _reference(self) -> float:
        return self._sp_eff if self.spec.cusum_reference == "commanded" else self.sp

    def override(self, t_h, T_air, act):
        r = T_air - self._reference() - self.spec.cusum_k_C
        self.S = max(0.0, self.S + r * self.dt / 3600)
        self.S_max = max(self.S_max, self.S)
        if self.alarm_t is None and self.S > self.spec.cusum_h:
            self.alarm_t = t_h
            self.interventions.append(t_h)
            self.safe = self.spec.cusum_act
        if self.safe:  # same safe mode as B1/B3: cool hard, heater off
            act = Actuation(compressor=T_air > self.sp - self.hyst, heater=False)
            if self.spec.cusum_latch is False and T_air < self.spec.release_C:
                self.safe = False
        return act


class Composite(Defence):
    """Several defences in series: filters in order, then overrides in order."""

    def __init__(self, parts):
        self.parts = list(parts)
        self.interventions = []

    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        for p in self.parts:
            cmds = p.filter(t_h, T_air, cmds, last_defrost_end_h)
        return cmds

    def override(self, t_h, T_air, act):
        for p in self.parts:
            act = p.override(t_h, T_air, act)
        self.interventions = [t for p in self.parts for t in p.interventions]
        return act
