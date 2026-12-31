"""Baseline defences B1, B2, B3 (paper Algorithms 2 and 3).
Each defence has two hooks: filter (check commands) and override (take over actuators).
Defences see only commands and air temperature, never food temperature."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .attacks import Commands
from .params import DefenceSpec


@dataclass
class Actuation:
    compressor: bool
    heater: bool
    heater_scheduled: bool = False   # the controller's own defrost, not a remote command


class Defence:
    def __init__(self, spec: DefenceSpec, setpoint_normal: float, hysteresis: float, dt_s: float):
        self.spec = spec
        self.sp = setpoint_normal
        self.hyst = hysteresis
        self.dt = dt_s
        self.interventions: List[float] = []

    def filter(self, t_h: float, T_air: float, cmds: Commands, last_defrost_end_h: float) -> Commands:
        return cmds

    def override(self, t_h: float, T_air: float, act: Actuation) -> Actuation:
        return act


class NoDefence(Defence):
    pass


class _SafeMode(Defence):
    """Shared by B1 and B3: cool hard, heater off, release below release_C."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.safe = False

    def _enter(self, t_h):
        self.safe = True
        self.interventions.append(t_h)

    def _apply(self, T_air: float, act: Actuation) -> Actuation:
        if self.safe:
            act = Actuation(compressor=T_air > self.sp - self.hyst, heater=False)
            if T_air < self.spec.release_C:  # hand control back
                self.safe = False
                self._on_release()
        return act

    def _on_release(self):
        pass


class ExcursionTimer(_SafeMode):
    """B1: trip after air stays above trigger_C for hold_min; the clock resets."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.above_s = 0.0

    def override(self, t_h, T_air, act):
        self.above_s = self.above_s + self.dt if T_air > self.spec.trigger_C else 0.0
        if not self.safe and self.above_s > self.spec.hold_min * 60:
            self._enter(t_h)
        return self._apply(T_air, act)

    def _on_release(self):
        self.above_s = 0.0


class Envelope(_SafeMode):
    """B3: trip whenever air exceeds envelope_C."""

    def override(self, t_h, T_air, act):
        if not self.safe and T_air > self.spec.envelope_C:
            self._enter(t_h)
        return self._apply(T_air, act)


class CommandInvariants(Defence):
    """B2: stateless checks on each remote command."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.heat_start_h = None  # None: idle; -1: heater command refused

    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        s = self.spec
        sp = cmds.setpoint
        if sp is not None and not (s.sp_min <= sp <= s.sp_max):  # out-of-range setpoint
            sp = None
        sp_eff = self.sp if sp is None else sp
        comp_off = cmds.compressor_off and not (T_air > sp_eff + s.comp_off_margin_C)  # refuse when warm
        heat = cmds.heater_on
        if heat:  # defrost gap and length limits
            if self.heat_start_h is None:
                gap_ok = (t_h - last_defrost_end_h) >= s.defrost_min_gap_h
                self.heat_start_h = t_h if gap_ok else -1
            if self.heat_start_h == -1 or (t_h - self.heat_start_h) * 60 > s.defrost_max_min:
                heat = False
        else:
            self.heat_start_h = None
        return Commands(setpoint=sp, compressor_off=comp_off, heater_on=heat)



class Composite(Defence):
    """Two defences in series: both filter commands, both may take the actuators.

    Section 10.1 sweeps B1 and B2 alone and in combination; this is the
    combination. Commands pass through each filter in turn, and the actuator state is
    whatever survives both overrides, so either may intervene.
    """

    def __init__(self, parts):
        first = parts[0]
        super().__init__(first.spec, first.sp, first.hyst, first.dt)
        self.parts = list(parts)

    def filter(self, t_h, T_air, cmds, last_defrost_end_h):
        for d in self.parts:
            cmds = d.filter(t_h, T_air, cmds, last_defrost_end_h)
        return cmds

    def override(self, t_h, T_air, act):
        for d in self.parts:
            act = d.override(t_h, T_air, act)
        self.interventions = sorted({t for d in self.parts for t in d.interventions})
        return act

def make_defence(spec: DefenceSpec, setpoint_normal: float, hysteresis: float, dt_s: float) -> Defence:
    from .detectors import Cusum
    from .guardian import Guardian
    kinds = {"none": NoDefence, "B1": ExcursionTimer, "B2": CommandInvariants,
             "B3": Envelope, "cusum": Cusum, "guardian": Guardian}
    if spec.kind not in kinds:
        raise ValueError(f"unknown defence kind {spec.kind!r}; known: {sorted(kinds)}")
    return kinds[spec.kind](spec, setpoint_normal, hysteresis, dt_s)
