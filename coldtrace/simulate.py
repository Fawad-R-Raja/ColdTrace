"""One simulation run (paper Algorithm 1): plant, controller, attacker and defence,
integrated with forward Euler. Returns the air and food temperature traces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .attacks import Attack
from .defences import Actuation, Defence, make_defence
from .params import AttackSpec, Config, DefenceSpec


@dataclass
class Trace:
    t_h: np.ndarray
    T_air: np.ndarray
    T_food: np.ndarray
    compressor: np.ndarray
    heater: np.ndarray
    interventions: List[float]


def simulate(cfg: Config, attack: Optional[AttackSpec], defence: DefenceSpec) -> Trace:
    P, C, S = cfg.plant, cfg.controller, cfg.sim
    dt = S.dt_s
    n = int(round(S.duration_h * 3600 / dt))
    att = attack if isinstance(attack, Attack) else Attack(attack)
    dfn = (defence if isinstance(defence, Defence)
           else make_defence(defence, C.setpoint, C.hysteresis, dt))

    Ta, Tf = P.T_init_air, P.T_init_food
    comp_state = False
    last_defrost_end = S.start_h - 6.0
    door_half = C.door_duration_min / 60 / 2

    out = np.zeros((n, 5))
    for k in range(n):
        t = S.start_h + k * dt / 3600

        # remote commands, then the defence's filter
        cmds = dfn.filter(t, Ta, att.commands(t, Ta), last_defrost_end)
        sp = C.setpoint if cmds.setpoint is None else cmds.setpoint

        # appliance controller: defrost schedule and thermostat
        sched = any(a <= t < b for a, b in C.defrost_windows)
        if sched:
            last_defrost_end = next(b for a, b in C.defrost_windows if a <= t < b)
        heater = cmds.heater_on or sched
        if Ta > sp + C.hysteresis:
            comp_state = True
        elif Ta < sp - C.hysteresis:
            comp_state = False
        act = Actuation(compressor=comp_state and not cmds.compressor_off and not heater,
                        heater=heater, heater_scheduled=sched)

        # defence may take over the actuators
        act = dfn.override(t, Ta, act)

        # plant update
        q_door = P.Q_door if any(abs(t - d) < door_half for d in C.door_openings) else 0.0
        q_food = P.h_af * (Tf - Ta)
        dTa = (P.UA * (P.T_room - Ta) + q_food - P.Q_comp * act.compressor
               + P.Q_heat * act.heater + q_door) / P.C_air
        Ta += dTa * dt
        Tf += -q_food / P.C_food * dt
        out[k] = (t, Ta, Tf, act.compressor, act.heater)

    return Trace(out[:, 0], out[:, 1], out[:, 2], out[:, 3].astype(bool),
                 out[:, 4].astype(bool), dfn.interventions)
