"""Parameters for the plant, controller, simulation, attacks and defences.
All values are loaded from a JSON config; missing keys keep their defaults.
Times are hours of the day (values above 24 are the next day)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class PlantParams:
    T_room: float = 22.0        # kitchen temperature, degC
    UA: float = 1.8             # cabinet heat-loss coefficient, W/K
    C_air: float = 10e3         # air + walls + shelves, J/K
    h_af: float = 5.0           # air-food heat transfer, W/K
    C_food: float = 5 * 4186.0  # food thermal mass, J/K
    Q_comp: float = 80.0        # compressor cooling, W
    Q_heat: float = 60.0        # defrost heat into cabinet, W
    Q_door: float = 200.0       # heat in while door open, W
    T_init_air: float = 3.0
    T_init_food: float = 3.0


@dataclass
class ControllerParams:
    setpoint: float = 3.0
    hysteresis: float = 1.0
    defrost_windows: List[Tuple[float, float]] = field(
        default_factory=lambda: [(26.0, 26.0 + 20 / 60)])
    door_openings: List[float] = field(default_factory=lambda: [18.5, 19.5, 31.5])
    door_duration_min: float = 2.0


@dataclass
class SimParams:
    start_h: float = 18.0
    duration_h: float = 24.0
    dt_s: float = 10.0
    food_limit_C: float = 4.44  # 40 F
    check_time_h: float = 32.0  # 08:00 next day


@dataclass
class AttackSpec:
    name: str
    start_h: float = 22.0
    end_h: float = 30.0
    setpoint: Optional[float] = None
    compressor_off: bool = False
    heater_on: bool = False


@dataclass
class DefenceSpec:
    name: str
    kind: str = "none"            # none, B1, B2 or B3
    trigger_C: float = 8.0        # B1
    hold_min: float = 45.0        # B1
    release_C: float = 5.0        # B1, B3
    sp_min: float = 1.0           # B2
    sp_max: float = 8.0           # B2
    comp_off_margin_C: float = 2.0  # B2
    defrost_min_gap_h: float = 6.0  # B2
    defrost_max_min: float = 30.0   # B2
    envelope_C: float = 10.0      # B3
    cusum_k_C: float = 1.5        # D1/D2: slack above the reference, degC
    cusum_h: float = 2.0          # D1/D2: alarm threshold on the statistic, degC h
    cusum_reference: str = "commanded"  # D1 "commanded" or D2 "baseline"
    cusum_act: bool = False       # D1/D2: enter safe mode on alarm
    cusum_latch: bool = True      # D1/D2: stay in safe mode once entered
    budget_h: float = 2.0         # guardian: total exposure allowed, hours
    hold_frac: float = 0.5        # guardian: refuse warming commands at this share of budget
    margin_C: float = 0.5         # guardian: safety margin on the estimate, degC
    tau_warm_h: float = 4.65      # guardian: observer time constant, hours
    tau_cool_h: float = 4.65      # guardian: time constant assumed when costing a re-chill
    food_limit_C: float = 4.44    # guardian: the limit it budgets against


@dataclass
class Config:
    plant: PlantParams = field(default_factory=PlantParams)
    controller: ControllerParams = field(default_factory=ControllerParams)
    sim: SimParams = field(default_factory=SimParams)
    attacks: List[AttackSpec] = field(default_factory=list)
    defences: List[DefenceSpec] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text())
    ctrl = dict(raw.get("controller", {}))
    if "defrost_windows" in ctrl:  # JSON lists -> tuples
        ctrl["defrost_windows"] = [tuple(w) for w in ctrl["defrost_windows"]]
    return Config(
        plant=PlantParams(**raw.get("plant", {})),
        controller=ControllerParams(**ctrl),
        sim=SimParams(**raw.get("sim", {})),
        attacks=[AttackSpec(**a) for a in raw.get("attacks", [])],
        defences=[DefenceSpec(**d) for d in raw.get("defences", [])],
    )
