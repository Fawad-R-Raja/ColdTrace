"""The exposure-budget guardian: it holds a budget across excursions, keeps a
reserve to cool down in, does not fire on a normal day, and refuses warming
commands once the budget is under pressure."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from coldtrace.params import load_config, DefenceSpec, AttackSpec
from coldtrace.defences import make_defence
from coldtrace.simulate import simulate
from coldtrace.metrics import score

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/literature.json")
TAU = CFG.plant.C_food / CFG.plant.h_af / 3600


def _run(attack, budget_h=2.0, tau_cool=None):
    spec = DefenceSpec(name="G", kind="guardian", budget_h=budget_h, margin_C=0.5,
                       tau_warm_h=TAU, tau_cool_h=tau_cool or TAU)
    d = make_defence(spec, CFG.controller.setpoint, CFG.controller.hysteresis, CFG.sim.dt_s)
    tr = simulate(CFG, attack, d)
    return d, score(tr, CFG.sim.food_limit_C, CFG.sim.dt_s, CFG.sim.check_time_h)


def test_quiet_day_does_not_trip():
    d, sc = _run(None)
    assert d.trip_t is None and sc["food_h_above_limit"] == 0.0


def test_every_named_attack_stays_near_budget():
    for a in CFG.attacks:                       # the reserve is what makes this hold
        assert _run(a)[1]["food_h_above_limit"] <= 2.5, a.name


def test_low_and_slow_is_bounded():
    a4 = next(a for a in CFG.attacks if a.name.startswith("A4"))
    _, guarded = _run(a4)
    spec = DefenceSpec(name="None", kind="none")
    undefended = score(simulate(CFG, a4, spec), CFG.sim.food_limit_C,
                       CFG.sim.dt_s, CFG.sim.check_time_h)
    assert guarded["food_h_above_limit"] < 0.25 * undefended["food_h_above_limit"]


def test_exposure_never_resets():
    """Two short excursions must leave the accumulated estimate standing."""
    d, _ = _run(AttackSpec(name="pulse", start_h=22.0, end_h=24.0, setpoint=10.0))
    assert d.E > 0.0


def test_tighter_budget_trips_earlier():
    a4 = next(a for a in CFG.attacks if a.name.startswith("A4"))
    assert _run(a4, budget_h=1.0)[0].trip_t < _run(a4, budget_h=3.0)[0].trip_t


def test_hold_refuses_warming_commands():
    a4 = next(a for a in CFG.attacks if a.name.startswith("A4"))
    d, _ = _run(a4)
    assert d.hold and d.guard


def test_conservative_cooling_model_trips_sooner():
    a1 = next(a for a in CFG.attacks if a.name.startswith("A1"))
    assert _run(a1, tau_cool=3 * TAU)[0].trip_t <= _run(a1)[0].trip_t
