"""The CUSUM detectors: a commanded-setpoint reference cannot see a legal setpoint,
an owner-setpoint reference can, and a composite chains filter then override."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from coldtrace.params import load_config, DefenceSpec
from coldtrace.defences import make_defence
from coldtrace.detectors import Composite
from coldtrace.simulate import simulate
from coldtrace.metrics import score

CFG = load_config(pathlib.Path(__file__).resolve().parents[1] / "configs/literature.json")
A4 = next(a for a in CFG.attacks if a.name.startswith("A4"))
A1 = next(a for a in CFG.attacks if a.name.startswith("A1"))


def _run(attack, **kw):
    spec = DefenceSpec(name="D", kind="cusum", cusum_k_C=1.5, cusum_h=8.13, **kw)
    d = make_defence(spec, CFG.controller.setpoint, CFG.controller.hysteresis, CFG.sim.dt_s)
    tr = simulate(CFG, attack, d)
    return d, score(tr, CFG.sim.food_limit_C, CFG.sim.dt_s, CFG.sim.check_time_h)


def test_commanded_reference_blind_to_legal_setpoint():
    d, _ = _run(A4, cusum_reference="commanded")  # plant tracks the attacker's setpoint
    assert d.alarm_t is None


def test_owner_reference_sees_it():
    d, _ = _run(A4, cusum_reference="baseline")
    assert d.alarm_t is not None and d.alarm_t < 30.0  # alarms before 06:00


def test_both_references_see_a_forced_defrost():
    for ref in ("commanded", "baseline"):
        assert _run(A1, cusum_reference=ref)[0].alarm_t is not None


def test_response_cuts_exposure():
    _, open_loop = _run(A4, cusum_reference="baseline", cusum_act=False)
    _, closed = _run(A4, cusum_reference="baseline", cusum_act=True)
    assert closed["food_h_above_limit"] < open_loop["food_h_above_limit"]


def test_composite_applies_both_hooks():
    mk = lambda s: make_defence(s, CFG.controller.setpoint, CFG.controller.hysteresis, CFG.sim.dt_s)
    b2 = mk(DefenceSpec(name="B2", kind="B2", sp_max=5.0))
    b1 = mk(DefenceSpec(name="B1", kind="B1", trigger_C=8.0))
    both = simulate(CFG, A4, Composite([b2, b1]))
    alone = simulate(CFG, A4, mk(DefenceSpec(name="B1", kind="B1", trigger_C=8.0)))
    s = lambda t: score(t, CFG.sim.food_limit_C, CFG.sim.dt_s, CFG.sim.check_time_h)
    assert s(both)["food_h_above_limit"] < s(alone)["food_h_above_limit"]
