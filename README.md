# ColdTrace

A small simulator for studying cyber-attacks on connected refrigerators, and
defences against them, scored on what actually matters: how long the **food**
spends above the food-safety limit of 40 °F (4.4 °C).

It accompanies the paper *Stealthy Spoilage: Cumulative-Harm Attacks on
Connected Refrigeration*.

> Two configurations are included. `configs/literature.json` is the one the
> paper uses, grounded in published measurements and guidance;
> `configs/default.json` holds illustrative values and is used by the
> regression tests. `PARAMETERS.md` gives the source, or says "assumed", for
> every value. `REPRODUCING.md` maps each result in the paper to the stage that
> produces it.

## What it models

- **Plant:** a two-node thermal model of one fridge compartment: cabinet air
  `T_a` (measured by the fridge) and food core `T_f` (not measured).
- **Controller:** thermostat with hysteresis, scheduled defrost, door openings.
- **Attacker:** remote commands (setpoint, compressor off, heater on) sent
  during a time window, with the owner's authority.
- **Defences:** B1 excursion timer, B2 command invariants, B3 temperature
  envelope. They see only commands and air temperature.
- **Metrics:** hours and degree-hours of food above 40 °F, mean kinetic temperature
  (the Arrhenius-weighted cumulative measure used for pharmaceuticals), peak temperatures,
  food temperature at 08:00, number of interventions.

## Install and run

```bash
pip install -e .            # or just: pip install numpy
python -m coldtrace configs/default.json -o results/grid.csv
```

This runs every attack against every defence (5 scenarios × 4 defences) and
writes the results table. On a laptop it takes a few seconds.

Run the tests, which pin the simulator's output on the illustrative
configuration and check the guardian's properties:

```bash
pip install pytest
python -m pytest -q
```

To regenerate the paper's numbers, see `REPRODUCING.md`. To redraw the
figures from those numbers, see `figures/README.md`.

## Use from Python

```python
from coldtrace import load_config, simulate, score, cumulative_exposure_h

cfg = load_config("configs/default.json")
a4 = next(a for a in cfg.attacks if a.name.startswith("A4"))
b1 = next(d for d in cfg.defences if d.kind == "B1")
tr = simulate(cfg, a4, b1)
print(score(tr, cfg.sim.food_limit_C, cfg.sim.dt_s, cfg.sim.check_time_h))
```

`tr` holds the time series (`t_h`, `T_air`, `T_food`, `compressor`,
`heater`) for plotting.

## Running experiments

Change the JSON, not the code. Copy `configs/default.json`, edit it, and run
it. Useful things to vary:

| Section | Key | Example |
| --- | --- | --- |
| `plant` | `T_room`, `C_food`, `UA`, `Q_comp` | hotter kitchen, fuller fridge, worse insulation |
| `controller` | `setpoint`, `defrost_windows`, `door_openings` | different appliance behaviour |
| `attacks` | `setpoint`, `start_h`, `end_h` | longer, shorter or repeated attacks |
| `defences` | `trigger_C`, `hold_min`, `envelope_C` | tighter or looser defences |

## Sensitivity sweep

Sample many plausible fridges from the ranges in `configs/sweep.json` (Latin
hypercube, fixed seed) and run every attack against every defence on each:

```bash
python -m coldtrace.sweep configs/literature.json configs/sweep.json -n 400 -o results/sweep.csv
```

400 fridges (8,000 runs) take about 3 minutes. Each row of the CSV holds the
sampled parameters, the scenario, the defence and the scores.

## Adding a defence

Subclass `Defence` in `coldtrace/defences.py`, implement `filter` (check
commands) and/or `override` (take over the actuators), and register it in
`make_defence`. A defence must only use the cabinet air temperature and the
commands, never `T_food`.

## Layout

```
coldtrace/params.py         all parameters, loaded from JSON
coldtrace/attacks.py        attacker commands
coldtrace/defences.py       B1, B2, B3 and the Defence interface
coldtrace/detectors.py      CUSUM detectors D1, D2
coldtrace/guardian.py       the exposure-budget guardian
coldtrace/sound_guardian.py conservative reserve lookup and worst-corner table
coldtrace/simulate.py       one run (forward Euler)
coldtrace/metrics.py        food-exposure scores
coldtrace/experiment.py     attack × defence grid, CSV output
coldtrace/sweep.py          Latin hypercube over appliance parameters
coldtrace/reproduce.py      every number in the paper, by stage
configs/literature.json     the configuration the paper uses
results/                    output of a full run, for comparison
tests/                      regression and guardian-property tests
```

## Licence

MIT. See `LICENSE`.
