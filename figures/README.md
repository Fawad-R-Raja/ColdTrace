# Figures

Each script reads only the pinned results in `../results/` and writes its PNG
beside itself, so a figure can be regenerated without re-running the
simulations. Run them from the repository root:

```bash
python3 figures/fig_dichotomy.py
python3 figures/fig_measured.py
python3 figures/fig_reserve.py
```

| Script | Figure | Reads |
|---|---|---|
| `fig_dichotomy.py` | Worst-case exposure against actuator occupancy, by observer start and ledger | `results/paper_numbers.json` |
| `fig_measured.py` | Logged household refrigerators against the sampled population | `results/paper_numbers.json`, `results/measured_per_appliance.json` |
| `fig_reserve.py` | The reserve's prediction at the first intervention against the exposure that followed | `results/paper_numbers.json` |

`style.py` holds the shared settings: boxed axes, legends inside the frame, and
the serif face the manuscript is set in. Where that face is not installed the
list falls through to another serif and the figure still builds.

The remaining figures in the manuscript were produced before this directory was
added and are not regenerated here.
