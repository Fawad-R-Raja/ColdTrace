"""Why a reserve indexed on the food core cannot cap cumulative exposure.

Panel (a) is computed here, since it is one appliance and a few seconds of
integration. Panel (b) reads results/trip_per_run.json, which the `trip` stage
writes, so the figure can be redrawn without re-simulating the population.
Run from the repository root:  python3 figures/fig_reserve.py
"""

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from style import PLAIN, GREY, OVER, SOUND_LATCH, MARGIN_WINDOW

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUDGET_H = 2.0


def panel_a(ax, theta):
    """Exposure committed from a fixed core, as the initial cabinet air varies."""
    from coldtrace.params import load_config
    from coldtrace.reproduce import _committed
    from coldtrace.sound_guardian import worst_door_duty

    cfg = load_config("configs/literature.json")
    P = cfg.plant
    p = {"C_air": P.C_air, "C_food": P.C_food, "UA": P.UA, "h_af": P.h_af,
         "Q_comp": P.Q_comp, "T_room": P.T_room}
    q_door = worst_door_duty(cfg) * P.Q_door

    airs = np.linspace(theta - 0.5, 40.0, 60)
    for core_off, colour, style in ((0.1, MARGIN_WINDOW, "-"),
                                    (0.5, SOUND_LATCH, "--"),
                                    (1.0, GREY, ":")):
        Tf0 = theta - core_off
        ys = [_committed(p, Tf0, float(a), BUDGET_H, cfg.controller.setpoint,
                         cfg.controller.hysteresis, theta, q_door) for a in airs]
        ax.plot(airs, ys, style, color=colour, linewidth=1.4,
                label=rf"core at $\theta_f - {core_off:g}$ K")
    ax.axhline(BUDGET_H, color=OVER, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
    ax.scatter([theta - 0.1], [0.0], marker="o", s=46, zorder=4,
               facecolor="none", edgecolor=OVER, linewidth=1.5)
    ax.set_xlim(theta - 1.5, 41)
    ax.set_ylim(-0.12, 2.3)
    ax.set_xlabel("Initial cabinet air (\u00b0C)")
    ax.set_ylabel("Exposure committed (h)")
    ax.set_title("(a) The reserve reads only the leftmost point")
    leg = ax.legend(loc="lower right", frameon=True, framealpha=1.0,
                    edgecolor="#CCCCCC", fancybox=False, fontsize=6.8,
                    handletextpad=0.6, borderpad=0.4, labelspacing=0.3,
                    borderaxespad=0.5)
    leg.set_zorder(5)


def panel_b(bx):
    """What the reserve predicted at the trip against what in fact followed."""
    rows = json.loads((ROOT / "results/trip_per_run.json").read_text())
    pred = np.array([r["predicted_h"] for r in rows])
    foll = np.array([r["followed_h"] for r in rows])
    breached = np.array([r["window_h"] > BUDGET_H for r in rows])

    bx.plot([0, 10], [0, 10], color=GREY, linewidth=1.0, linestyle=(0, (4, 2)),
            zorder=1)
    bx.scatter(pred[~breached], foll[~breached], s=22, zorder=3, linewidth=0.9,
               facecolor="none", edgecolor=MARGIN_WINDOW,
               label=f"within budget ({int((~breached).sum())})")
    bx.scatter(pred[breached], foll[breached], s=26, zorder=4, linewidth=0,
               color=OVER, label=f"over budget ({int(breached.sum())})")
    bx.set_xlim(-0.12, 2.25)
    bx.set_ylim(-0.4, 10.2)
    bx.set_xlabel("Reserve's prediction at the first intervention (h)")
    bx.set_ylabel("Exposure that followed (h)")
    bx.set_title("(b) The reserve is capped, the exposure is not")
    leg = bx.legend(loc="upper left", frameon=True, framealpha=1.0,
                    edgecolor="#CCCCCC", fancybox=False, fontsize=7,
                    handletextpad=0.5, borderpad=0.4, labelspacing=0.3,
                    borderaxespad=0.5)
    leg.set_zorder(5)
    above = int((foll > pred + 1e-9).sum())
    below = int((foll < pred - 1e-9).sum())
    print(f"  panel (b): {len(rows)} runs; {above} above the equality line, "
          f"{below} below it")
    print(f"  reserve prediction saturates at the budget on "
          f"{int((pred >= BUDGET_H - 1e-9).sum())} of {len(rows)} runs")
    return above, below, len(rows)


def main():
    from coldtrace.reproduce import THETA_US
    with plt.rc_context(PLAIN):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
        panel_a(ax, THETA_US)
        panel_b(bx)
        out = ROOT / "figures/fig_reserve.png"
        fig.savefig(out)
        plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
