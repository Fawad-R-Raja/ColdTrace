"""Logged household refrigerators against the sampled population.

Reads results/paper_numbers.json and results/measured_per_appliance.json and
writes figures/fig_measured.png.
Run from the repository root:  python3 figures/fig_measured.py
"""

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from style import PLAIN, GREY, OVER

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIMIT_C = 4.44
BIGLIA_C = 5.3

COUNTRY_COLOUR = {
    "France": "#1B4F9C",
    "Norway": "#4FA3D1",
    "Portugal": "#6E6E6E",
    "Romania": "#B23A48",
    "UK": "#1A1A1A",
}
MEASURED = "#1B4F9C"
SYNTHETIC = "#B23A48"


def main():
    pn = json.loads((ROOT / "results/paper_numbers.json").read_text())
    rows = json.loads((ROOT / "results/measured_per_appliance.json").read_text())
    meas = pn["measured"]
    fleet = pn["fleet"]

    rows = sorted(rows, key=lambda r: r["mean_air_C"])
    means = np.array([r["mean_air_C"] for r in rows])
    countries = [r["country"] for r in rows]

    with plt.rc_context(PLAIN):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")

        # --- (a) mean cabinet air, one household per column
        x = np.arange(len(rows))
        for c in sorted(set(countries)):
            sel = [i for i, k in enumerate(countries) if k == c]
            ax.vlines(x[sel], LIMIT_C, means[sel], color=COUNTRY_COLOUR[c],
                      linewidth=1.0, alpha=0.55, zorder=2)
            ax.scatter(x[sel], means[sel], s=16, zorder=3,
                       color=COUNTRY_COLOUR[c], label=c, linewidth=0)
        ax.axhline(LIMIT_C, color=GREY, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
        ax.axhline(BIGLIA_C, color=OVER, linewidth=1.0, linestyle=(0, (1, 1.6)), zorder=1)
        ax.set_xlim(-2, len(rows) + 1)
        ax.set_ylim(-3, 15.5)
        ax.set_xlabel("Household, ordered by mean cabinet air")
        ax.set_ylabel("Mean cabinet air (\u00b0C)")
        ax.set_title("(a) Logged household refrigerators")
        leg = ax.legend(loc="upper left", frameon=True, framealpha=1.0,
                        edgecolor="#CCCCCC", fancybox=False, fontsize=6.8,
                        handletextpad=0.4, borderpad=0.4, labelspacing=0.26,
                        borderaxespad=0.5, ncol=2, columnspacing=0.9,
                        markerscale=1.3)
        leg.set_zorder(5)

        # --- (b) breach share against the exposure limit
        m_lim, m_pct = [], []
        for k, v in sorted(meas["limit_sensitivity"].items(),
                           key=lambda kv: float(kv[0].rstrip("C"))):
            m_lim.append(float(k.rstrip("C")))
            m_pct.append(v["pct"])
        m_lo = [v["ci95_wilson_pct"][0] for _, v in
                sorted(meas["limit_sensitivity"].items(),
                       key=lambda kv: float(kv[0].rstrip("C")))]
        m_hi = [v["ci95_wilson_pct"][1] for _, v in
                sorted(meas["limit_sensitivity"].items(),
                       key=lambda kv: float(kv[0].rstrip("C")))]
        s_lim, s_pct = [], []
        for key, limit in (("4.44C_USDA", 4.44), ("5.00C_FSANZ", 5.0),
                           ("8.00C_England", 8.0)):
            s_lim.append(limit)
            s_pct.append(100 * fleet[key]["breach_2h_in_any_window"] / 400)

        bx.fill_between(m_lim, m_lo, m_hi, color=MEASURED, alpha=0.16, linewidth=0,
                        zorder=1)
        bx.plot(m_lim, m_pct, marker="o", markersize=4.5, color=MEASURED,
                linewidth=1.4, zorder=3, label=f"logged, n = {meas['appliances']}")
        bx.plot(s_lim, s_pct, marker="s", markersize=4.5, color=SYNTHETIC,
                linewidth=1.4, linestyle=(0, (4, 2)), zorder=3,
                label="sampled, n = 400")
        bx.set_xlim(4.1, 8.4)
        bx.set_ylim(0, 108)
        bx.set_xticks([4.44, 5, 6, 7, 8])
        bx.set_xticklabels(["4.44", "5", "6", "7", "8"])
        bx.set_xlabel("Exposure limit $\\theta_f$ (\u00b0C)")
        bx.set_ylabel("Exceeding the 2 h budget, unattacked (%)")
        bx.set_title("(b) The sampled population is the conservative end")
        leg2 = bx.legend(loc="lower left", frameon=True, framealpha=1.0,
                         edgecolor="#CCCCCC", fancybox=False, fontsize=7,
                         handletextpad=0.5, borderpad=0.4, labelspacing=0.3,
                         borderaxespad=0.5)
        leg2.set_zorder(5)

        out = ROOT / "figures/fig_measured.png"
        fig.savefig(out)
        _check(fig, [ax, bx])
        plt.close(fig)
    print(f"wrote {out}")


def _check(fig, axes):
    """Refuse to ship a panel whose legend sits over the data."""
    fig.canvas.draw()
    bad = []
    for i, a in enumerate(axes):
        leg = a.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent()
        for coll in a.collections:
            off = coll.get_offsets()
            if off is None or len(np.shape(off)) != 2:
                continue
            for px, py in a.transData.transform(off):
                if lb.x0 <= px <= lb.x1 and lb.y0 <= py <= lb.y1:
                    bad.append(f"panel {i}: legend covers a marker")
        for line in a.lines:
            pts = a.transData.transform(np.column_stack(line.get_data()))
            for px, py in pts:
                if lb.x0 <= px <= lb.x1 and lb.y0 <= py <= lb.y1:
                    bad.append(f"panel {i}: legend covers the series {line.get_label()!r}")
    if bad:
        raise SystemExit("layout check failed:\n  " + "\n  ".join(sorted(set(bad))))
    print("layout check passed: no legend over data")


if __name__ == "__main__":
    main()
