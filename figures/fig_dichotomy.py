"""The enforcement dichotomy: worst-case exposure against actuator occupancy.

Reads results/paper_numbers.json and writes figures/fig_dichotomy.png.
Run from the repository root:  python3 figures/fig_dichotomy.py
"""

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from style import (PLAIN, MARGIN_LATCH, MARGIN_WINDOW, SOUND_LATCH,
                   SOUND_WINDOW, GREY)

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUDGET_H = 2.0

CONFIGS = [
    ("repeat", "latching", "margin, latching", MARGIN_LATCH),
    ("repeat", "windowed", "margin, windowed", MARGIN_WINDOW),
    ("repeat_sound_init", "latching", "sound, latching", SOUND_LATCH),
    ("repeat_sound_init", "windowed", "sound, windowed", SOUND_WINDOW),
]


def load():
    pn = json.loads((ROOT / "results/paper_numbers.json").read_text())
    rows = []
    for key, ledger, label, colour in CONFIGS:
        r = pn[key]
        rows.append({
            "label": label, "colour": colour, "ledger": ledger,
            "single": r[f"{ledger} | A1 forced defrost | single"],
            "triple": r[f"{ledger} | A1 forced defrost | x3 nights"]})
    return rows


def main():
    rows = load()
    with plt.rc_context(PLAIN):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")

        # --- (a) where each configuration sits, and where repetition moves it
        for r in rows:
            s, t = r["single"], r["triple"]
            xs, ys = s["guard_state_fraction_median"], s["worst_h"]
            xt, yt = t["guard_state_fraction_median"], t["worst_h"]
            if (xs, ys) != (xt, yt):
                ax.annotate("", xy=(xt, yt), xytext=(xs, ys),
                            arrowprops=dict(arrowstyle="-|>", color=r["colour"],
                                            linewidth=1.1, shrinkA=6, shrinkB=6,
                                            alpha=0.85))
            # Where repetition changes nothing the markers coincide, so the
            # square goes down first and the circle stays visible on top.
            ax.scatter(xt, yt, marker="s", s=58, zorder=3, linewidth=1.4,
                       facecolor="none", edgecolor=r["colour"])
            ax.scatter(xs, ys, marker="o", s=58, zorder=4, linewidth=1.4,
                       facecolor=r["colour"], edgecolor=r["colour"])

        ax.axhline(BUDGET_H, color=GREY, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.6, 60)
        ax.set_xlim(0.05, 1.12)
        ax.set_yticks([1, 2, 5, 10, 20])
        ax.set_yticklabels(["1", "2", "5", "10", "20"])
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Median share of the horizon with the actuators held")
        ax.set_ylabel("Worst exposure in any 24 h window (h)")
        ax.set_title("(a) Exposure against the cost of bounding it")

        # Circle, square and the dashed budget line are explained in the caption,
        # so the legend carries only what colour encodes.
        handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=5.5,
                              markerfacecolor=c, markeredgecolor=c, label=lab)
                   for _, _, lab, c in CONFIGS]
        leg = ax.legend(handles=handles, loc="upper left", frameon=True,
                        framealpha=1.0, edgecolor="#CCCCCC", fancybox=False,
                        fontsize=6.8, handletextpad=0.5, borderpad=0.4,
                        labelspacing=0.3, borderaxespad=0.5)
        leg.set_zorder(5)

        # --- (b) appliances over budget, by configuration
        labels = [lab.replace(", ", "\n") for _, _, lab, _ in CONFIGS]
        singles = [r["single"]["over_budget"] for r in rows]
        triples = [r["triple"]["over_budget"] for r in rows]
        colours = [r["colour"] for r in rows]
        x = np.arange(len(labels))
        w = 0.34
        for xi, (a, b, c) in enumerate(zip(singles, triples, colours)):
            bx.bar(xi - w / 2, a, w, color=c, edgecolor=c, linewidth=0.8)
            bx.bar(xi + w / 2, b, w, color="none", edgecolor=c, linewidth=1.1,
                   hatch="///")
            for off, v in ((-w / 2, a), (w / 2, b)):
                # A zero count needs a visible stub, or the empty slot reads as missing.
                if v == 0:
                    bx.plot([xi + off - w / 2, xi + off + w / 2], [0.3, 0.3],
                            color=c, linewidth=2.0, solid_capstyle="butt")
                bx.text(xi + off, v + 1.5, str(v), ha="center", fontsize=6.6, color=GREY)
        bx.set_xticks(x)
        bx.set_xticklabels(labels, fontsize=6.6)
        bx.set_ylim(0, 56)
        bx.set_ylabel("Appliances over budget (of 131)")
        bx.set_title("(b) What repetition costs each ledger")
        bars = [
            plt.Rectangle((0, 0), 1, 1, facecolor=GREY, edgecolor=GREY,
                          label="single attack"),
            plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=GREY,
                          hatch="///", label="repeated, 3 nights"),
        ]
        bx.legend(handles=bars, loc="upper left", frameon=True, framealpha=1.0,
                  edgecolor="#CCCCCC", fancybox=False, fontsize=7,
                  handlelength=1.4, handletextpad=0.5, borderpad=0.4,
                  labelspacing=0.3, borderaxespad=0.4)

        out = ROOT / "figures/fig_dichotomy.png"
        fig.savefig(out)
        _check(fig, [ax, bx])
        plt.close(fig)
    print(f"wrote {out}")


def _check(fig, axes):
    """Refuse to ship a panel whose legend or labels sit over the data."""
    fig.canvas.draw()
    bad = []
    for i, a in enumerate(axes):
        leg = a.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent()
        for coll in a.collections:
            for x, y in coll.get_offsets():
                px, py = a.transData.transform((x, y))
                if lb.x0 <= px <= lb.x1 and lb.y0 <= py <= lb.y1:
                    bad.append(f"panel {i}: legend covers a marker at ({x:.3f}, {y:.3f})")
        for patch in a.patches:
            pb = patch.get_window_extent()
            if lb.overlaps(pb) and patch.get_height() > 0:
                bad.append(f"panel {i}: legend overlaps a bar of height {patch.get_height():g}")
        for t in a.texts:
            if lb.overlaps(t.get_window_extent()):
                bad.append(f"panel {i}: legend overlaps the text {t.get_text()!r}")
    if bad:
        raise SystemExit("layout check failed:\n  " + "\n  ".join(sorted(set(bad))))
    print("layout check passed: no legend over data")


if __name__ == "__main__":
    main()
