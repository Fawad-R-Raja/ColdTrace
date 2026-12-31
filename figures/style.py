"""Shared plotting settings for the figures in this repository.

Boxed axes, legends inside the frame, no annotation text over the data.

The manuscript sets its text in Palatino, so the figures use TeX Gyre Pagella,
which is metric-compatible with it, and the serif maths to match. Where that
face is absent the list falls through to whatever serif is installed, and the
figure still builds.
"""

PLAIN = {
    "font.family": "serif",
    "font.serif": ["TeX Gyre Pagella", "Palatino", "Palatino Linotype",
                   "URW Palladio L", "P052", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Pagella",
    "mathtext.it": "TeX Gyre Pagella:italic",
    "mathtext.bf": "TeX Gyre Pagella:bold",
    "mathtext.cal": "TeX Gyre Pagella:italic",
    "mathtext.sf": "TeX Gyre Pagella",
    "mathtext.tt": "DejaVu Sans Mono",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.titlelocation": "left",
    "axes.titleweight": "normal",
    "axes.grid": False,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 120,
}

MARGIN_LATCH = "#6E6E6E"
MARGIN_WINDOW = "#1A1A1A"
SOUND_LATCH = "#1B4F9C"
SOUND_WINDOW = "#4FA3D1"
OVER = "#B23A48"
GREY = "#555555"
