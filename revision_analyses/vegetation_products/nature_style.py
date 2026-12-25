"""Shared figure style: Nature artwork conventions and the colours used in the manuscript figures."""
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM                     # Nature single- and double-column widths
INK, INK2 = "#000000", "#4d4d4d"
C_TREE, C_SHRUB, C_GRASS, C_NON = "#81BF3B", "#E4B460", "#FFFF73", "#f0f0f0"     # manuscript class colours
GRADE = {"A": "#87B367", "B": "#90C5BF", "C": "#E0D961", "D": "#EC8590"}        # manuscript HOLC colours
C_OURS, C_NLCD, C_WC = "#343434", "#EC8590", "#90C5BF"
C_LINE = "#D62728"
SEQ_G = LinearSegmentedColormap.from_list("seq_green", ["#ffffff", "#e3f1d2", "#b5d98a", "#81BF3B", "#4C7300", "#263d00"])
SEQ_T = LinearSegmentedColormap.from_list("seq_teal", ["#f2f8f7", "#cfe6e3", "#90C5BF", "#4f9a92", "#236b64", "#0d3f3a"])
EDGE = dict(edgecolor=INK2, linewidth=0.3)
HALO = [pe.Stroke(linewidth=2.0, foreground=INK2), pe.Normal()]

have = {f.name for f in fm.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans") if f in have)
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "legend.title_fontsize": 6,
    "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.labelpad": 2.5,
    "legend.frameon": False, "legend.handlelength": 1.3, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "figure.dpi": 150, "savefig.dpi": 450,
    "figure.constrained_layout.use": True, "mathtext.default": "regular",
})


def tag(ax, letter, title="", off=0):
    """Bold lowercase panel letter (8 pt) with an optional plain 7-pt panel title beside it."""
    kw = dict(xycoords="axes fraction", textcoords="offset points", ha="left", va="bottom")
    ax.annotate(letter, (0, 1), xytext=(off, 4), fontsize=8, fontweight="bold", **kw)
    if title:
        ax.annotate(title, (0, 1), xytext=(off + 10, 4.4), fontsize=7, **kw)


def frame(ax, lw=0.4):
    """Image panel: no ticks, thin full frame."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(lw)


def scalebar(ax, length_px, label, x0, y0, fontsize=6):
    ax.set_autoscale_on(False)
    halo = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]
    ax.plot([x0, x0 + length_px], [y0, y0], color="black", lw=1.2, solid_capstyle="butt", path_effects=halo)
    ax.annotate(label, (x0 + length_px / 2, y0), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                fontsize=fontsize, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
