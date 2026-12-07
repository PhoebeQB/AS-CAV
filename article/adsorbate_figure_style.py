"""Typography, panel headings and colour scales for the adsorbate spectra and maps."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

INK = "#263846"
ORIGINAL, CORRECTED, MEASURED = "#42444A", "#BA4034", "#244687"
GROUND, BRIGHT, CONTROL = "#22767A", "#AD4839", "#666972"
TEAL_SCALE = ["#FCF8EC", "#DCEBE3", "#AAD3CA", "#69AAA9", "#397480", "#214C59"]
WARM_SCALE = ["#FCF8EC", "#F1DED1", "#DCB0A0", "#C47965", "#AD4839", "#73362F"]
DIVERGING = ["#244687", "#719CB9", "#C7DDE0", "#FBF9F2", "#EDC7B7", "#CE8974", "#AD4839"]


def apply_style():
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9.5, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "mathtext.fontset": "dejavusans", "mathtext.default": "it",
        "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.fontsize": 7.5,
        "lines.linewidth": 1.35, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.formatter.useoffset": False, "savefig.facecolor": "white",
    })


def panel_heading(fig, x, y, letter, title):
    """Place letters and titles on the same baseline at fixed physical separation."""
    fig.text(x - 13 / (72 * fig.get_figwidth()), y, letter, fontsize=11,
             fontweight="bold", va="baseline", ha="left", color=INK)
    fig.text(x, y, title, fontsize=9.5, fontweight="bold",
             va="baseline", ha="left", color=INK)


def continuous_scale(name, stops):
    return LinearSegmentedColormap.from_list(name, stops, N=257)
