"""Unified publication visual style for all manuscript and SI figures."""
import matplotlib.pyplot as plt

THICKNESS_COLORS = {
    25: "#2B6CB0",   # deep steel blue
    50: "#D1495B",   # muted crimson / coral
    100: "#2A9D8F",  # sage teal
    150: "#7B4B94",  # royal plum
}

MEDIUM_COLORS = {
    "Ethanol": "#D1495B",
    "IPA": "#2B6CB0",
    "Water": "#2A9D8F",
    "AIR": "#334155",
    "Glycerol": "#7B4B94",
}

TIME_COLORS = {
    3: "#2B6CB0",
    6: "#D9822B",
    9: "#D1495B",
}

INK_DARK = "#1E293B"
INK_MUTED = "#475569"
GRID_LIGHT = "#E8EDF2"
BAR_BLISTER_FC = "#CBD5E1"
BAR_BLISTER_EC = "#475569"
BAR_PEEL_FC = "#F1F5F9"
BAR_PEEL_EC = "#64748B"
AIR_BAND_COLOR = "#CBD5E1"

def apply_unified_rc():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.edgecolor": INK_DARK,
        "axes.labelcolor": INK_DARK,
        "xtick.color": INK_DARK,
        "ytick.color": INK_DARK,
        "text.color": INK_DARK,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

def style_open_axes(ax, ygrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="in", top=False, right=False, length=3.5, width=0.8, pad=4)
    if ygrid:
        ax.grid(axis="y", color=GRID_LIGHT, lw=0.7, zorder=0)
