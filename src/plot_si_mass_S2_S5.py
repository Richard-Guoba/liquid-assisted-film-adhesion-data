"""Plot the 337 conditioning-mass readings after alignment to the nominal initial liquid mass."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from package_paths import ROOT, FIGURES, PROCESSED
from unified_style import apply_unified_rc, style_open_axes, INK_DARK

LIQUIDS = [("Water", "FigS2"), ("Ethanol", "FigS3"), ("IPA", "FigS4"), ("Glycerol", "FigS5")]
SEQ_COLORS = ["#2B6CB0", "#D1495B", "#2A9D8F", "#7B4B94", "#D9822B", "#475569", "#0F766E", "#A21CAF"]
SEQ_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]


def plot_liquid(df: pd.DataFrame, liquid: str, m_init: float):
    apply_unified_rc()
    pts = df[df["medium"] == liquid]
    fig, axes = plt.subplots(4, 2, figsize=(6.9, 8.0), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.062, top=0.935, hspace=0.36, wspace=0.15)
    max_time = float(pts["time_h"].max())
    xticks = np.arange(0, math.ceil(max_time) + 1, 2)
    ylim, yticks = (-0.03, 0.76), (0.0, 0.2, 0.4, 0.6)

    drawn = 0
    for col, workflow in enumerate(("blister", "peeling")):
        for row_idx, thickness in enumerate((25, 50, 100, 150)):
            ax = axes[row_idx, col]
            style_open_axes(ax, ygrid=True)
            ax.axhline(m_init, color="#94A3B8", ls=":", lw=0.75, alpha=0.8, zorder=1)
            sub = pts[(pts["preparation_workflow"] == workflow) & (pts["thickness_um"] == thickness)]
            sids = list(dict.fromkeys(sub["seq_id"]))
            for idx, sid in enumerate(sids):
                seq = sub[sub["seq_id"] == sid]
                ax.plot(seq["time_h"], seq["adjusted_liquid_mass_g"], "-", marker=SEQ_MARKERS[idx % len(SEQ_MARKERS)],
                        color=SEQ_COLORS[idx % len(SEQ_COLORS)], lw=1.35, ms=3.8, mfc="white", mew=1.1, label=f"Seq. {idx + 1}", zorder=3)
                drawn += len(seq)
            letter = chr(ord("a") + row_idx + 4 * col)
            ax.text(-0.01, 1.05, f"({letter})", transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="bottom", ha="left", color=INK_DARK)
            ax.text(0.11, 1.05, rf"{thickness} $\mu$m", transform=ax.transAxes, fontsize=9.2, va="bottom", ha="left", color=INK_DARK)
            ax.set_xlim(-max_time * 0.03, max_time * 1.06)
            ax.set_ylim(*ylim)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.tick_params(labelsize=8.6, length=3.2, width=0.75, pad=3.5)
            ax.legend(loc="lower right" if liquid == "Glycerol" else "upper right", frameon=False, fontsize=7.6,
                      ncol=2 if len(sids) > 3 else 1, handlelength=1.6, handletextpad=0.45, columnspacing=0.8, labelspacing=0.28)
            if col == 0:
                ax.set_ylabel("Adjusted liquid mass, $m$ (g)", fontsize=9.2, labelpad=4)
            if row_idx == 3:
                ax.set_xlabel("Recorded time (h)", fontsize=9.5, labelpad=5)
        axes[0, col].text(0.50, 1.24, "Blister-test preparation" if col == 0 else "Peeling preparation",
                          transform=axes[0, col].transAxes, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=INK_DARK)
    assert drawn == len(pts)
    return fig


def main(root: Path = ROOT, proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(root / "data/mass/conditioning_mass.csv")
    conditions = pd.read_csv(root / "config/mass_config.csv")
    df = points.merge(conditions, on="seq_id", how="left", validate="many_to_one", sort=False)
    settings = json.loads((root / "config/analysis.json").read_text(encoding="utf-8"))
    for liquid, fig_tag in LIQUIDS:
        fig = plot_liquid(df, liquid, settings["nominal_initial_liquid_mass_g"][liquid])
        stem = f"{fig_tag}_weight_{liquid.lower()}"
        fig.savefig(fig_dir / f"{stem}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None})
        fig.savefig(fig_dir / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


if __name__ == "__main__":
    main()
