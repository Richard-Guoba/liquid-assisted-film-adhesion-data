"""Plot Figure 4: Apparent adhesion across all 398 tests (5 media x 3 times x 4 thicknesses x 2 methods)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from package_paths import ROOT, FIGURES, PROCESSED
from unified_style import (
    THICKNESS_COLORS, INK_DARK, INK_MUTED,
    BAR_BLISTER_FC, BAR_BLISTER_EC, BAR_PEEL_FC, BAR_PEEL_EC, AIR_BAND_COLOR,
    apply_unified_rc, style_open_axes,
)


def main(root: Path = ROOT, proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    apply_unified_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = fig_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc / "adhesion_records_398.csv")
    summary = pd.read_csv(proc / "adhesion_summary_30.csv", float_precision="round_trip").set_index(["method", "liquid", "time_h"])
    selection = json.loads((root / "config/figure_selection.json").read_text(encoding="utf-8"))
    inset_frames = selection["figure4"]["panel_d"]["images"]

    air_b = df[(df["liquid"] == "AIR") & (df["method"] == "blister")]["gamma_J_m2"].to_numpy(dtype=float)
    air_p = df[(df["liquid"] == "AIR") & (df["method"] == "peeling")]["gamma_J_m2"].to_numpy(dtype=float)
    air_lo, air_hi = float(air_p.mean()), float(air_b.mean())

    THICKNESS_OFFSETS = {25: -0.072, 50: -0.024, 100: 0.024, 150: 0.072}
    METHOD_X = {"blister": -0.19, "peeling": 0.19}
    BAR_WIDTH = 0.35
    PANELS = [
        ("a", "ETH", "Ethanol"),
        ("b", "IPA", "IPA"),
        ("c", "WA", "Water"),
        ("d", "GLY", "Glycerol"),
        ("e", "AIR", "AIR baseline"),
    ]
    TIME_X = {3: 0.0, 6: 1.0, 9: 2.0}

    fig, axes = plt.subplots(1, 5, figsize=(8.6, 3.60), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.070, right=0.992, bottom=0.195, top=0.795, wspace=0.088)

    point_exports = []
    for idx, (letter, code, title) in enumerate(PANELS):
        ax = axes[idx]
        style_open_axes(ax, ygrid=True)
        ax.set_xlim(-0.56, 2.56)
        ax.set_ylim(0, 3.05)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["3", "6", "9"])
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

        ax.axhspan(air_lo, air_hi, color=AIR_BAND_COLOR, alpha=0.28, lw=0, zorder=0)
        ax.text(-0.02, 1.045, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold")
        ax.text(0.52, 1.045, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=10.2, color=INK_DARK)

        for t in [3, 6, 9]:
            cx = TIME_X[t]
            sub_b = df[(df["liquid"] == code) & (df["time_h"] == t) & (df["method"] == "blister")]
            sub_p = df[(df["liquid"] == code) & (df["time_h"] == t) & (df["method"] == "peeling")]

            for m, sub, fc, ec in [
                ("blister", sub_b, BAR_BLISTER_FC, BAR_BLISTER_EC),
                ("peeling", sub_p, BAR_PEEL_FC, BAR_PEEL_EC),
            ]:
                group = summary.loc[(m, code, t)]
                mu, sd = group["mean_gamma_J_m2"], group["sd_gamma_J_m2"]
                bx = cx + METHOD_X[m]
                ax.bar(bx, mu, width=BAR_WIDTH, color=fc, edgecolor=ec, linewidth=0.8, alpha=0.85, zorder=2)
                ax.errorbar(bx, mu, yerr=sd, fmt="none", ecolor=INK_DARK, elinewidth=0.95, capsize=2.3, capthick=0.9, zorder=4)
                for h in [25, 50, 100, 150]:
                    sub_h = sub[sub["thickness_um"] == h].sort_values("gamma_J_m2")
                    if sub_h.empty:
                        continue
                    n_h = len(sub_h)
                    jit = [0.0] if n_h == 1 else np.linspace(-min(0.022, 0.011 * (n_h - 1)), min(0.022, 0.011 * (n_h - 1)), n_h)
                    xs = [bx + THICKNESS_OFFSETS[h] + j for j in jit]
                    ax.scatter(xs, sub_h["gamma_J_m2"], s=16.5, color=THICKNESS_COLORS[h], edgecolors="white", linewidths=0.42, alpha=0.92, zorder=5)
                    for xp, rec_row in zip(xs, sub_h.itertuples()):
                        point_exports.append(dict(
                            id=rec_row.id, method=m, liquid=code, liquid_name=title,
                            time_h=t, thickness_um=h, plot_x=float(xp), gamma_J_m2=float(rec_row.gamma_J_m2),
                        ))

            ax.text(cx, -0.11, f"{len(sub_b)}/{len(sub_p)}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.0, color=INK_MUTED)

        if code == "GLY":
            ax.text(0.50, 0.94, r"$\Gamma_{B,\mathrm{eff}}$ (radial sliding)", transform=ax.transAxes, ha="center", va="top", fontsize=7.9, color=INK_MUTED)
            in1 = ax.inset_axes([0.045, 0.505, 0.44, 0.355])
            in2 = ax.inset_axes([0.515, 0.505, 0.44, 0.355])
            for inax, frame in zip((in1, in2), inset_frames, strict=True):
                with Image.open(root / frame["image_file"]) as image:
                    im = np.array(image)
                lbl = f"{frame['time_s']:g} s"
                inax.imshow(im, origin="upper")
                inax.set(xticks=[], yticks=[])
                for sp in inax.spines.values():
                    sp.set_linewidth(0.8)
                    sp.set_edgecolor(INK_MUTED)
                inax.text(0.5, 0.05, lbl, transform=inax.transAxes, ha="center", va="bottom",
                          color="white", fontsize=7.8, bbox=dict(facecolor="#0F172A", alpha=0.55, edgecolor="none", pad=1.0))
            ax.text(0.50, 0.478, r"150 $\mu$m, 9 h", transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color=INK_DARK)

    axes[0].set_ylabel(r"Apparent adhesion, $\Gamma$ (J/m$^2$)", labelpad=5)
    fig.text(0.53, 0.022, "Conditioning time (h)", ha="center", va="bottom", fontsize=10.2)

    thick_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=5.6,
               markerfacecolor=THICKNESS_COLORS[h], markeredgecolor="white", markeredgewidth=0.45, label=rf"{h} $\mu$m")
        for h in [25, 50, 100, 150]
    ]
    bar_handles = [
        Patch(facecolor=BAR_BLISTER_FC, edgecolor=BAR_BLISTER_EC, linewidth=0.8, label=r"Blister ($\Gamma_B$, mean $\pm$ SD)"),
        Patch(facecolor=BAR_PEEL_FC, edgecolor=BAR_PEEL_EC, linewidth=0.8, label=r"Peeling ($\Gamma_P$, mean $\pm$ SD)"),
        Patch(facecolor=AIR_BAND_COLOR, alpha=0.35, edgecolor="none", label="AIR mean range"),
    ]
    fig.legend(handles=thick_handles + bar_handles, loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=7, frameon=False, fontsize=8.3, handletextpad=0.38, columnspacing=0.85)

    pd.DataFrame(point_exports).to_csv(data_dir / "Fig4_plot_points.csv", index=False, float_format="%.17g")
    fig.savefig(fig_dir / "Fig4_all_adhesion.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "Fig4_all_adhesion.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
