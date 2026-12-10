"""Plot Figure 3: Blister response, bottom-view frames, and sqrt(S) scaling collapse."""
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

from package_paths import ROOT, FIGURES, PROCESSED
from unified_style import THICKNESS_COLORS, INK_DARK, INK_MUTED, apply_unified_rc, style_open_axes


def main(root: Path = ROOT, proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    apply_unified_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = fig_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    selection = json.loads((root / "config/figure_selection.json").read_text(encoding="utf-8"))["figure3"]
    rec_df = pd.read_csv(proc / "adhesion_records_398.csv").set_index("id")
    mod_sum = pd.read_csv(proc / "modulus_summary.csv").set_index("thickness_um")
    s_map = {int(h): float(r["S_N_per_m"]) for h, r in mod_sum.iterrows()}

    radius = pd.read_csv(data_dir / "Fig3_representative_radius.csv", float_precision="round_trip")
    rep_id = selection["representative_blister_id"]
    rep = rec_df.loc[rep_id]
    raw = pd.read_csv(root / "data/blister" / f"{rep_id}.csv", nrows=int(rec_df.loc[rep_id, "analysis_rows"]))

    fig = plt.figure(figsize=(7.4, 6.15), facecolor="white")
    axf = fig.add_axes([0.088, 0.745, 0.325, 0.200])
    axa = fig.add_axes([0.088, 0.455, 0.325, 0.200])
    axm = fig.add_axes([0.565, 0.455, 0.415, 0.490])

    for ax, letter in [(axf, "a"), (axa, "b"), (axm, "d")]:
        style_open_axes(ax, ygrid=True)
        ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(-26, 5), textcoords="offset points", fontsize=11.5, fontweight="bold", va="bottom")

    fit_x = np.array([float(rep["fit_start_mm"]), float(rep["fit_end_mm"])])
    axf.plot(raw["displacement_mm"], raw["force_N"], color=THICKNESS_COLORS[100], lw=0.85, label=r"Measured (100 $\mu$m)")
    axf.plot(fit_x, float(rep["k_N_per_mm"]) * fit_x + float(rep["intercept_N"]), color=INK_DARK, ls=(0, (2.25, 1.5)), lw=1.9, label="Linear fit")
    axf.set(xlim=(0, 10.5), ylim=(-0.025, 0.86), xlabel=r"$\delta$ (mm)", ylabel=r"$F$ (N)", xticks=[0, 5, 10], yticks=[0, 0.4, 0.8])
    axf.legend(loc="upper left", title=r"IPA · 100 $\mu$m · 9 h", fontsize=8.2, title_fontsize=8.8, frameon=False, handlelength=2.0, handletextpad=0.5, labelspacing=0.22)

    valid = radius[radius["radius_mm"].gt(0)]
    used = valid[valid["used_in_fit"]]
    outside = valid[~valid["used_in_fit"]]
    slope, intercept = np.polyfit(used["machine_displacement_mm"], used["radius_mm"], 1)
    xf = np.array([used["machine_displacement_mm"].min(), used["machine_displacement_mm"].max()])
    axa.plot(xf, slope * xf + intercept, color=INK_DARK, ls=(0, (2.25, 1.5)), lw=1.9, label="Linear fit")
    axa.scatter(used["machine_displacement_mm"], used["radius_mm"], c=THICKNESS_COLORS[100], edgecolors="white", linewidths=0.4, s=30, zorder=3)
    axa.scatter(outside["machine_displacement_mm"], outside["radius_mm"], facecolors="white", edgecolors=THICKNESS_COLORS[100], linewidths=1.0, s=28, label="Measured", zorder=3)
    axa.set(xlim=(0, 10.5), ylim=(-0.5, 17), xlabel=r"$\delta$ (mm)", ylabel=r"$a$ (mm)", xticks=[0, 5, 10], yticks=[0, 8, 16])
    axa.legend(loc="upper left", title=r"IPA · 100 $\mu$m · 9 h", fontsize=8.2, title_fontsize=8.8, frameon=False, handlelength=2.0, handletextpad=0.5, labelspacing=0.22)

    group_rows = rec_df.loc[selection["scaling_group_ids"]].sort_values("thickness_um")
    inset = axm.inset_axes([0.50, 0.12, 0.46, 0.27])
    style_open_axes(inset, ygrid=False)
    for rid, row in group_rows.iterrows():
        h = int(row["thickness_um"])
        s_val = s_map[h]
        d = pd.read_csv(root / "data/blister" / f"{rid}.csv", nrows=int(rec_df.loc[rid, "analysis_rows"]))
        d = d[d["displacement_mm"].between(float(row["fit_start_mm"]) - 1e-9, float(row["fit_end_mm"]) + 1e-9)]
        x = d["displacement_mm"].to_numpy(dtype=float)
        y = d["force_N"].to_numpy(dtype=float)
        slope, intercept = float(row["k_N_per_mm"]), float(row["intercept_N"])
        x0 = x.min()
        y0 = slope * x0 + intercept
        dx = x - x0
        dy = y - y0
        normalized = dy * 1000.0 / np.sqrt(s_val)
        col = THICKNESS_COLORS[h]
        axm.plot(dx, normalized, color=col, lw=0.85, alpha=0.88)
        axm.plot([0, dx.max()], [0, slope * 1000.0 * dx.max() / np.sqrt(s_val)], color=INK_DARK, ls=(0, (2.25, 1.5)), lw=1.85)
        inset.plot(dx, dy, color=col, lw=0.85, alpha=0.90)
        inset.plot([0, dx.max()], [0, slope * dx.max()], color=INK_DARK, ls=(0, (3.0, 2.0)), lw=1.4)

    axm.set(xlim=(-0.15, 10.15), ylim=(-35, 60), xlabel=r"$\Delta\delta$ (mm)", ylabel=r"$\Delta F/\sqrt{S}$ ($\sqrt{\mathrm{N}\,\mu\mathrm{m}}$)", xticks=[0, 5, 10], yticks=[-20, 0, 20, 40, 60])
    inset.set(xlim=(0, 9.8), ylim=(-0.025, 1.03), xlabel=r"$\Delta\delta$ (mm)", ylabel=r"$\Delta F$ (N)", xticks=[0, 4, 8], yticks=[0, 0.5, 1])
    inset.tick_params(labelsize=8.2, length=2.5, pad=2)
    inset.xaxis.label.set_size(8.8)
    inset.yaxis.label.set_size(8.8)
    inset.xaxis.labelpad = 2
    inset.yaxis.labelpad = 2
    inset.xaxis.label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.0})

    handles = [Line2D([], [], color=THICKNESS_COLORS[int(h)], lw=1.6, label=rf"{int(h)} $\mu$m") for h in group_rows["thickness_um"]]
    handles.append(Line2D([], [], color=INK_DARK, ls=(0, (2.25, 1.5)), lw=1.85, label="Linear fits"))
    axm.legend(handles=handles, loc="upper left", title="IPA · 9 h", fontsize=8.3, title_fontsize=9.0, frameon=False, bbox_to_anchor=(0.01, 0.99), handlelength=2.1, labelspacing=0.32, handletextpad=0.55)

    frames = selection["panel_c"]["images"]
    gap, total_w = 0.030, 0.892
    frame_w = (total_w - 2 * gap) / 3.0
    frame_h = frame_w * fig.get_figwidth() / fig.get_figheight()
    y0 = 0.055
    fig.text(0.052, y0 + frame_h + 0.006, "(c)", fontsize=11.5, fontweight="bold", ha="left", va="bottom")
    for i, frame in enumerate(frames):
        t_lbl = f"{frame['time_s']:.2f} s"
        with Image.open(root / frame["image_file"]) as image:
            im = np.array(image)
        ax = fig.add_axes([0.088 + i * (frame_w + gap), y0, frame_w, frame_h])
        ax.imshow(im, origin="upper")
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)
            sp.set_edgecolor(INK_MUTED)
        ax.text(0.5, -0.045, t_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=9.2, color=INK_DARK)
        if i == 0:
            ax.annotate("Debond front", xy=(0.41, 0.62), xycoords="axes fraction", xytext=(0.12, 0.87), textcoords="axes fraction",
                        color="white", fontsize=8.4, fontweight="bold",
                        bbox=dict(facecolor="#0F172A", alpha=0.60, edgecolor="none", pad=1.5),
                        arrowprops=dict(arrowstyle="->", color="#ff4444", lw=1.5))
        if i == 2:
            ax.annotate("", xy=(0.91, 0.50), xycoords="axes fraction", xytext=(0.50, 0.50), textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="<->", color="#ffdd00", lw=1.6))
            ax.text(0.705, 0.54, "$a$", transform=ax.transAxes, ha="center", va="bottom",
                    color="#ffdd00", fontsize=11, fontweight="bold",
                    bbox=dict(facecolor="#0F172A", alpha=0.55, edgecolor="none", pad=1.0))

    fig.savefig(fig_dir / "Fig3_blister_scaling.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "Fig3_blister_scaling.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
