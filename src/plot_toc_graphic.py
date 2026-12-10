"""Plot Langmuir TOC Graphic (exact 3.25 x 1.75 in)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, PathPatch
from matplotlib.path import Path as MplPath

from package_paths import FIGURES


@matplotlib.rc_context()
def main(fig_dir: Path = FIGURES) -> None:
    matplotlib.rcdefaults()
    fig_dir.mkdir(parents=True, exist_ok=True)
    INK, MUTED = "#1E293B", "#475569"
    GLASS_FC, GLASS_EC = "#E2E8F0", "#64748B"
    PDMS_COL = "#2B6CB0"
    ALC_COL, WA_COL, GLY_COL, AIR_BAND = "#D1495B", "#2A9D8F", "#7B4B94", "#CBD5E1"

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(3.25, 1.75), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3.25)
    ax.set_ylim(0, 1.75)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.025, 0.025), 3.20, 1.70, boxstyle="round,pad=0.0,rounding_size=0.06",
                                facecolor="#FAFCFF", edgecolor="#E2E8F0", linewidth=0.75, zorder=0))

    ax.text(0.54, 1.59, "Liquid-Assisted Transfer", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
    ax.text(1.56, 1.59, "Loading Geometry", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
    ax.text(2.60, 1.59, "Apparent Adhesion", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)

    for vx in [1.06, 2.02]:
        ax.plot([vx, vx], [0.14, 1.48], color="#E2E8F0", lw=0.7, zorder=1)

    y0 = 1.05
    ax.add_patch(Rectangle((0.12, y0), 0.84, 0.14, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.65, zorder=2))
    ax.add_patch(Rectangle((0.12, y0 + 0.14), 0.84, 0.085, facecolor="#BAE6FD", edgecolor="#0284C7", lw=0.45, alpha=0.85, zorder=3))
    ax.add_patch(Rectangle((0.12, y0 + 0.225), 0.84, 0.055, facecolor=PDMS_COL, edgecolor="#1E40AF", lw=0.45, zorder=4))
    ax.text(0.54, y0 + 0.07, "Glass", ha="center", va="center", fontsize=5.3, color=MUTED, zorder=5)
    ax.text(0.54, y0 + 0.183, "Liquid", ha="center", va="center", fontsize=4.8, color="#0369A1", fontweight="bold", zorder=5)
    ax.text(0.54, y0 + 0.34, "PDMS film", ha="center", va="center", fontsize=5.4, color=PDMS_COL, fontweight="bold")

    ax.annotate("", xy=(0.32, 0.67), xytext=(0.45, 0.99), arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=WA_COL, lw=0.9))
    ax.annotate("", xy=(0.76, 0.67), xytext=(0.63, 0.99), arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=GLY_COL, lw=0.9))
    ax.text(0.24, 0.84, "Drain /\nevap.", ha="center", va="center", fontsize=4.7, color=WA_COL, linespacing=1.05)
    ax.text(0.84, 0.84, "Retained\nlayer", ha="center", va="center", fontsize=4.7, color=GLY_COL, linespacing=1.05)

    yb = 0.36
    ax.add_patch(Rectangle((0.11, yb), 0.39, 0.12, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.55, zorder=2))
    ax.add_patch(Rectangle((0.11, yb + 0.12), 0.39, 0.05, facecolor=PDMS_COL, edgecolor="#1E40AF", lw=0.4, zorder=4))
    for ex in [0.21, 0.305, 0.40]:
        ax.annotate("", xy=(ex, yb + 0.295), xytext=(ex, yb + 0.18), arrowprops=dict(arrowstyle="-|>,head_length=0.18,head_width=0.10", color=WA_COL, lw=0.65, alpha=0.85))
    ax.text(0.305, yb - 0.095, "Stabilized", ha="center", va="center", fontsize=5.2, fontweight="bold", color=INK)
    ax.text(0.305, yb - 0.195, "EtOH · IPA · H$_2$O", ha="center", va="center", fontsize=4.4, color=MUTED)

    ax.add_patch(Rectangle((0.57, yb), 0.39, 0.12, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.55, zorder=2))
    ax.add_patch(Rectangle((0.57, yb + 0.12), 0.39, 0.055, facecolor="#DDD6FE", edgecolor=GLY_COL, lw=0.45, zorder=3))
    ax.add_patch(Rectangle((0.57, yb + 0.175), 0.39, 0.05, facecolor=PDMS_COL, edgecolor="#1E40AF", lw=0.4, zorder=4))
    ax.text(0.765, yb - 0.095, "Lubricated", ha="center", va="center", fontsize=5.2, fontweight="bold", color=GLY_COL)
    ax.text(0.765, yb - 0.195, "Glycerol", ha="center", va="center", fontsize=4.4, color=MUTED)

    yp = 0.94
    ax.add_patch(Rectangle((1.16, yp), 0.78, 0.10, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.6, zorder=2))
    peel_verts = [(1.42, yp + 0.39), (1.42, yp + 0.19), (1.42, yp + 0.115), (1.52, yp + 0.115), (1.93, yp + 0.115)]
    peel_codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO]
    ax.add_patch(PathPatch(MplPath(peel_verts, peel_codes), facecolor="none", edgecolor=PDMS_COL, lw=2.0, capstyle="round", zorder=4))
    ax.plot([1.32, 1.32, 1.42], [yp + 0.115, yp + 0.215, yp + 0.215], color=MUTED, lw=0.5, zorder=3)
    ax.text(1.26, yp + 0.17, r"90$^\circ$", ha="center", va="center", fontsize=4.6, color=MUTED)
    ax.annotate("", xy=(1.42, yp + 0.54), xytext=(1.42, yp + 0.40), arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14", color=ALC_COL, lw=1.15))
    ax.text(1.48, yp + 0.49, r"$P$", ha="left", va="center", fontsize=5.6, color=ALC_COL, fontweight="bold")
    ax.text(1.73, yp + 0.34, r"90$^\circ$ Peeling", ha="center", va="center", fontsize=5.4, fontweight="bold", color=INK)
    ax.text(1.73, yp + 0.22, r"$\Gamma_P = \bar{P}/b$", ha="center", va="center", fontsize=4.9, color=MUTED)
    ax.plot([1.14, 1.94], [0.80, 0.80], color="#CBD5E1", lw=0.7, ls="--")

    yg = 0.555
    h_gl = 0.080
    xc = 1.55
    a_rad = 0.335
    half_hole = 0.022
    r_rod = 0.0085
    y_film = yg - 0.008
    y_tip = 0.340

    ax.add_patch(Rectangle((1.14, yg), (xc - half_hole) - 1.14, h_gl, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((xc + half_hole, yg), 1.96 - (xc + half_hole), h_gl, facecolor=GLASS_FC, edgecolor=GLASS_EC, lw=0.6, zorder=2))

    # Exact axisymmetric heavy-membrane profile: dw/dr ~ -r^(-1/3) => w(r) ~ 1 - (r/a)^(2/3) (matching Fig. 1c,f)
    p_exp = 2.0 / 3.0
    theta_wrap = np.deg2rad(66.0)
    r0 = r_rod * np.sin(theta_wrap)
    y_c = y_tip + r_rod
    y_wrap = y_c - r_rod * np.cos(theta_wrap)
    denom = 1.0 - (r0 / a_rad) ** p_exp

    r_right = np.geomspace(r0, a_rad, 80)
    y_right = y_film - (y_film - y_wrap) * (1.0 - (r_right / a_rad) ** p_exp) / denom
    r_left = -r_right[::-1]
    y_left = y_right[::-1]
    phi_cap = np.linspace(-theta_wrap, theta_wrap, 25)
    x_cap = xc + r_rod * np.sin(phi_cap)
    y_cap = y_c - r_rod * np.cos(phi_cap)

    tent_x = np.concatenate([[xc - a_rad], xc + r_left, x_cap, xc + r_right, [xc + a_rad]])
    tent_y = np.concatenate([[yg], y_left, y_cap, y_right, [yg]])
    ax.add_patch(Polygon(np.column_stack([tent_x, tent_y]), closed=True, facecolor="#E8F1FD", edgecolor="none", alpha=0.88, zorder=1))

    mem_x = np.concatenate([[1.145], xc + r_left, x_cap, xc + r_right, [1.955]])
    mem_y = np.concatenate([[y_film], y_left, y_cap, y_right, [y_film]])
    ax.plot(mem_x, mem_y, color=PDMS_COL, lw=1.65, solid_capstyle="round", solid_joinstyle="round", zorder=6)

    # Slender hemispherical-tip loading rod descending through the central hole (matching Fig. 1c,f)
    ax.add_patch(Rectangle((xc - r_rod, y_c), 2 * r_rod, 0.725 - y_c, facecolor="#94A3B8", edgecolor=INK, lw=0.45, zorder=4))
    ax.add_patch(Circle((xc, y_c), r_rod, facecolor="#94A3B8", edgecolor=INK, lw=0.45, zorder=5))

    ax.annotate("", xy=(xc - 0.058, 0.648), xytext=(xc - 0.058, 0.782), arrowprops=dict(arrowstyle="-|>,head_length=0.21,head_width=0.12", color=ALC_COL, lw=1.1))
    ax.text(xc - 0.088, 0.720, r"$F$", ha="right", va="center", fontsize=5.6, color=ALC_COL, fontweight="bold")
    ax.plot([xc + a_rad, xc + a_rad], [y_film - 0.008, yg + h_gl + 0.058], color=MUTED, lw=0.55, ls=":")
    ax.annotate("", xy=(xc + a_rad - 0.010, yg + h_gl + 0.032), xytext=(xc + r_rod + 0.012, yg + h_gl + 0.032),
                arrowprops=dict(arrowstyle="<->,head_length=0.15,head_width=0.09", color=INK, lw=0.65))
    ax.text(xc + 0.5 * (a_rad + r_rod), yg + h_gl + 0.050, r"$a$", ha="center", va="bottom", fontsize=5.2, color=INK)
    ax.text(xc, 0.215, "Axisymmetric Blister", ha="center", va="center", fontsize=5.4, fontweight="bold", color=INK)
    ax.text(xc, 0.105, r"$\Gamma_B \propto K_B^2/S$  (Mode II $\uparrow$)", ha="center", va="center", fontsize=4.7, color=MUTED)

    axp = fig.add_axes([0.698, 0.21, 0.278, 0.625], facecolor="none")
    axp.spines["top"].set_visible(False)
    axp.spines["right"].set_visible(False)
    axp.spines["left"].set_linewidth(0.75)
    axp.spines["bottom"].set_linewidth(0.75)
    axp.set_xlim(2.45, 9.75)
    axp.set_ylim(0.0, 2.25)
    axp.set_xticks([3, 6, 9])
    axp.set_yticks([0, 1, 2])
    axp.tick_params(direction="in", length=2.2, width=0.65, labelsize=5.2, pad=1.8)
    axp.set_xlabel("Conditioning time (h)", fontsize=5.3, labelpad=1.8, color=INK)
    axp.set_ylabel(r"$\Gamma$ (J/m$^2$)", fontsize=5.3, labelpad=1.5, color=INK)
    axp.axhspan(1.32, 1.45, color=AIR_BAND, alpha=0.55, lw=0, zorder=0)
    axp.text(2.70, 1.385, "AIR", fontsize=4.6, color=MUTED, va="center", ha="left", fontweight="bold")

    # Coordinates illustrate the trends in the graphical abstract.
    t = np.array([3.0, 6.0, 9.0])
    g_alc = np.array([0.985, 1.620, 1.655])
    g_wa = np.array([0.275, 0.615, 1.695])
    g_gly = np.array([0.110, 0.092, 0.142])
    axp.plot([3.0, 6.0, 8.80], g_alc, "-o", color=ALC_COL, lw=1.35, ms=2.9, mfc="white", mew=0.95, zorder=4)
    axp.errorbar([6.0], [0.615], yerr=[[0.38], [0.50]], fmt="none", ecolor=WA_COL, elinewidth=0.9, capsize=2.0, capthick=0.75, alpha=0.75, zorder=3)
    axp.plot([3.0, 6.0, 9.20], g_wa, "-s", color=WA_COL, lw=1.35, ms=2.85, mfc="white", mew=0.95, zorder=5)
    axp.plot(t, g_gly, "-^", color=GLY_COL, lw=1.35, ms=3.0, mfc="white", mew=0.95, zorder=4)
    axp.text(5.85, 1.94, "EtOH / IPA", fontsize=5.0, fontweight="bold", color=ALC_COL, ha="center")
    axp.text(8.15, 0.80, "Water", fontsize=5.0, fontweight="bold", color=WA_COL, ha="center")
    axp.text(8.0, 0.27, "Glycerol", fontsize=4.9, fontweight="bold", color=GLY_COL, ha="center")

    fig.savefig(fig_dir / "TOC_graphic.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "TOC_graphic.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
