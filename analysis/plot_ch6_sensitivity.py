"""Plot Fig. 8: 3D rendezvous gain, parameter sensitivity, and per-slot runtime scaling."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SENS_PATH = ROOT / "output" / "evidence-frontier" / "ch6-sensitivity.json"
FIG_OUT = ROOT / "paper" / "figures" / "ch6-sensitivity-3d.pdf"

W = 7.16
# Match Fig. 6 typography and 4-panel plot-box geometry (~1.08 in axes height)
FS_TICK, FS_LAB, FS_TITLE, FS_LEG, FS_ANN = 7.8, 8.2, 8.5, 6.5, 6.6

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": FS_TICK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#1F2937",
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEG,
        "legend.frameon": True,
        "legend.edgecolor": "black",
        "legend.fancybox": False,
        "legend.framealpha": 0.96,
        "legend.borderpad": 0.20,
        "legend.labelspacing": 0.22,
        "legend.handlelength": 1.15,
        "legend.columnspacing": 0.50,
        "legend.handletextpad": 0.30,
    }
)

NPG = {
    "red": "#E64B35",
    "cyan": "#4DBBD5",
    "teal": "#00A087",
    "navy": "#3C5488",
    "apricot": "#F39B7F",
    "slate": "#8491B4",
    "ink": "#1E293B",
}


def style_ax(ax):
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#9CA3AF", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def main():
    d = json.loads(SENS_PATH.read_text(encoding="utf-8"))
    # Height 1.72 in with top=0.860, bottom=0.230 -> 1.084 in axes height (matching Fig. 6's 1.082 in)
    fig = plt.figure(figsize=(W, 1.72), facecolor="white")
    gs = GridSpec(
        1,
        4,
        width_ratios=[1.02, 1.00, 1.02, 1.06],
        wspace=0.36,
        left=0.052,
        right=0.992,
        top=0.860,
        bottom=0.230,
    )

    # (a) 3D vs Fixed Depth
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    modes = ["3d", "-2.5", "-2.0", "-1.5"]
    mlabs = ["3D", "$-2.5$", "$-2.0$", "$-1.5$"]
    x = np.arange(len(modes))
    bw = 0.34
    p_vals = [d["depth_comparison"]["modes"][m]["pearl"]["combined_pos"]["pct"] for m in modes]
    g_vals = [d["depth_comparison"]["modes"][m]["gamd"]["combined_pos"]["pct"] for m in modes]
    p_lats = [d["depth_comparison"]["modes"][m]["pearl"]["combined_pos"]["mean_lat"] for m in modes]

    ax1.bar(x - bw / 2, p_vals, width=bw * 0.92, color=NPG["red"], edgecolor="#1F2937", linewidth=0.45, label="PEARL", zorder=3)
    ax1.bar(x + bw / 2, g_vals, width=bw * 0.92, color=NPG["teal"], edgecolor="#1F2937", linewidth=0.45, label="GAMD", zorder=3)
    ax1.axhline(95.0, color="#DC0000", linestyle="--", linewidth=0.8, zorder=2)

    for xi, pv, lat in zip(x, p_vals, p_lats):
        ax1.text(xi - bw / 2, pv + 0.50, f"{lat:.1f}", ha="center", va="bottom", fontsize=6.0, color=NPG["ink"],
                 fontweight="bold", bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.3), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(mlabs, fontsize=FS_TICK - 0.3)
    ax1.set_ylim(82, 104.0)
    ax1.set_yticks([84, 88, 92, 96, 100])
    ax1.set_xlabel("Rendezvous plane $z_0$ (m)", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax1.set_ylabel("Comb. pos. cert. (%)", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax1.set_title("(a) 3D vs. fixed depth", fontsize=FS_TITLE, fontweight="bold", pad=3.5)
    ax1.legend(loc="upper right", ncol=2, borderaxespad=0.22, fontsize=6.2, columnspacing=0.45, handlelength=0.9)

    # (b) Coalescing threshold m_coal
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    ms = [1, 3, 5, 7, 9, 11]
    macro = [d["coalescing_sensitivity"][str(m)]["macro_pos"]["pct"] for m in ms]
    worst = [d["coalescing_sensitivity"][str(m)]["worst_cell_pct"] for m in ms]
    ax2.plot(ms, macro, color=NPG["red"], marker="o", markersize=3.8, linewidth=1.6, label="PEARL macro", zorder=4)
    ax2.plot(ms, worst, color=NPG["navy"], marker="s", markersize=3.5, linewidth=1.6, label="PEARL worst cell", zorder=4)
    ax2.axhline(95.0, color="#DC0000", linestyle="--", linewidth=0.8, zorder=2)
    ax2.axhline(89.16, color=NPG["teal"], linestyle=":", linewidth=1.0, zorder=2, label="GAMD worst")
    ax2.scatter([7], [worst[3]], s=42, facecolors="none", edgecolors=NPG["red"], linewidths=1.1, zorder=5)
    ax2.annotate("54/54", xy=(7, worst[3]), xytext=(7.6, 96.1), fontsize=6.3, color=NPG["navy"], fontweight="bold")
    ax2.set_xticks(ms)
    ax2.set_ylim(87.2, 101.2)
    ax2.set_yticks([88, 91, 94, 97, 100])
    ax2.set_xlabel("Coalescing threshold $m_{\\mathrm{coal}}$", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax2.set_ylabel("Cert. rate (%)", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax2.set_title("(b) Coalescing sensitivity", fontsize=FS_TITLE, fontweight="bold", pad=3.5)
    ax2.legend(loc="lower right", borderaxespad=0.22, fontsize=6.0, labelspacing=0.18, handlelength=1.1)

    # (c) Prefix size K under Combined Stress (all 6 schemes, same order & full names as Figs. 5-6)
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3)
    ks = [4, 8, 16, 24]
    k_methods = [
        ("fer_auv", "FER-AUV", NPG["slate"], "v", ":"),
        ("aoi_infocom", "UOWSN-AoI", NPG["cyan"], "^", "-."),
        ("aoii_cmdp", "AoII-CMDP", NPG["apricot"], "d", "-."),
        ("lyapunov_dpp", "Lyapunov-DPP", NPG["navy"], "P", "--"),
        ("gamd_attn", "GAMD", NPG["teal"], "s", "--"),
        ("pearl", "PEARL", NPG["red"], "o", "-"),
    ]
    for key, lab, col, mk, ls in k_methods:
        ys = [d["k_sensitivity"]["combined"][str(k)][key] for k in ks]
        ax3.plot(ks, ys, color=col, marker=mk, markersize=3.4 if key != "pearl" else 3.8, linestyle=ls,
                 linewidth=1.7 if key == "pearl" else 1.25, label=lab, zorder=5 if key == "pearl" else 3)
    ax3.axhline(95.0, color="#DC0000", linestyle="--", linewidth=0.85, zorder=2)
    ax3.set_xticks(ks)
    ax3.set_ylim(74.5, 101.8)
    ax3.set_yticks([80, 85, 90, 95, 100])
    ax3.set_xlabel("Candidate count $K$", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax3.set_ylabel("Comb. pos. cert. (%)", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax3.set_title("(c) Prefix-size scaling", fontsize=FS_TITLE, fontweight="bold", pad=3.5)
    ax3.legend(loc="lower left", ncol=2, borderaxespad=0.28, fontsize=5.5, labelspacing=0.16,
               columnspacing=0.40, handlelength=1.0, handletextpad=0.22)

    # (d) Per-slot runtime scaling
    ax4 = fig.add_subplot(gs[0, 3])
    style_ax(ax4)
    nws = [8, 16, 24, 30, 35]
    rt_specs = [
        ("alg2_rf_us", "Alg. 2 (RF)", NPG["navy"], "s", "--"),
        ("alg1_y_us", r"Alg. 1 (Sensor $Y$)", NPG["red"], "o", "-"),
        ("upload_cert_us", "Upload + Cert.", NPG["teal"], "^", "-."),
    ]
    for key, lab, col, mk, ls in rt_specs:
        p50 = [d["runtime_scaling"][str(nw)][key]["p50"] for nw in nws]
        p10 = [d["runtime_scaling"][str(nw)][key]["p10"] for nw in nws]
        p90 = [d["runtime_scaling"][str(nw)][key]["p90"] for nw in nws]
        ax4.fill_between(nws, p10, p90, color=col, alpha=0.14, zorder=2)
        ax4.plot(nws, p50, color=col, marker=mk, markersize=3.6, linestyle=ls, linewidth=1.55, label=lab, zorder=4)
    ax4.set_xticks(nws)
    ax4.set_ylim(0, 88)
    ax4.set_yticks([0, 20, 40, 60, 80])
    ax4.set_xlabel("Wake horizon $N_{\\mathrm{w}}$", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax4.set_ylabel("Per-call time ($\\mu$s)", fontsize=FS_LAB, fontweight="bold", labelpad=2)
    ax4.set_title("(d) Runtime scaling", fontsize=FS_TITLE, fontweight="bold", pad=3.5)
    ax4.legend(loc="upper left", borderaxespad=0.22, fontsize=6.0, labelspacing=0.18, handlelength=1.1)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, format="pdf")
    plt.close(fig)
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
