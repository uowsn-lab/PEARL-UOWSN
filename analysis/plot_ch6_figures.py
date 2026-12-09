"""Chapter 6 figures: compact single-row native-width (1:1) IEEE TMC layout, caption-sized fonts, NPG palette."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "output" / "evidence-frontier" / "ch6-summary.json"
FIG_DIR = ROOT / "paper" / "figures"

W = 7.16       # 1.00 * \textwidth (Figs. 5 and 6)
W_FIG7 = 6.60  # 0.92 * \textwidth (Fig. 7)
FS_TICK, FS_LAB, FS_TITLE, FS_LEG, FS_ANN = 7.8, 8.2, 8.5, 7.5, 7.0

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
        "legend.borderpad": 0.25,
        "legend.handlelength": 1.3,
        "legend.columnspacing": 0.7,
        "legend.handletextpad": 0.35,
    }
)

# Nature Publishing Group (NPG) palette
NPG = {
    "red": "#E64B35",
    "cyan": "#4DBBD5",
    "teal": "#00A087",
    "navy": "#3C5488",
    "apricot": "#F39B7F",
    "slate": "#8491B4",
    "mint": "#91D1C2",
    "brick": "#DC0000",
    "sand": "#B09C85",
    "ink": "#1E293B",
}
COLORS = {
    "fer_auv": NPG["slate"],
    "aoi_infocom": NPG["cyan"],
    "aoii_cmdp": NPG["apricot"],
    "lyapunov_dpp": NPG["navy"],
    "gamd_attn": NPG["teal"],
    "surplus": NPG["red"],
    "oracle": NPG["ink"],
    "chronological": NPG["sand"],
    "prefix5": NPG["slate"],
    "baseline": NPG["cyan"],
    "commit210": NPG["teal"],
    "wake7_0": NPG["navy"],
}
LABELS = {
    "fer_auv": "FER-AUV",
    "aoi_infocom": "UOWSN-AoI",
    "aoii_cmdp": "AoII-CMDP",
    "lyapunov_dpp": "Lyapunov-DPP",
    "gamd_attn": "GAMD",
    "surplus": "PEARL (Ours)",
}
SOTA_ORDER = ("fer_auv", "aoi_infocom", "aoii_cmdp", "lyapunov_dpp", "gamd_attn")
COHORTS = ("gulf", "atlantic", "pacific", "atlantic2021", "california", "fresh")
COHORT_SHORT = {
    "gulf": "Gulf 25",
    "atlantic": "Atl. 20",
    "pacific": "Pac. 19",
    "atlantic2021": "Atl. 21",
    "california": "Cal. 24",
    "fresh": "Cal. 23*",
}
MARKERS = {"fer_auv": "v", "aoi_infocom": "^", "aoii_cmdp": "d", "lyapunov_dpp": "P", "gamd_attn": "s", "surplus": "o"}
STYLES = {"fer_auv": ":", "aoi_infocom": "-.", "aoii_cmdp": "-.", "lyapunov_dpp": "--", "gamd_attn": "--", "surplus": "-"}


def style_ax(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.5, color="#9CA3AF", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def title(ax, text, pad=3.5):
    ax.set_title(text, fontsize=FS_TITLE, fontweight="bold", pad=pad)


def xlabel(ax, text):
    ax.set_xlabel(text, fontsize=FS_LAB, fontweight="bold", labelpad=2)


def ylabel(ax, text):
    ax.set_ylabel(text, fontsize=FS_LAB, fontweight="bold", labelpad=2)


def plot_fig5(d):
    best = d["best_sota"]
    fig = plt.figure(figsize=(W, 2.22), facecolor="white")
    gs = GridSpec(1, 3, width_ratios=[1.26, 1.30, 0.94], wspace=0.33,
                  left=0.056, right=0.988, top=0.74, bottom=0.19)

    # (a) combined-stress accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "y")
    arms = SOTA_ORDER + ("surplus",)
    x = np.arange(len(COHORTS))
    width = 0.13
    offs = (np.arange(len(arms)) - (len(arms) - 1) / 2) * width
    for arm, off in zip(arms, offs):
        vals = [d["cohort_combined"][c]["ring"]["arms"][arm]["pct"] for c in COHORTS]
        ax1.bar(x + off, vals, width=width * 0.92, color=COLORS[arm], edgecolor="#1F2937", linewidth=0.45,
                label=LABELS[arm], zorder=3)
        if arm in (best, "surplus"):
            lo = [max(0.0, v - d["cohort_combined"][c]["ring"]["arms"][arm]["rate_ci"][0]) for c, v in zip(COHORTS, vals)]
            hi = [max(0.0, d["cohort_combined"][c]["ring"]["arms"][arm]["rate_ci"][1] - v) for c, v in zip(COHORTS, vals)]
            ax1.errorbar(x + off, vals, yerr=[lo, hi], fmt="none", ecolor="#111827", elinewidth=0.75,
                         capsize=1.4, capthick=0.65, zorder=4)
    opt = [d["cohort_combined"][c]["ring"]["opt_oracle_pct"] for c in COHORTS]
    ax1.plot(x, opt, marker="D", markersize=4.0, linestyle="None", color=COLORS["oracle"], markerfacecolor="white",
             markeredgewidth=1.1, label=r"Offline Opt. ($\mathcal{R}^\star$)", zorder=5)
    ax1.axhline(95.0, color=NPG["brick"], linestyle="--", linewidth=0.9, zorder=2)
    ax1.text(-0.36, 95.25, "95%", color=NPG["brick"], fontsize=6.5, fontweight="bold", ha="left", va="bottom",
             bbox=dict(facecolor="white", alpha=0.86, edgecolor="none", pad=0.25), zorder=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([COHORT_SHORT[c] for c in COHORTS], fontsize=FS_TICK - 0.5, rotation=22,
                        ha="right", rotation_mode="anchor")
    ax1.set_xlim(-0.55, len(COHORTS) - 0.45)
    ax1.set_ylim(84, 101.8)
    ax1.set_yticks([84, 88, 92, 96, 100])
    ylabel(ax1, "Pos. cert. rate (%)")
    title(ax1, "(a) Combined stress (Ring/Chain)")

    # Shared top legend across panels (a)-(c): unified order (5 baselines -> PEARL (Ours) -> Offline Opt.)
    leg_h = [
        Patch(facecolor=COLORS[arm], edgecolor="#1F2937", linewidth=0.45, label=LABELS[arm])
        for arm in arms
    ] + [
        mlines.Line2D([], [], color=COLORS["oracle"], marker="D", markersize=3.8, linestyle="None",
                      markerfacecolor="white", markeredgewidth=1.1, label=r"Offline Opt. ($\mathcal{R}^\star$)")
    ]
    leg_l = [h.get_label() for h in leg_h]
    fig.legend(leg_h, leg_l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.99),
               fontsize=FS_LEG, columnspacing=0.62, handlelength=1.35, handletextpad=0.35)

    # (b) heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    look = {(c["cohort"], c["topology"], c["scenario"]): c["arms"]["surplus"]["pos_pct"] for c in d["cells"]}
    cols = [(t, s) for s in ("nominal", "burst", "combined") for t in ("standard", "chain", "branch")]
    labels = ["R-N", "C-N", "B-N", "R-O", "C-O", "B-O", "R-C", "C-C", "B-C"]
    mat = np.array([[look[(c, t, s)] for t, s in cols] for c in COHORTS])
    cmap = LinearSegmentedColormap.from_list("npg", ["#FBE9E5", "#B6E2DA", NPG["cyan"], "#2F6F9F", NPG["navy"]])
    im = ax2.imshow(mat, cmap=cmap, vmin=95.0, vmax=100.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "100" if abs(v - 100.0) < 0.05 else f"{v:.1f}"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.4, fontweight="bold",
                     color="white" if v >= 98.0 else "#111827")
    ax2.set_xticks(range(9))
    ax2.set_xticklabels(labels, fontsize=FS_TICK - 0.8, rotation=32, ha="right", rotation_mode="anchor")
    ax2.set_yticks(range(len(COHORTS)))
    ax2.set_yticklabels([COHORT_SHORT[c] for c in COHORTS], fontsize=FS_TICK - 0.3)
    ax2.tick_params(axis="both", direction="out", length=2.2)
    ax2.axvline(2.5, color="white", linewidth=1.3)
    ax2.axvline(5.5, color="white", linewidth=1.3)
    cb = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.025)
    cb.set_ticks([95, 96, 97, 98, 99, 100])
    cb.ax.tick_params(labelsize=FS_TICK - 0.8, direction="out", length=2.0)
    title(ax2, "(b) PEARL across 54 cells")

    # (c) forest
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "x")
    yb = np.arange(len(COHORTS))[::-1]
    dy = 0.18
    lo_all, hi_all = [], []
    for idx, c in enumerate(COHORTS):
        for topo, shift, clr, mk, lbl in (("ring", dy, NPG["red"], "o", "R/C"),
                                          ("branch", -dy, NPG["navy"], "s", "Br.")):
            sub = d["cohort_combined"][c][topo]
            pt = sub["arms"]["surplus"]["pct"] - sub["arms"][best]["pct"]
            lo, hi = sub["arms"]["surplus"]["delta_ci_vs_sota"]
            lo_all.append(lo)
            hi_all.append(hi)
            ax3.errorbar(pt, yb[idx] + shift, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt=mk, color=clr,
                         markeredgecolor="#111827", markeredgewidth=0.45, markersize=3.8, elinewidth=1.1, capsize=1.8,
                         label=lbl if idx == 0 else None, zorder=4)
    xmin = float(np.floor(min(lo_all) - 1))
    xmax = float(np.ceil(max(hi_all) + 1))
    ax3.axvline(0, color="#6B7280", linestyle="--", linewidth=0.85)
    ax3.axvspan(0, xmax, color="#FDECE8", alpha=0.7, zorder=0)
    ax3.set_xlim(xmin, xmax)
    ax3.set_yticks(yb)
    ax3.set_yticklabels([COHORT_SHORT[c] for c in COHORTS], fontsize=FS_TICK - 0.3)
    ax3.set_ylim(-0.6, len(COHORTS) - 0.4 + 1.35)
    xlabel(ax3, r"Gain vs. GAMD ($\Delta P_{\rm cert}$, pp)")
    title(ax3, "(c) Paired 95% gain")
    ax3.legend(loc="upper right", ncol=2, borderaxespad=0.25, fontsize=FS_LEG - 0.4,
               columnspacing=0.5, handlelength=0.9, handletextpad=0.25)

    out = FIG_DIR / "ch6-cohort-overview.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig6(d):
    best = d["best_sota"]
    fig = plt.figure(figsize=(W, 2.08), facecolor="white")
    gs = GridSpec(1, 4, width_ratios=[1.02, 1.00, 1.02, 1.06], wspace=0.36,
                  left=0.052, right=0.992, top=0.735, bottom=0.215)
    arms = SOTA_ORDER + ("surplus",)

    # (a) ECDF
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both")
    t = np.array(d["ecdf_fresh_combined"]["t_slots"])
    for arm in arms:
        y = np.array(d["ecdf_fresh_combined"]["curves"][arm])
        ax1.step(t, y, where="post", color=COLORS[arm], linestyle=STYLES[arm],
                 linewidth=2.0 if arm == "surplus" else 1.25, label=LABELS[arm],
                 zorder=5 if arm == "surplus" else 3)
    ax1.axhline(95.0, color=NPG["brick"], linestyle="--", linewidth=0.85, zorder=1)
    ax1.set_xlim(12, 108)
    ax1.set_ylim(0, 104)
    ax1.set_xticks([20, 40, 60, 80, 100])
    ax1.set_yticks([0, 25, 50, 75, 100])
    xlabel(ax1, "Post-fault slots")
    ylabel(ax1, "Certified (%)")
    title(ax1, "(a) ECDF (Cal. 23*)")

    # (b) stress robustness
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    stresses = ("nominal", "burst", "combined")
    sx = np.arange(3)

    def macro(arm):
        out = []
        for sc in stresses:
            h = sum(d["topo_stress"][f"{tp}/{sc}"]["arms"][arm]["hits"] for tp in ("standard", "chain", "branch"))
            n = sum(d["topo_stress"][f"{tp}/{sc}"]["n_pos"] for tp in ("standard", "chain", "branch"))
            out.append(100.0 * h / n)
        return out

    opt = [100.0 * sum(d["topo_stress"][f"{tp}/{sc}"]["opt_oracle_hits"] for tp in ("standard", "chain", "branch"))
           / sum(d["topo_stress"][f"{tp}/{sc}"]["n_pos"] for tp in ("standard", "chain", "branch")) for sc in stresses]
    l_opt, = ax2.plot(sx, opt, color=COLORS["oracle"], linestyle=":", linewidth=1.4, marker="D", markerfacecolor="white",
                      markeredgewidth=1.1, markersize=3.8, label=r"Offline Opt. ($\mathcal{R}^\star$)", zorder=5)
    for arm in arms:
        ax2.plot(sx, macro(arm), color=COLORS[arm], linewidth=2.0 if arm == "surplus" else 1.25,
                 marker=MARKERS[arm], markersize=4.2 if arm == "surplus" else 3.3, linestyle=STYLES[arm],
                 zorder=6 if arm == "surplus" else 3)
    ax2.axhline(95.0, color=NPG["brick"], linestyle="--", linewidth=0.85, zorder=1)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["Nom.", "Burst", "Comb."], fontsize=FS_TICK - 0.2)
    ax2.set_xlim(-0.2, 2.2)
    ax2.set_ylim(86, 101.2)
    ax2.set_yticks([88, 92, 96, 100])
    xlabel(ax2, "Stress regime")
    ylabel(ax2, "Pos. cert. (%)")
    title(ax2, "(b) Stress robustness")

    # Shared top legend for panels (a)-(b): identical order, labels, and styling to Fig. 5
    leg_h = [
        mlines.Line2D([], [], color=COLORS[arm], linestyle=STYLES[arm],
                      linewidth=2.0 if arm == "surplus" else 1.25,
                      marker=MARKERS[arm], markersize=3.8 if arm == "surplus" else 3.1,
                      label=LABELS[arm])
        for arm in arms
    ] + [l_opt]
    leg_l = [h.get_label() for h in leg_h]
    fig.legend(leg_h, leg_l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.99),
               fontsize=FS_LEG, columnspacing=0.62, handlelength=1.35, handletextpad=0.35)

    # (c) budgets
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "y")
    metrics = [("pre_bytes", "Bytes"), ("node_energy", "Node E"), ("storage", "Store"), ("auv_energy", "AUV E")]
    mx = np.arange(len(metrics))
    ax3.axhline(100.0, color=NPG["brick"], linestyle="--", linewidth=0.9, zorder=2)
    for arm, off in ((best, -0.17), ("surplus", 0.17)):
        stats = []
        for mk, _ in metrics:
            q = d["macro"][arm]["budget_pct"][mk]
            stats.append({"med": q["p50"], "q1": q["p25"], "q3": q["p75"], "whislo": q["p10"],
                          "whishi": q["p90"], "fliers": []})
        ax3.bxp(stats, positions=mx + off, widths=0.28, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor=COLORS[arm], edgecolor="#111827", linewidth=0.65, alpha=0.9),
                medianprops=dict(color="white", linewidth=1.2), whiskerprops=dict(color="#111827", linewidth=0.7),
                capprops=dict(color="#111827", linewidth=0.7))
        ax3.plot(mx + off, [d["macro"][arm]["budget_pct"][mk]["max"] for mk, _ in metrics], marker="^",
                 linestyle="None", markersize=3.2, color="#111827", zorder=5)
    handles = [Patch(facecolor=COLORS[best], edgecolor="#111827", label=LABELS[best]),
               Patch(facecolor=COLORS["surplus"], edgecolor="#111827", label="PEARL"),
               mlines.Line2D([], [], color="#111827", marker="^", linestyle="None", markersize=3.4, label="Max")]
    ax3.set_xticks(mx)
    ax3.set_xticklabels([l for _, l in metrics], fontsize=FS_TICK - 0.5, rotation=20, ha="right", rotation_mode="anchor")
    ax3.set_ylim(0, 136)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ylabel(ax3, "Cap util. (%)")
    title(ax3, "(c) Hard-budget check")
    ax3.legend(handles=handles, loc="upper center", ncol=3, borderaxespad=0.25, fontsize=FS_LEG - 0.6,
               columnspacing=0.42, handlelength=0.9, handletextpad=0.25)

    # (d) rescued telemetry
    ax4 = fig.add_subplot(gs[0, 3])
    style_ax(ax4, "y")
    cx = np.arange(len(COHORTS))
    nom = np.array([d["cohort_telemetry"][c]["nominal"]["bg_sota_gained"] for c in COHORTS])
    bst = np.array([d["cohort_telemetry"][c]["burst"]["bg_sota_gained"] for c in COHORTS])
    cmb = np.array([d["cohort_telemetry"][c]["combined"]["bg_sota_gained"] for c in COHORTS])
    ax4.bar(cx, nom, width=0.58, color=NPG["cyan"], edgecolor="#1F2937", linewidth=0.45, label="Nom.")
    ax4.bar(cx, bst, bottom=nom, width=0.58, color=NPG["apricot"], edgecolor="#1F2937", linewidth=0.45, label="Burst")
    ax4.bar(cx, cmb, bottom=nom + bst, width=0.58, color=NPG["red"], edgecolor="#1F2937", linewidth=0.45, label="Comb.")
    tot = nom + bst + cmb
    for xi, v in zip(cx, tot):
        ax4.text(xi, v + tot.max() * 0.015, f"{v}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax4.set_xticks(cx)
    ax4.set_xticklabels([COHORT_SHORT[c] for c in COHORTS], fontsize=FS_TICK - 0.6, rotation=24,
                        ha="right", rotation_mode="anchor")
    ax4.set_ylim(0, tot.max() * 1.92)
    ax4.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ylabel(ax4, "Rescued grants")
    title(ax4, "(d) Telemetry vs. GAMD")
    ax4.legend(loc="upper center", ncol=3, borderaxespad=0.25, fontsize=FS_LEG - 0.6,
               columnspacing=0.42, handlelength=0.9, handletextpad=0.25)
    ax4.text(0.5, 0.70, f"+{int(tot.sum()):,}; 0 lost", transform=ax4.transAxes, ha="center", va="center",
             fontsize=FS_ANN - 0.2, fontweight="bold",
             bbox=dict(facecolor="#FDECE8", edgecolor=NPG["red"], boxstyle="round,pad=0.2", linewidth=0.7))

    out = FIG_DIR / "ch6-dynamics-resources.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig7(d):
    fig = plt.figure(figsize=(W_FIG7, 1.94), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.16, 1.0], wspace=0.28,
                  left=0.072, right=0.988, top=0.865, bottom=0.215)

    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "y")
    order = ("chronological", "prefix5", "baseline", "commit210", "wake7_0", "surplus")
    names = ["Chrono.", "Prefix\npriority", "Duty\nthrottled", "+RF\ncommit", "+7-wake\ncoalesce", "+Surplus\n(PEARL)"]
    xs = np.arange(len(order))
    mins = [d["macro"][p]["min_cell_pct"] for p in order]
    macro = [d["macro"][p]["pos_pct"] for p in order]
    ax1.bar(xs, mins, width=0.56, color=[COLORS[p] for p in order], edgecolor="#111827", linewidth=0.55,
            label="Worst-cell", zorder=3)
    ax1.plot(xs, macro, color="#111827", linewidth=1.7, marker="o", markersize=4.0, markerfacecolor="white",
             markeredgewidth=1.1, label="Macro", zorder=5)
    opt = d["oracle_macro"]["opt_pct"]
    ax1.axhline(opt, color=COLORS["oracle"], linestyle=":", linewidth=1.1, zorder=2)
    ax1.text(-0.42, opt + 0.35, rf"Offline Opt. ($\mathcal{{R}}^\star$): {opt:.2f}%", fontsize=FS_ANN - 0.1,
             fontweight="bold", color=COLORS["oracle"], va="bottom", ha="left")
    ax1.axhline(95.0, color=NPG["brick"], linestyle="--", linewidth=0.9, zorder=2)
    for xi, mr, ar in zip(xs, mins, macro):
        ax1.text(xi, mr - 0.55, f"{mr:.1f}", ha="center", va="top", fontsize=FS_ANN - 0.2, color="white", fontweight="bold")
        if xi >= 4:
            ax1.text(xi, ar - 0.55, f"{ar:.1f}", ha="center", va="top", fontsize=FS_ANN - 0.2, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.15), zorder=6)
        else:
            ax1.text(xi, ar + 0.42, f"{ar:.1f}", ha="center", va="bottom", fontsize=FS_ANN - 0.2, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.15), zorder=6)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(names, fontsize=FS_TICK - 0.5)
    ax1.set_ylim(84, 106.0)
    ax1.set_yticks([84, 88, 92, 96, 100])
    ylabel(ax1, "Certification rate (%)")
    title(ax1, "(a) Mechanism ablation (54 cells)")
    ax1.legend(loc="upper left", ncol=2, borderaxespad=0.25, fontsize=FS_LEG - 0.2, columnspacing=0.55)

    sub = gs[0, 1].subgridspec(2, 1, height_ratios=[0.30, 1.0], hspace=0.58)
    axt = fig.add_subplot(sub[0, 0])
    miss = d["guided_validation"]["miss_counts"]
    a = miss["misses"] - miss["ideal_x"]
    b = miss["coded_x"] - miss["coded_and_contact"]
    c = miss["coded_and_contact"]
    axt.barh([0], [a], color=NPG["red"], edgecolor="#111827", height=0.62, linewidth=0.55)
    axt.barh([0], [b], left=[a], color=NPG["navy"], edgecolor="#111827", height=0.62, linewidth=0.55)
    axt.barh([0], [c], left=[a + b], color=NPG["mint"], edgecolor="#111827", height=0.62, linewidth=0.55)
    axt.text(a / 2, 0, f"No shore Y: {a}", ha="center", va="center", color="white", fontsize=FS_ANN - 0.3, fontweight="bold")
    axt.text(a + b / 2, 0, f"No X slot: {b}", ha="center", va="center", color="white", fontsize=FS_ANN - 0.3, fontweight="bold")
    axt.text(a + b + c / 2, 0, f"Reach.: {c}", ha="center", va="center", color="#111827", fontsize=FS_ANN - 0.8, fontweight="bold")
    axt.set_xlim(0, miss["misses"])
    axt.set_ylim(-0.5, 0.5)
    axt.set_yticks([])
    axt.set_xticks([0, 5, 10, 15, miss["misses"]])
    axt.tick_params(axis="x", direction="out", length=2.0, labelsize=FS_TICK - 0.6)
    title(axt, f"(b) {miss['misses']} residual misses and query cost", pad=3)

    axb = fig.add_subplot(sub[1, 0])
    style_ax(axb, "both")
    gv = d["guided_validation"]["overall"]
    pts = [("none", "No query", NPG["ink"], NPG["ink"], "o", (5, 2)),
           ("gated", "Gated (Ours)", NPG["red"], NPG["red"], "D", (5, -6)),
           ("gated_blind", "Time-only", NPG["apricot"], "#B45309", "^", (5, 1)),
           ("simple", "Simple query", NPG["navy"], NPG["navy"], "s", (-4, 5)),
           ("coverage", "Coverage", NPG["slate"], "#475569", "v", (-36, -9))]
    for key, lbl, clr, txt_clr, mk, dxy in pts:
        pb = gv[key]["means"]["post_bytes"]
        tm = gv[key]["means"]["time"]
        axb.scatter(pb, tm, s=28 if key == "gated" else 22, color=clr, marker=mk, edgecolor="#111827", linewidth=0.55,
                    zorder=5)
        axb.annotate(lbl, xy=(pb, tm), xytext=dxy, textcoords="offset points", fontsize=FS_ANN - 0.2, color=txt_clr,
                     fontweight="bold" if key in ("gated", "none") else "normal",
                     bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=0.35), zorder=6)
    axb.set_xlim(90, 165)
    axb.set_ylim(34.28, 34.65)
    axb.set_yticks([34.32, 34.44, 34.56])
    axb.set_xticks([100, 120, 140, 160])
    xlabel(axb, "Post-failure traffic per run (B)")
    ylabel(axb, "Latency (slots)")
    out = FIG_DIR / "ch6-ablation-diagnostic.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    d = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for p in (plot_fig5(d), plot_fig6(d), plot_fig7(d)):
        print("Generated", p, p.stat().st_size)


if __name__ == "__main__":
    main()
