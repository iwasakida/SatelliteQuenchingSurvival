"""Phase 6B: Generate publication-quality vector PDF (+ PNG) figures following 科学論文の図作成ガイド.md."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DERIVED_DIR, FIGURES_DIR, RESULTS_DIR

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
STYLES = ["-", "--", "-.", ":", "-", "--"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig01_sample_and_prequenched() -> None:
    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # (a) M* vs M200 distribution colored by pre-quenched / post-infall quenched / SF
    ax = axes[0]
    cats = [
        ("Pre-quenched", df["pre_quenched"], "#7570b3", "^", 0.35),
        ("Quenched post-infall", (~df["pre_quenched"]) & (df["event_quenched"] == 1), "#d95f02", "o", 0.35),
        ("Star-forming (censored)", (~df["pre_quenched"]) & (df["event_quenched"] == 0), "#1b9e77", "s", 0.35),
    ]
    for lbl, mask, col, mk, alp in cats:
        sub = df[mask]
        ax.scatter(sub["log_m200_z0"], sub["log_mstar_tot_z0"], s=8, alpha=alp, c=col, marker=mk, label=f"{lbl} (N={len(sub):,})", rasterized=True)
    ax.set_xlabel(r"Host halo mass $\log_{10}(M_{200,\mathrm{crit}} / M_\odot)$ at $z=0$")
    ax.set_ylabel(r"Satellite stellar mass $\log_{10}(M_\star / M_\odot)$ at $z=0$")
    ax.legend(frameon=False, loc="upper left", markerscale=1.8)
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, fontweight="bold", va="top")

    # (b) Pre-quenched fraction vs log M* stratified by M200 bin
    ax = axes[1]
    m_edges = [9.0, 9.5, 10.0, 10.5, 11.5]
    df["m200_bin"] = pd.cut(df["log_m200_z0"], bins=[12.0, 13.0, 14.0, 16.0], labels=["12–13", "13–14", "14+"], right=False)
    df["mstar_bin"] = pd.cut(df["log_mstar_tot_z0"], bins=m_edges, right=False)
    for i, mb in enumerate(["12–13", "13–14", "14+"]):
        sub = df[df["m200_bin"] == mb]
        xs, ys, errs = [], [], []
        for sb, g in sub.groupby("mstar_bin", observed=False):
            if len(g) < 15:
                continue
            p = g["pre_quenched"].mean()
            xs.append(0.5 * (sb.left + sb.right))
            ys.append(p)
            errs.append(np.sqrt(p * (1 - p) / len(g)))
        ax.errorbar(xs, ys, yerr=errs, color=COLORS[i], linestyle=STYLES[i], marker=MARKERS[i], capsize=3, label=rf"$\log M_{{200}} \in$ [{mb})")
    ax.set_xlabel(r"Satellite stellar mass $\log_{10}(M_\star / M_\odot)$ at $z=0$")
    ax.set_ylabel("Pre-quenched fraction at infall")
    ax.set_ylim(0.0, 0.85)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, fontweight="bold", va="top")

    fig.tight_layout()
    save_fig(fig, "fig01_sample_and_prequenched")


def fig02_hazard_and_survival() -> None:
    path = RESULTS_DIR / "nonparam_curves_all.csv"
    if not path.exists():
        path = RESULTS_DIR / "nonparam_curves_train_val.csv"
    curves = pd.read_csv(path)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True)
    panels = [
        ("m200_bin", ["12-13", "13-14", "14+"], r"Host $\log M_{200}$", 0),
        ("mstar_bin", ["<9.5", "9.5-10.0", "10.0-10.5", "10.5+"], r"Infall $\log M_\star$", 1),
    ]
    labels_panel = [["(a)", "(b)"], ["(c)", "(d)"]]

    for axis_name, strata, title_prefix, col_idx in panels:
        ax_s = axes[0, col_idx]
        ax_h = axes[1, col_idx]
        for i, st in enumerate(strata):
            sub = curves[(curves["axis"] == axis_name) & (curves["stratum"] == st)]
            if sub.empty:
                continue
            ax_s.plot(sub["t_gyr"], sub["survival"], color=COLORS[i], linestyle=STYLES[i], lw=1.9, label=f"{title_prefix}: {st}")
            ax_h.plot(sub["t_gyr"], sub["hazard_bw06"], color=COLORS[i], linestyle=STYLES[i], lw=1.9, label=f"{title_prefix}: {st}")
        ax_s.set_ylim(0.0, 1.02)
        ax_s.set_xlim(0.0, 8.5)
        ax_s.set_ylabel(r"Star-forming survival $S(t)$")
        ax_s.legend(frameon=False, loc="upper right")
        ax_s.text(0.03, 0.94, labels_panel[0][col_idx], transform=ax_s.transAxes, fontweight="bold", va="top")

        ax_h.set_xlabel("Time since host infall $t$ [Gyr]")
        ax_h.set_ylabel(r"Smoothed hazard $h(t)$ [Gyr$^{-1}$]")
        ax_h.set_ylim(bottom=0.0)
        ax_h.text(0.03, 0.94, labels_panel[1][col_idx], transform=ax_h.transAxes, fontweight="bold", va="top")

    fig.tight_layout()
    save_fig(fig, "fig02_hazard_and_survival")


def fig03_competing_risks() -> None:
    path = RESULTS_DIR / "competing_risks_cif_all.csv"
    if not path.exists():
        path = RESULTS_DIR / "competing_risks_cif_train_val.csv"
    cif = pd.read_csv(path)
    sub = cif[cif["window"] == "main_w0p50"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for col_idx, (cause, title, plbl) in enumerate([
        (1, "Environmental quenching (non-merger)", "(a)"),
        (2, r"Merger-associated quenching ($\pm 0.5$ Gyr)", "(b)"),
    ]):
        ax = axes[col_idx]
        for i, mb in enumerate(["all", "12-13", "13-14", "14+"]):
            g = sub[(sub["m200_bin"] == mb) & (sub["cause"] == cause)]
            if g.empty:
                continue
            lbl = "All hosts" if mb == "all" else rf"$\log M_{{200}} \in$ [{mb})"
            ax.plot(g["t_gyr"], g["cif"], color=COLORS[i], linestyle=STYLES[i], lw=1.9, label=lbl)
        ax.set_xlabel("Time since host infall $t$ [Gyr]")
        ax.set_ylabel("Cumulative Incidence Function CIF$(t)$")
        ax.set_title(title)
        ax.set_xlim(0.0, 8.0)
        ax.set_ylim(bottom=0.0)
        ax.legend(frameon=False, loc="upper left")
        ax.text(0.03, 0.94, plbl, transform=ax.transAxes, fontweight="bold", va="top")

    fig.tight_layout()
    save_fig(fig, "fig03_competing_risks_cif")


def fig04_model_and_pps_comparison() -> None:
    path = RESULTS_DIR / "test_final_metrics.csv"
    if not path.exists():
        path = RESULTS_DIR / "pps_degradation_val.csv"
    df = pd.read_csv(path)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    models = ["Baseline-Exp", "Weibull-AFT", "LogNormal-AFT", "Cox-PH", "RSF", "GBSA", "Discrete-Hazard-HGB"]
    fsets = ["F1_3D_infall", "F2_3D_z0", "F3_PPS_z0"]
    fset_labels = {"F1_3D_infall": "F1: 3D + Infall", "F2_3D_z0": "F2: z=0 3D", "F3_PPS_z0": "F3: Projected Phase Space"}

    y_pos = np.arange(len(models))
    offsets = [-0.22, 0.0, 0.22]

    for ax_idx, (metric, lo, hi, xlabel, plbl) in enumerate([
        ("c_index", "c_ci_lo", "c_ci_hi", "Uno's IPCW C-index (higher is better)", "(a)"),
        ("ibs", "ibs_ci_lo", "ibs_ci_hi", "Integrated Brier Score (lower is better)", "(b)"),
    ]):
        ax = axes[ax_idx]
        for fi, fs in enumerate(fsets):
            sub = df[df["feature_set"] == fs].set_index("model")
            vals, err_lo, err_hi = [], [], []
            for m in models:
                if m in sub.index:
                    v = float(sub.loc[m, metric])
                    vlo = float(sub.loc[m, lo])
                    vhi = float(sub.loc[m, hi])
                    vals.append(v)
                    err_lo.append(max(v - vlo, 0.0))
                    err_hi.append(max(vhi - v, 0.0))
                else:
                    vals.append(np.nan)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax.errorbar(
                vals, y_pos + offsets[fi], xerr=[err_lo, err_hi],
                fmt=MARKERS[fi], color=COLORS[fi], capsize=3, markersize=5.5,
                label=fset_labels[fs],
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models if ax_idx == 0 else [])
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.25)
        ax.text(0.02, 0.96, plbl, transform=ax.transAxes, fontweight="bold", va="top")
        if ax_idx == 0:
            ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig04_model_and_pps_comparison")


def fig05_desi_vs_tng_pps() -> None:
    rad = pd.read_csv(RESULTS_DIR / "desi_tng_radial_qfrac.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    panels = ["(a)", "(b)", "(c)"]

    for idx, mb in enumerate(["12-13", "13-14", "14+"]):
        ax = axes[idx]
        for si, (src, lbl, col, st, mk) in enumerate([
            ("TNG100_1", "TNG100-1 (Test, 3 LOS)", COLORS[1], "-", "o"),
            ("DESI_BGS", "DESI DR1 BGS (0.01≤z≤0.10)", COLORS[2], "--", "s"),
        ]):
            sub = rad[(rad["m200_bin"] == mb) & (rad["source"] == src)].sort_values("r_mid")
            if sub.empty:
                continue
            ax.errorbar(sub["r_mid"], sub["qfrac"], yerr=sub["se"], color=col, linestyle=st, marker=mk, capsize=3, lw=1.8, label=lbl)
        ax.axvline(1.0, color="gray", linestyle=":", lw=1.2, alpha=0.8)
        ax.set_title(rf"$\log_{{10}}(M_{{200}}/M_\odot) \in$ [{mb})")
        ax.set_xlabel(r"Projected radius $R_{\mathrm{proj}} / R_{200}$")
        ax.set_xlim(0.0, 2.2)
        ax.set_ylim(0.0, 1.04)
        ax.text(0.04, 0.06, panels[idx], transform=ax.transAxes, fontweight="bold", va="bottom")
        if idx == 0:
            ax.set_ylabel("Satellite quenched fraction $f_Q$")
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.96))

    fig.tight_layout()
    save_fig(fig, "fig05_desi_vs_tng_pps")


def fig06_calibration_and_importance() -> None:
    cal = pd.read_csv(RESULTS_DIR / "test_calibration.csv")
    imp = pd.read_csv(RESULTS_DIR / "test_feature_importance.csv")
    cond = pd.read_csv(RESULTS_DIR / "test_learned_conditional_hazards.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # (a) Calibration at t = 1, 2, 4, 6 Gyr for Discrete-Hazard-HGB
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, alpha=0.7, label="Ideal ($y=x$)")
    sub_cal = cal[cal["model"] == "Discrete-Hazard-HGB"]
    for i, t_val in enumerate([1.0, 2.0, 4.0, 6.0]):
        g = sub_cal[sub_cal["t_gyr"] == t_val].sort_values("pred_surv_mean")
        yerr_lo = np.maximum(g["obs_km_surv"] - g["obs_ci_lo"], 0.0)
        yerr_hi = np.maximum(g["obs_ci_hi"] - g["obs_km_surv"], 0.0)
        ax.errorbar(
            g["pred_surv_mean"], g["obs_km_surv"], yerr=[yerr_lo, yerr_hi],
            color=COLORS[i], marker=MARKERS[i], linestyle=STYLES[i], capsize=2.5, lw=1.5, markersize=5,
            label=f"$t = {t_val:.0f}$ Gyr",
        )
    ax.set_xlabel(r"Predicted survival probability $\hat{S}(t \mid \mathbf{x})$")
    ax.set_ylabel(r"Observed Kaplan–Meier $S_{\mathrm{KM}}(t)$")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.90, 0.06, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")

    # (b) Permutation feature importance
    ax = axes[1]
    pretty = {
        "fgas_infall": r"$f_{\mathrm{gas,infall}}$",
        "log_m200_infall": r"$\log M_{200,\mathrm{infall}}$",
        "z_infall": r"$z_{\mathrm{infall}}$",
        "log_mbh_infall": r"$\log M_{\mathrm{BH,infall}}$",
        "log_mstar_over_m200_infall": r"$\log(M_\star/M_{200})_{\mathrm{infall}}$",
        "log_mstar_infall": r"$\log M_{\star,\mathrm{infall}}$",
        "vt_over_v200_infall": r"$v_t / V_{200,\mathrm{infall}}$",
        "r3d_over_r200_infall": r"$r_{3\mathrm{D}} / R_{200,\mathrm{infall}}$",
        "vr_over_v200_infall": r"$v_r / V_{200,\mathrm{infall}}$",
        "log_ssfr_infall": r"$\log \mathrm{sSFR}_{\mathrm{infall}}$",
    }
    imp_s = imp.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(imp_s))
    ax.barh(y_pos, imp_s["delta_c_mean"], xerr=imp_s["delta_c_std"], color=COLORS[0], alpha=0.85, capsize=2.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty.get(f, f) for f in imp_s["feature"]])
    ax.set_xlabel(r"IPCW C-index drop ($\Delta C$, 20 perms)")
    ax.grid(axis="x", alpha=0.25)
    ax.text(0.88, 0.06, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")

    # (c) Learned conditional hazard curves h(t | x) by host M200
    ax = axes[2]
    sub_h = cond[cond["axis"] == "m200_bin"]
    for i, mb in enumerate(["12-13", "13-14", "14+"]):
        g = sub_h[sub_h["stratum"] == mb].sort_values("t_mid_gyr")
        ax.plot(g["t_mid_gyr"], g["h_median"], color=COLORS[i], linestyle=STYLES[i], lw=1.9, label=rf"$\log M_{{200}} \in$ [{mb})")
        ax.fill_between(g["t_mid_gyr"], g["h_q25"], g["h_q75"], color=COLORS[i], alpha=0.16)
    ax.set_xlabel("Time since host infall $t$ [Gyr]")
    ax.set_ylabel(r"Learned conditional hazard $h(t \mid \mathbf{x})$ [Gyr$^{-1}$]")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.90, 0.06, "(c)", transform=ax.transAxes, fontweight="bold", va="bottom")

    fig.tight_layout()
    save_fig(fig, "fig06_calibration_and_importance")


def fig07_tng300_and_survivor_bias() -> None:
    tng300 = pd.read_csv(RESULTS_DIR / "tng300_zero_shot_metrics.csv")
    tng100 = pd.read_csv(RESULTS_DIR / "test_final_metrics.csv")
    sb = pd.read_csv(RESULTS_DIR / "z05_survivor_bias_curves.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # (a) Zero-shot TNG100-1 -> TNG300-1 vs TNG100-1 Test (F1, F2, F3 for Cox-PH, RSF, Discrete-Hazard-HGB)
    ax = axes[0]
    models_show = ["Cox-PH", "RSF", "Discrete-Hazard-HGB"]
    fsets = ["F1_3D_infall", "F2_3D_z0", "F3_PPS_z0"]
    fset_lbls = ["F1\n(3D+Infall)", "F2\n(z=0 3D)", "F3\n(PPS)"]
    x = np.arange(len(fsets))
    width = 0.24

    for mi, mname in enumerate(models_show):
        c100, c300, e300_lo, e300_hi = [], [], [], []
        for fs in fsets:
            r100 = tng100[(tng100["feature_set"] == fs) & (tng100["model"] == mname)].iloc[0]
            r300 = tng300[(tng300["feature_set"] == fs) & (tng300["model"] == mname)].iloc[0]
            c100.append(float(r100["c_index"]))
            v3 = float(r300["c_index"])
            c300.append(v3)
            e300_lo.append(max(v3 - float(r300["c_ci_lo"]), 0.0))
            e300_hi.append(max(float(r300["c_ci_hi"]) - v3, 0.0))
        xpos = x + (mi - 1) * width
        ax.errorbar(
            xpos, c300, yerr=[e300_lo, e300_hi], fmt=MARKERS[mi], color=COLORS[mi],
            capsize=3, markersize=6, lw=1.6, label=f"{mname} (TNG300 zero-shot)"
        )
        ax.scatter(xpos, c100, marker=MARKERS[mi], facecolors="none", edgecolors=COLORS[mi], s=55, lw=1.4)

    ax.set_xticks(x)
    ax.set_xticklabels(fset_lbls)
    ax.set_ylabel("Uno's IPCW C-index (higher is better)")
    ax.set_ylim(0.72, 0.87)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.text(0.92, 0.94, "(a)", transform=ax.transAxes, fontweight="bold", va="top")

    # (b) Forward z=0.5 -> 0 competing-risks CIF vs backward survivor-only 1 - KM(t)
    ax = axes[1]
    t = sb["t_since_z05_gyr"]
    ax.plot(t, sb["cif_quench_forward"], color=COLORS[1], linestyle="-", lw=2.1, label=r"Forward $\mathrm{CIF}_{\mathrm{quench}}(t)$ ($k=1$)")
    ax.plot(t, sb["quench_prob_survivor_only"], color=COLORS[2], linestyle="--", lw=1.9, label=r"Backward survivor-only $1 - S_{\mathrm{KM}}(t)$")
    ax.plot(t, sb["quench_prob_cause_specific"], color=COLORS[0], linestyle=":", lw=1.7, label=r"Cause-specific $1 - S_{\mathrm{CS}}(t)$")
    ax.plot(t, sb["cif_disrupt_forward"], color=COLORS[3], linestyle="-.", lw=1.9, label=r"Forward $\mathrm{CIF}_{\mathrm{disrupt}}(t)$ ($k=3$)")
    ax.fill_between(t, sb["quench_prob_survivor_only"], sb["cif_quench_forward"], color=COLORS[1], alpha=0.14, label=r"Survivor bias ($-3.4$ pp at 5 Gyr)")
    ax.set_xlabel(r"Time since $z=0.5$ ($\Delta t$) [Gyr]")
    ax.set_ylabel("Cumulative event probability")
    ax.set_xlim(0.0, 5.1)
    ax.set_ylim(0.0, 0.78)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.text(0.92, 0.06, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")

    fig.tight_layout()
    save_fig(fig, "fig07_tng300_and_survivor_bias")


def main() -> None:
    fig01_sample_and_prequenched()
    fig02_hazard_and_survival()
    fig03_competing_risks()
    fig04_model_and_pps_comparison()
    if (RESULTS_DIR / "desi_tng_radial_qfrac.csv").exists():
        fig05_desi_vs_tng_pps()
    if (RESULTS_DIR / "test_calibration.csv").exists():
        fig06_calibration_and_importance()
    if (RESULTS_DIR / "tng300_zero_shot_metrics.csv").exists() and (RESULTS_DIR / "z05_survivor_bias_curves.csv").exists():
        fig07_tng300_and_survivor_bias()
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
