"""Phase 4A: Nonparametric survival, smoothed hazard functions, sensitivity checks, and competing risks CIF."""

from __future__ import annotations

import argparse

from lifelines import AalenJohansenFitter, KaplanMeierFitter, NelsonAalenFitter
import numpy as np
import pandas as pd

from common import DERIVED_DIR, RESULTS_DIR, load_config


def smooth_hazard_from_na(
    naf: NelsonAalenFitter,
    t_grid: np.ndarray,
    bandwidth: float = 0.6,
) -> np.ndarray:
    """Gaussian kernel smoothing of Nelson-Aalen cumulative hazard increments dH(t)."""
    ch = naf.cumulative_hazard_.iloc[:, 0]
    times = ch.index.to_numpy(dtype=np.float64)
    cum_h = ch.to_numpy(dtype=np.float64)
    dh = np.diff(cum_h, prepend=0.0)
    mask = dh > 0
    t_ev = times[mask]
    dh_ev = dh[mask]
    if len(t_ev) == 0:
        return np.zeros_like(t_grid)

    # Boundary-corrected Gaussian kernel on [0, t_max]
    t_max = float(times[-1])
    h_est = np.zeros_like(t_grid, dtype=np.float64)
    for i, t in enumerate(t_grid):
        if t > t_max:
            h_est[i] = np.nan
            continue
        # Reflect at 0 to reduce boundary bias near t=0
        u = (t - t_ev) / bandwidth
        u_ref = (t + t_ev) / bandwidth
        k = (np.exp(-0.5 * u**2) + np.exp(-0.5 * u_ref**2)) / (np.sqrt(2.0 * np.pi) * bandwidth)
        h_est[i] = float(np.sum(k * dh_ev))
    return h_est


def fit_km_na_group(
    times: np.ndarray,
    events: np.ndarray,
    t_grid: np.ndarray,
    bandwidth: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    kmf = KaplanMeierFitter()
    kmf.fit(times, event_observed=events)
    surv = np.array([float(kmf.predict(t)) for t in t_grid])
    med = float(kmf.median_survival_time_)

    naf = NelsonAalenFitter()
    naf.fit(times, event_observed=events)
    cumh = np.array([float(naf.predict(t)) for t in t_grid])
    haz = smooth_hazard_from_na(naf, t_grid, bandwidth=bandwidth)
    return surv, cumh, haz, med


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train_val", choices=["train", "train_val", "all"])
    args = parser.parse_args()

    cfg = load_config()
    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    splits = pd.read_parquet(DERIVED_DIR / "split_assignment.parquet")
    df = df.merge(splits[["subfind_id", "split"]], on="subfind_id", how="inner")

    if args.split == "train":
        df = df[df["split"] == "train"].copy()
    elif args.split == "train_val":
        df = df[df["split"].isin(["train", "val"])].copy()

    ar = df[~df["pre_quenched"]].copy()
    t_grid = np.linspace(0.1, 9.0, 90)

    # 1. Stratified KM & Smoothed Hazard curves
    ar["m200_bin"] = pd.cut(ar["log_m200_z0"], bins=[12.0, 13.0, 14.0, 16.0], labels=["12-13", "13-14", "14+"], right=False).astype(str)
    ar["mstar_bin"] = pd.cut(ar["log_mstar_infall"], bins=[8.0, 9.5, 10.0, 10.5, 13.0], labels=["<9.5", "9.5-10.0", "10.0-10.5", "10.5+"], right=False).astype(str)
    ar["fgas_tertile"] = pd.qcut(ar["fgas_infall"].rank(method="first"), q=3, labels=["low_fgas", "mid_fgas", "high_fgas"]).astype(str)

    curve_rows = []
    summary_rows = []

    strata_specs = [("all", "all")]
    for col in ("m200_bin", "mstar_bin", "fgas_tertile"):
        for val in sorted(ar[col].dropna().unique()):
            if val != "nan":
                strata_specs.append((col, val))

    for axis, label in strata_specs:
        sub = ar if axis == "all" else ar[ar[axis] == label]
        if len(sub) < 20:
            continue
        t_arr = sub["time_gyr"].to_numpy(dtype=np.float64)
        e_arr = sub["event_quenched"].to_numpy(dtype=np.int64)
        surv, cumh, haz_06, med = fit_km_na_group(t_arr, e_arr, t_grid, bandwidth=0.6)
        _, _, haz_04, _ = fit_km_na_group(t_arr, e_arr, t_grid, bandwidth=0.4)
        _, _, haz_08, _ = fit_km_na_group(t_arr, e_arr, t_grid, bandwidth=0.8)

        # Peak hazard location on [0.2, 7.0] Gyr
        valid_peak = (t_grid >= 0.2) & (t_grid <= 7.0) & np.isfinite(haz_06)
        if np.any(valid_peak):
            idx_pk = int(np.argmax(haz_06[valid_peak]))
            t_peak = float(t_grid[valid_peak][idx_pk])
            h_peak = float(haz_06[valid_peak][idx_pk])
            h_early = float(haz_06[np.argmin(np.abs(t_grid - 0.3))])
        else:
            t_peak, h_peak, h_early = np.nan, np.nan, np.nan

        summary_rows.append({
            "axis": axis,
            "stratum": label,
            "n_at_risk": len(sub),
            "n_events": int(e_arr.sum()),
            "event_frac": float(e_arr.mean()),
            "median_survival_gyr": med,
            "h_at_0p3_gyr": h_early,
            "h_peak_gyr_inv": h_peak,
            "t_peak_gyr": t_peak,
            "peak_to_early_ratio": h_peak / max(h_early, 1e-6),
        })

        for ti, si, hi, h04, h06, h08 in zip(t_grid, surv, cumh, haz_04, haz_06, haz_08):
            curve_rows.append({
                "axis": axis,
                "stratum": label,
                "t_gyr": float(ti),
                "survival": float(si),
                "cum_hazard": float(hi),
                "hazard_bw04": float(h04),
                "hazard_bw06": float(h06),
                "hazard_bw08": float(h08),
            })

    pd.DataFrame(curve_rows).to_csv(RESULTS_DIR / f"nonparam_curves_{args.split}.csv", index=False)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RESULTS_DIR / f"nonparam_summary_{args.split}.csv", index=False)

    # 2. Definition sensitivity check (Gate 4 criterion 1)
    sens_rows = []
    variants = [
        ("main", "pre_quenched", "event_quenched", "time_gyr"),
        ("thresh_-10.5", "preq_thresh_m10p5", "event_thresh_m10p5", "time_thresh_m10p5"),
        ("thresh_-11.5", "preq_thresh_m11p5", "event_thresh_m11p5", "time_thresh_m11p5"),
        ("ssfr_tot", "preq_ssfr_tot", "event_ssfr_tot", "time_ssfr_tot"),
        ("infall_any", "preq_infall_any", "event_infall_any", "time_infall_any"),
        ("infall_last", "preq_infall_last", "event_infall_last", "time_infall_last"),
        ("shift_-1snap", "preq_shift_m1", "event_shift_m1", "time_shift_m1"),
        ("shift_+1snap", "preq_shift_p1", "event_shift_p1", "time_shift_p1"),
    ]
    for vname, pc, ec, tc in variants:
        valid = df[pc].notna() & df[ec].notna() & df[tc].notna()
        sub_all = df[valid]
        sub_ar = sub_all[~sub_all[pc].astype(bool)]
        if len(sub_ar) < 20:
            continue
        t_arr = sub_ar[tc].to_numpy(dtype=np.float64)
        e_arr = sub_ar[ec].to_numpy(dtype=np.int64)
        _, _, haz, med = fit_km_na_group(t_arr, e_arr, t_grid, bandwidth=0.6)
        vp = (t_grid >= 0.2) & (t_grid <= 7.0) & np.isfinite(haz)
        t_pk = float(t_grid[vp][int(np.argmax(haz[vp]))]) if np.any(vp) else np.nan
        h_pk = float(np.max(haz[vp])) if np.any(vp) else np.nan
        h_03 = float(haz[np.argmin(np.abs(t_grid - 0.3))])
        sens_rows.append({
            "variant": vname,
            "n_total": len(sub_all),
            "pre_quenched_frac": float(sub_all[pc].astype(bool).mean()),
            "n_at_risk": len(sub_ar),
            "event_frac": float(e_arr.mean()),
            "median_survival_gyr": med,
            "h_at_0p3": h_03,
            "h_peak": h_pk,
            "t_peak_gyr": t_pk,
            "peak_to_early_ratio": h_pk / max(h_03, 1e-6),
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RESULTS_DIR / f"nonparam_sensitivity_{args.split}.csv", index=False)

    # 3. Competing Risks Aalen-Johansen CIF
    cif_rows = []
    for w_name, cr_col in [("main_w0p50", "cr_event"), ("w0p25", "cr_w0p25"), ("w1p00", "cr_w1p00")]:
        for m200_lbl in ["all", "12-13", "13-14", "14+"]:
            sub = ar if m200_lbl == "all" else ar[ar["m200_bin"] == m200_lbl]
            if len(sub) < 20:
                continue
            t_arr = sub["time_gyr"].to_numpy(dtype=np.float64)
            cr_arr = sub[cr_col].to_numpy(dtype=np.int64)
            for cause in (1, 2):
                ajf = AalenJohansenFitter(calculate_variance=False)
                ajf.fit(t_arr, cr_arr, event_of_interest=cause)
                for ti in np.linspace(0.2, 8.0, 40):
                    cif_rows.append({
                        "window": w_name,
                        "m200_bin": m200_lbl,
                        "cause": cause,
                        "t_gyr": float(ti),
                        "cif": float(ajf.predict(ti)),
                    })
    pd.DataFrame(cif_rows).to_csv(RESULTS_DIR / f"competing_risks_cif_{args.split}.csv", index=False)

    print("=== Nonparametric Hazard Summary ===")
    print(sum_df.to_string(index=False))
    print("\n=== Definition Sensitivity Summary ===")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()
