"""Phase 7A: Deep diagnostics on held-out Test — calibration, dynamic AUC(t), permutation importance, and learned conditional hazards."""

from __future__ import annotations

from importlib import import_module
import warnings

from lifelines import KaplanMeierFitter
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import brier_score, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv

from common import DERIVED_DIR, RESULTS_DIR, load_config

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

m07 = import_module("07_train_survival_models")
F1_FEATURES = m07.F1_FEATURES


def main() -> None:
    cfg = load_config()
    seed = int(cfg["splits"]["seed"])

    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    splits = pd.read_parquet(DERIVED_DIR / "split_assignment.parquet")
    df = df.merge(splits[["subfind_id", "split"]], on="subfind_id", how="inner")

    ar = df[~df["pre_quenched"]].copy()
    tr = ar[ar["split"].isin(["train", "val"])].copy()
    te = ar[ar["split"] == "test"].copy()
    assert set(tr["fof_id"]).isdisjoint(set(te["fof_id"]))

    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_tr = prep.fit_transform(tr[F1_FEATURES].to_numpy(dtype=np.float64))
    X_te = prep.transform(te[F1_FEATURES].to_numpy(dtype=np.float64))

    t_tr = tr["time_gyr"].to_numpy(dtype=np.float64)
    e_tr = tr["event_quenched"].to_numpy(dtype=np.int64)
    t_te = te["time_gyr"].to_numpy(dtype=np.float64)
    e_te = te["event_quenched"].to_numpy(dtype=np.int64)

    y_tr = Surv.from_arrays(event=e_tr.astype(bool), time=t_tr)
    y_te = Surv.from_arrays(event=e_te.astype(bool), time=t_te)

    # Fit frozen Discrete-Hazard-HGB and RSF on Train+Val
    bin_edges = np.arange(0.0, 10.5, 0.5)
    X_pp, y_pp = m07.make_person_period(X_tr, t_tr, e_tr, bin_edges)
    dth = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=30, l2_regularization=1.0, random_state=seed
    )
    dth.fit(X_pp, y_pp)

    rsf = RandomSurvivalForest(
        n_estimators=200, min_samples_split=15, min_samples_leaf=8, max_features="sqrt", n_jobs=4, random_state=seed
    )
    rsf.fit(X_tr, y_tr)

    # 1. Time-dependent AUC(t) & Brier(t) at t = 1, 2, 3, 4, 5, 6 Gyr
    t_points = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s_dth, haz_dth = m07.predict_discrete_survival(dth, X_te, bin_edges, t_points)
    sf_rsf = rsf.predict_survival_function(X_te)
    s_rsf = np.clip(np.vstack([fn(t_points) for fn in sf_rsf]), 1e-6, 1.0)

    _, bs_dth = brier_score(y_tr, y_te, s_dth, t_points)
    _, bs_rsf = brier_score(y_tr, y_te, s_rsf, t_points)

    # Dynamic AUC uses risk = 1 - S(t)
    auc_dth, mean_auc_dth = cumulative_dynamic_auc(y_tr, y_te, 1.0 - s_dth, t_points)
    auc_rsf, mean_auc_rsf = cumulative_dynamic_auc(y_tr, y_te, 1.0 - s_rsf, t_points)

    td_rows = []
    for i, t in enumerate(t_points):
        td_rows.append({
            "t_gyr": float(t),
            "auc_dth": float(auc_dth[i]),
            "auc_rsf": float(auc_rsf[i]),
            "brier_dth": float(bs_dth[i]),
            "brier_rsf": float(bs_rsf[i]),
        })
    td_df = pd.DataFrame(td_rows)
    td_df.to_csv(RESULTS_DIR / "test_time_dependent_metrics.csv", index=False)

    # 2. Calibration curves at t = 1, 2, 4, 6 Gyr (predicted S(t) quintiles vs empirical KM S(t))
    cal_rows = []
    for t_idx, t_val in [(0, 1.0), (1, 2.0), (3, 4.0), (5, 6.0)]:
        for mname, s_mat in [("Discrete-Hazard-HGB", s_dth), ("RSF", s_rsf)]:
            p = s_mat[:, t_idx]
            bins = pd.qcut(pd.Series(p).rank(method="first"), q=5, labels=False).to_numpy()
            for q in range(5):
                mask = bins == q
                kmf = KaplanMeierFitter()
                kmf.fit(t_te[mask], event_observed=e_te[mask])
                obs_s = float(kmf.predict(t_val))
                ci = kmf.confidence_interval_survival_function_
                # Nearest index <= t_val
                idx_ci = ci.index.searchsorted(t_val, side="right") - 1
                idx_ci = max(0, min(idx_ci, len(ci) - 1))
                ci_lo = float(ci.iloc[idx_ci, 0])
                ci_hi = float(ci.iloc[idx_ci, 1])
                cal_rows.append({
                    "model": mname,
                    "t_gyr": t_val,
                    "quintile": q + 1,
                    "n": int(mask.sum()),
                    "pred_surv_mean": float(np.mean(p[mask])),
                    "obs_km_surv": obs_s,
                    "obs_ci_lo": ci_lo,
                    "obs_ci_hi": ci_hi,
                })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(RESULTS_DIR / "test_calibration.csv", index=False)

    # 3. Permutation feature importance on Test (IPCW C-index drop for Discrete-Hazard-HGB, 20 repeats)
    tau = 7.0
    eval_grid = np.linspace(0.5, tau, 25)
    s_base, _ = m07.predict_discrete_survival(dth, X_te, bin_edges, eval_grid)
    risk_base = 1.0 - np.mean(s_base, axis=1)
    c_base = float(concordance_index_ipcw(y_tr, y_te, risk_base, tau=tau)[0])

    rng = np.random.default_rng(seed)
    imp_rows = []
    for f_idx, fname in enumerate(F1_FEATURES):
        drops = []
        for _ in range(20):
            X_perm = X_te.copy()
            X_perm[:, f_idx] = rng.permutation(X_perm[:, f_idx])
            s_p, _ = m07.predict_discrete_survival(dth, X_perm, bin_edges, eval_grid)
            c_p = float(concordance_index_ipcw(y_tr, y_te, 1.0 - np.mean(s_p, axis=1), tau=tau)[0])
            drops.append(c_base - c_p)
        imp_rows.append({
            "feature": fname,
            "delta_c_mean": float(np.mean(drops)),
            "delta_c_std": float(np.std(drops)),
        })
    imp_df = pd.DataFrame(imp_rows).sort_values("delta_c_mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(RESULTS_DIR / "test_feature_importance.csv", index=False)

    # 4. Learned conditional hazard curves h(t | x) on Test stratified by host M200 & infall f_gas
    # Convert 0.5-Gyr discrete hazard p_j to instantaneous rate h_j = -ln(1 - p_j) / 0.5 [Gyr^-1]
    dt = 0.5
    h_rate = -np.log(1.0 - np.clip(haz_dth, 1e-6, 1.0 - 1e-6)) / dt
    t_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    te["m200_bin"] = pd.cut(te["log_m200_z0"], bins=[12.0, 13.0, 14.0, 16.0], labels=["12-13", "13-14", "14+"], right=False).astype(str)
    te["fgas_tertile"] = pd.qcut(te["fgas_infall"].rank(method="first"), q=3, labels=["low_fgas", "mid_fgas", "high_fgas"]).astype(str)

    cond_rows = []
    for axis in ("m200_bin", "fgas_tertile"):
        for val in sorted(te[axis].unique()):
            mask = (te[axis] == val).to_numpy()
            if mask.sum() < 15:
                continue
            med_h = np.median(h_rate[mask], axis=0)
            q25_h = np.percentile(h_rate[mask], 25, axis=0)
            q75_h = np.percentile(h_rate[mask], 75, axis=0)
            for j, tm in enumerate(t_mids):
                if tm <= 8.0:
                    cond_rows.append({
                        "axis": axis,
                        "stratum": val,
                        "n": int(mask.sum()),
                        "t_mid_gyr": float(tm),
                        "h_median": float(med_h[j]),
                        "h_q25": float(q25_h[j]),
                        "h_q75": float(q75_h[j]),
                    })
    pd.DataFrame(cond_rows).to_csv(RESULTS_DIR / "test_learned_conditional_hazards.csv", index=False)

    print("=== Time-Dependent Dynamic AUC(t) & Brier(t) on Held-Out Test ===")
    print(td_df.to_string(index=False))
    print(f"Mean dynamic AUC: DTH={mean_auc_dth:.4f}, RSF={mean_auc_rsf:.4f}")
    print("\n=== Permutation Feature Importance (IPCW C-index drop, Discrete-Hazard-HGB) ===")
    print(imp_df.to_string(index=False))
    print("\n=== Calibration Summary (Mean |Pred - Obs| across 5 quintiles) ===")
    cal_df["abs_err"] = np.abs(cal_df["pred_surv_mean"] - cal_df["obs_km_surv"])
    print(cal_df.groupby(["model", "t_gyr"])["abs_err"].mean().unstack().to_string())


if __name__ == "__main__":
    main()
