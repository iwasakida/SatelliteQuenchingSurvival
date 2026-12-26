"""Phase 4B: Train and compare survival models & competing-risks models on Train/Val (strictly no Test peek)."""

from __future__ import annotations

import argparse
import warnings

from lifelines import CoxPHFitter, ExponentialFitter, LogNormalAFTFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.metrics import (
    brier_score,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv

from common import DERIVED_DIR, RESULTS_DIR, load_config

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

F1_FEATURES = [
    "log_mstar_infall",
    "log_m200_infall",
    "log_mstar_over_m200_infall",
    "fgas_infall",
    "log_ssfr_infall",
    "z_infall",
    "r3d_over_r200_infall",
    "vr_over_v200_infall",
    "vt_over_v200_infall",
    "log_mbh_infall",
]


def make_person_period(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    bin_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand survival data into person-period rows for discrete-time hazard modeling."""
    n_bins = len(bin_edges) - 1
    rows_x = []
    rows_y = []
    for i in range(len(times)):
        ti = times[i]
        ei = events[i]
        # Galaxy is at risk in all bins where bin_edges[b] < ti
        last_bin = int(np.searchsorted(bin_edges, ti, side="right")) - 1
        last_bin = min(max(last_bin, 0), n_bins - 1)
        for b in range(last_bin + 1):
            t_mid = 0.5 * (bin_edges[b] + bin_edges[b + 1])
            rows_x.append(np.concatenate([X[i], [t_mid, float(b)]]))
            # Event occurs in last_bin if ei == 1 and ti <= bin_edges[last_bin + 1]
            y_val = 1 if (b == last_bin and ei == 1 and ti <= bin_edges[b + 1]) else 0
            rows_y.append(y_val)
    return np.asarray(rows_x, dtype=np.float64), np.asarray(rows_y, dtype=np.int64)


def predict_discrete_survival(
    clf: HistGradientBoostingClassifier,
    X: np.ndarray,
    bin_edges: np.ndarray,
    eval_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S(eval_times), discrete_hazards_on_bins) for each row of X."""
    n = len(X)
    n_bins = len(bin_edges) - 1
    hazards = np.zeros((n, n_bins), dtype=np.float64)
    for b in range(n_bins):
        t_mid = 0.5 * (bin_edges[b] + bin_edges[b + 1])
        Xb = np.column_stack([X, np.full(n, t_mid), np.full(n, float(b))])
        hazards[:, b] = np.clip(clf.predict_proba(Xb)[:, 1], 1e-6, 1.0 - 1e-6)
    surv_edges = np.ones((n, n_bins + 1), dtype=np.float64)
    surv_edges[:, 1:] = np.cumprod(1.0 - hazards, axis=1)

    # Linear interpolation on log-survival (piecewise constant hazard within each bin)
    surv_eval = np.zeros((n, len(eval_times)), dtype=np.float64)
    for i in range(n):
        surv_eval[i] = np.interp(eval_times, bin_edges, surv_edges[i])
    return np.clip(surv_eval, 1e-6, 1.0), hazards


def cluster_bootstrap_metrics(
    y_train: np.ndarray,
    y_eval: np.ndarray,
    fof_eval: np.ndarray,
    risk_scores: dict[str, np.ndarray],
    surv_preds: dict[str, np.ndarray],
    eval_times: np.ndarray,
    n_boot: int = 500,
    seed: int = 20261225,
) -> pd.DataFrame:
    """Compute point estimates and FoF-group cluster bootstrap 95% CIs for C-index and IBS."""
    tau = float(eval_times[-1])
    unique_fofs = np.unique(fof_eval)
    fof_to_idx = {f: np.where(fof_eval == f)[0] for f in unique_fofs}

    # Point estimates
    pts = {}
    for name in risk_scores:
        c_val = float(concordance_index_ipcw(y_train, y_eval, risk_scores[name], tau=tau)[0])
        ibs_val = float(integrated_brier_score(y_train, y_eval, surv_preds[name], eval_times))
        _, bs_t = brier_score(y_train, y_eval, surv_preds[name], eval_times)
        pts[name] = {"c_index": c_val, "ibs": ibs_val, "bs_t": bs_t}

    # Bootstrap
    rng = np.random.default_rng(seed)
    boot_c = {name: [] for name in risk_scores}
    boot_ibs = {name: [] for name in risk_scores}

    for _ in range(n_boot):
        sampled_fofs = rng.choice(unique_fofs, size=len(unique_fofs), replace=True)
        idx = np.concatenate([fof_to_idx[f] for f in sampled_fofs])
        yb = y_eval[idx]
        if yb["event"].sum() < 5 or (yb["time"].max() <= eval_times[-1]):
            continue
        for name in risk_scores:
            try:
                cb = float(concordance_index_ipcw(y_train, yb, risk_scores[name][idx], tau=tau)[0])
                ib = float(integrated_brier_score(y_train, yb, surv_preds[name][idx], eval_times))
                if np.isfinite(cb) and np.isfinite(ib):
                    boot_c[name].append(cb)
                    boot_ibs[name].append(ib)
            except Exception:
                continue

    rows = []
    base_name = "Baseline-Exp"
    for name in risk_scores:
        bc = np.asarray(boot_c[name])
        bi = np.asarray(boot_ibs[name])
        # Paired delta vs Baseline-Exp
        n_pair = min(len(bc), len(boot_c[base_name]))
        dc = bc[:n_pair] - np.asarray(boot_c[base_name])[:n_pair]
        di = bi[:n_pair] - np.asarray(boot_ibs[base_name])[:n_pair]
        rows.append({
            "model": name,
            "c_index": pts[name]["c_index"],
            "c_ci_lo": float(np.percentile(bc, 2.5)) if len(bc) else np.nan,
            "c_ci_hi": float(np.percentile(bc, 97.5)) if len(bc) else np.nan,
            "ibs": pts[name]["ibs"],
            "ibs_ci_lo": float(np.percentile(bi, 2.5)) if len(bi) else np.nan,
            "ibs_ci_hi": float(np.percentile(bi, 97.5)) if len(bi) else np.nan,
            "delta_c_vs_exp": pts[name]["c_index"] - pts[base_name]["c_index"],
            "delta_c_ci_lo": float(np.percentile(dc, 2.5)) if len(dc) else np.nan,
            "delta_c_ci_hi": float(np.percentile(dc, 97.5)) if len(dc) else np.nan,
            "delta_ibs_vs_exp": pts[name]["ibs"] - pts[base_name]["ibs"],
            "delta_ibs_ci_lo": float(np.percentile(di, 2.5)) if len(di) else np.nan,
            "delta_ibs_ci_hi": float(np.percentile(di, 97.5)) if len(di) else np.nan,
        })
    return pd.DataFrame(rows)


def fit_and_evaluate_suite(
    tr: pd.DataFrame,
    ev: pd.DataFrame,
    features: list[str],
    eval_times: np.ndarray,
    n_boot: int = 500,
    seed: int = 20261225,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_tr = prep.fit_transform(tr[features].to_numpy(dtype=np.float64))
    X_ev = prep.transform(ev[features].to_numpy(dtype=np.float64))

    t_tr = tr["time_gyr"].to_numpy(dtype=np.float64)
    e_tr = tr["event_quenched"].to_numpy(dtype=np.int64)
    t_ev = ev["time_gyr"].to_numpy(dtype=np.float64)
    e_ev = ev["event_quenched"].to_numpy(dtype=np.int64)

    y_tr = Surv.from_arrays(event=e_tr.astype(bool), time=t_tr)
    y_ev = Surv.from_arrays(event=e_ev.astype(bool), time=t_ev)

    risk_scores: dict[str, np.ndarray] = {}
    surv_preds: dict[str, np.ndarray] = {}
    diagnostics: dict = {}

    # 1. Baseline-Exp (unconditional constant hazard)
    expf = ExponentialFitter()
    expf.fit(t_tr, event_observed=e_tr)
    s_exp_1d = np.array([float(expf.predict(t)) for t in eval_times])
    surv_preds["Baseline-Exp"] = np.tile(s_exp_1d, (len(ev), 1))
    risk_scores["Baseline-Exp"] = np.zeros(len(ev), dtype=np.float64)

    # Prepare lifelines DataFrames
    df_tr_ll = pd.DataFrame(X_tr, columns=features)
    df_tr_ll["time"] = t_tr
    df_tr_ll["event"] = e_tr
    df_ev_ll = pd.DataFrame(X_ev, columns=features)

    # 2. Baseline-WeibullAFT
    waft = WeibullAFTFitter(penalizer=0.05)
    waft.fit(df_tr_ll, duration_col="time", event_col="event")
    s_waft = waft.predict_survival_function(df_ev_ll, times=eval_times).T.to_numpy()
    surv_preds["Weibull-AFT"] = np.clip(s_waft, 1e-6, 1.0)
    risk_scores["Weibull-AFT"] = -waft.predict_median(df_ev_ll).to_numpy(dtype=np.float64)

    # 3. LogNormal-AFT (non-monotone delayed-then-rapid hazard!)
    lnaft = LogNormalAFTFitter(penalizer=0.05)
    lnaft.fit(df_tr_ll, duration_col="time", event_col="event")
    s_ln = lnaft.predict_survival_function(df_ev_ll, times=eval_times).T.to_numpy()
    surv_preds["LogNormal-AFT"] = np.clip(s_ln, 1e-6, 1.0)
    risk_scores["LogNormal-AFT"] = -lnaft.predict_median(df_ev_ll).to_numpy(dtype=np.float64)

    # 4. Cox-PH + Schoenfeld proportional hazards test
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_tr_ll, duration_col="time", event_col="event")
    s_cph = cph.predict_survival_function(df_ev_ll, times=eval_times).T.to_numpy()
    surv_preds["Cox-PH"] = np.clip(s_cph, 1e-6, 1.0)
    risk_scores["Cox-PH"] = cph.predict_partial_hazard(df_ev_ll).to_numpy(dtype=np.float64)
    try:
        ph_res = proportional_hazard_test(cph, df_tr_ll, time_transform="rank")
        diagnostics["ph_test"] = ph_res.summary.reset_index()
    except Exception as exc:
        diagnostics["ph_test_error"] = str(exc)

    # 5. Random Survival Forest
    rsf = RandomSurvivalForest(
        n_estimators=200,
        min_samples_split=15,
        min_samples_leaf=8,
        max_features="sqrt",
        n_jobs=4,
        random_state=seed,
    )
    rsf.fit(X_tr, y_tr)
    risk_scores["RSF"] = rsf.predict(X_ev)
    sf_rsf = rsf.predict_survival_function(X_ev)
    surv_preds["RSF"] = np.clip(np.vstack([fn(eval_times) for fn in sf_rsf]), 1e-6, 1.0)

    # 6. Gradient Boosted Survival Analysis
    gbsa = GradientBoostingSurvivalAnalysis(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=15,
        subsample=0.8,
        random_state=seed,
    )
    gbsa.fit(X_tr, y_tr)
    risk_scores["GBSA"] = gbsa.predict(X_ev)
    sf_gbsa = gbsa.predict_survival_function(X_ev)
    surv_preds["GBSA"] = np.clip(np.vstack([fn(eval_times) for fn in sf_gbsa]), 1e-6, 1.0)

    # 7. Discrete-Time Hazard (HistGradientBoosting on 0.5 Gyr bins — non-proportional hazard!)
    bin_edges = np.arange(0.0, 10.5, 0.5)
    X_pp, y_pp = make_person_period(X_tr, t_tr, e_tr, bin_edges)
    dth = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=seed,
    )
    dth.fit(X_pp, y_pp)
    s_dth, haz_dth = predict_discrete_survival(dth, X_ev, bin_edges, eval_times)
    surv_preds["Discrete-Hazard-HGB"] = s_dth
    # Risk score = 1 - mean survival over eval_times (higher = faster quenching)
    risk_scores["Discrete-Hazard-HGB"] = 1.0 - np.mean(s_dth, axis=1)
    diagnostics["dth_bin_edges"] = bin_edges
    diagnostics["dth_hazards_eval"] = haz_dth

    metrics_df = cluster_bootstrap_metrics(
        y_train=y_tr,
        y_eval=y_ev,
        fof_eval=ev["fof_id"].to_numpy(dtype=np.int64),
        risk_scores=risk_scores,
        surv_preds=surv_preds,
        eval_times=eval_times,
        n_boot=n_boot,
        seed=seed,
    )
    return metrics_df, surv_preds, risk_scores, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["splits"]["seed"])
    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    splits = pd.read_parquet(DERIVED_DIR / "split_assignment.parquet")
    df = df.merge(splits[["subfind_id", "split"]], on="subfind_id", how="inner")

    # STRICT TEST GUARD: Phase 4B uses ONLY train and val!
    assert "test" in set(df["split"]), "Missing test split"
    ar = df[~df["pre_quenched"]].copy()
    tr = ar[ar["split"] == "train"].copy()
    va = ar[ar["split"] == "val"].copy()
    assert set(tr["fof_id"]).isdisjoint(set(va["fof_id"])), "FoF leak!"

    t_max_eval = min(float(tr["time_gyr"].quantile(0.92)), float(va["time_gyr"].quantile(0.92)), 7.5)
    eval_times = np.linspace(0.5, t_max_eval, 30)

    print(f"Train at-risk: {len(tr)} ({tr['fof_id'].nunique()} FoF), Val at-risk: {len(va)} ({va['fof_id'].nunique()} FoF)")
    print(f"Eval times: [{eval_times[0]:.2f}, {eval_times[-1]:.2f}] Gyr ({len(eval_times)} grid points)")

    metrics_df, surv_preds, _, diag = fit_and_evaluate_suite(
        tr=tr, ev=va, features=F1_FEATURES, eval_times=eval_times, n_boot=args.n_boot, seed=seed
    )
    metrics_df.to_csv(RESULTS_DIR / "val_model_comparison.csv", index=False)
    print("\n=== Validation Model Comparison (F1: 3D + Infall Features) ===")
    print(metrics_df.to_string(index=False))

    if "ph_test" in diag:
        diag["ph_test"].to_csv(RESULTS_DIR / "val_cox_ph_schoenfeld.csv", index=False)
        n_viol = int((diag["ph_test"]["p"] < 0.05).sum())
        print(f"\nCox PH Schoenfeld test: {n_viol}/{len(diag['ph_test'])} covariates violate PH (p < 0.05)")

    # Save discrete hazard curves predicted on Val for plotting
    np.savez(
        DERIVED_DIR / "val_f1_predictions.npz",
        eval_times=eval_times,
        subfind_id=va["subfind_id"].to_numpy(),
        fof_id=va["fof_id"].to_numpy(),
        time_gyr=va["time_gyr"].to_numpy(),
        event_quenched=va["event_quenched"].to_numpy(),
        log_m200_infall=va["log_m200_infall"].to_numpy(),
        log_mstar_infall=va["log_mstar_infall"].to_numpy(),
        dth_bin_edges=diag["dth_bin_edges"],
        dth_hazards=diag["dth_hazards_eval"],
        **{f"surv_{k.replace('-', '_')}": v for k, v in surv_preds.items()},
    )

    # Cause-specific competing risks evaluation on Val (k=1 environmental vs k=2 merger-associated)
    cr_rows = []
    for cause, cname in [(1, "environmental"), (2, "merger_associated")]:
        tr_c = tr.copy()
        va_c = va.copy()
        tr_c["event_quenched"] = (tr_c["cr_event"] == cause).astype(int)
        va_c["event_quenched"] = (va_c["cr_event"] == cause).astype(int)
        if tr_c["event_quenched"].sum() < 15 or va_c["event_quenched"].sum() < 5:
            cr_rows.append({"cause": cname, "n_train_ev": int(tr_c["event_quenched"].sum()), "n_val_ev": int(va_c["event_quenched"].sum()), "status": "too_few_events"})
            continue
        m_c, _, _, _ = fit_and_evaluate_suite(
            tr=tr_c, ev=va_c, features=F1_FEATURES, eval_times=eval_times, n_boot=min(200, args.n_boot), seed=seed
        )
        m_c.insert(0, "cause", cname)
        cr_rows.append(m_c)

    cr_frames = [x for x in cr_rows if isinstance(x, pd.DataFrame)]
    if cr_frames:
        cr_df = pd.concat(cr_frames, ignore_index=True)
        cr_df.to_csv(RESULTS_DIR / "val_competing_risks.csv", index=False)
        print("\n=== Validation Cause-Specific Competing Risks ===")
        print(cr_df[["cause", "model", "c_index", "ibs"]].to_string(index=False))


if __name__ == "__main__":
    main()
