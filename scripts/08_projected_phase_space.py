"""Phase 5: Projected Phase Space (PPS) degradation experiment (F1 -> F2 -> F3) and frozen Test evaluation."""

from __future__ import annotations

import argparse
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from common import DERIVED_DIR, RESULTS_DIR, load_config

m07 = import_module("07_train_survival_models")

F1_FEATURES = m07.F1_FEATURES
F2_FEATURES = [
    "log_mstar_inrad_z0",
    "log_m200_z0",
    "r3d_over_r200_z0",
    "v3d_over_v200_z0",
]
F3_FEATURES = [
    "log_mstar_inrad_z0",
    "log_m200_z0",
    "r_proj_over_r200",
    "abs_dv_over_sigma",
]


def add_orthogonal_projections(df: pd.DataFrame, h0_kms_mpc: float = 67.74) -> pd.DataFrame:
    """
    Create 3 orthogonal line-of-sight projections (x, y, z) per satellite.
    Includes Hubble flow H0 * delta_los (pkpc -> Mpc).
    Uses V200 / sqrt(2) as 1D halo velocity dispersion proxy sigma_1D (matching Virial scaling).
    """
    frames = []
    sigma_1d = np.maximum(df["v200_kms_z0"].to_numpy(dtype=np.float64) / np.sqrt(2.0), 10.0)
    r200 = np.maximum(df["r200_pkpc_z0"].to_numpy(dtype=np.float64), 1.0)

    proj_defs = [
        ("los_z", "dx_pkpc_z0", "dy_pkpc_z0", "dz_pkpc_z0", "dvz_kms_z0"),
        ("los_y", "dx_pkpc_z0", "dz_pkpc_z0", "dy_pkpc_z0", "dvy_kms_z0"),
        ("los_x", "dy_pkpc_z0", "dz_pkpc_z0", "dx_pkpc_z0", "dvx_kms_z0"),
    ]
    for los_name, px, py, plos, vlos in proj_defs:
        sub = df.copy()
        r_proj = np.hypot(sub[px].to_numpy(dtype=np.float64), sub[py].to_numpy(dtype=np.float64))
        dv_los = sub[vlos].to_numpy(dtype=np.float64) + h0_kms_mpc * (sub[plos].to_numpy(dtype=np.float64) / 1000.0)
        sub["los_axis"] = los_name
        sub["r_proj_over_r200"] = r_proj / r200
        sub["abs_dv_over_sigma"] = np.abs(dv_los) / sigma_1d
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def eval_pps_quenched_classifier(
    tr_all: pd.DataFrame,
    ev_all: pd.DataFrame,
    seed: int = 20261225,
) -> tuple[dict, pd.DataFrame]:
    """Train a classifier predicting z=0 quenched probability from F3 (PPS + M*, M200) for DESI comparison."""
    X_tr = tr_all[F3_FEATURES].to_numpy(dtype=np.float64)
    y_tr = tr_all["quenched_z0"].to_numpy(dtype=np.int64)
    X_ev = ev_all[F3_FEATURES].to_numpy(dtype=np.float64)
    y_ev = ev_all["quenched_z0"].to_numpy(dtype=np.int64)

    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=30, l2_regularization=1.0, random_state=seed
    )
    clf.fit(X_tr, y_tr)
    p_ev = clf.predict_proba(X_ev)[:, 1]
    metrics = {
        "n_eval_rows": len(ev_all),
        "auroc": float(roc_auc_score(y_ev, p_ev)),
        "brier": float(brier_score_loss(y_ev, p_ev)),
        "mean_pred_qfrac": float(np.mean(p_ev)),
        "obs_qfrac": float(np.mean(y_ev)),
    }
    pred_df = ev_all[["subfind_id", "fof_id", "los_axis", "log_mstar_inrad_z0", "log_m200_z0", "r_proj_over_r200", "abs_dv_over_sigma", "quenched_z0"]].copy()
    pred_df["pred_p_quenched"] = p_ev
    return metrics, pred_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-split", default="val", choices=["val", "test"])
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["splits"]["seed"])
    h0 = float(cfg["simulation"]["cosmology"]["H0"])

    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    splits = pd.read_parquet(DERIVED_DIR / "split_assignment.parquet")
    df = df.merge(splits[["subfind_id", "split"]], on="subfind_id", how="inner")

    if args.eval_split == "val":
        tr_base = df[df["split"] == "train"].copy()
        ev_base = df[df["split"] == "val"].copy()
    else:
        # Final frozen Test evaluation: train on Train+Val, evaluate once on held-out Test!
        tr_base = df[df["split"].isin(["train", "val"])].copy()
        ev_base = df[df["split"] == "test"].copy()

    assert set(tr_base["fof_id"]).isdisjoint(set(ev_base["fof_id"])), "FoF leak!"

    # At-risk cohorts for survival degradation F1 -> F2 -> F3
    tr_ar = tr_base[~tr_base["pre_quenched"]].copy()
    ev_ar = ev_base[~ev_base["pre_quenched"]].copy()

    # For F3 survival, use los_z (1 view per galaxy so sample size and censoring weights match F1/F2 exactly)
    tr_ar_pps = add_orthogonal_projections(tr_ar, h0)
    ev_ar_pps = add_orthogonal_projections(ev_ar, h0)
    tr_ar_1los = tr_ar_pps[tr_ar_pps["los_axis"] == "los_z"].copy()
    ev_ar_1los = ev_ar_pps[ev_ar_pps["los_axis"] == "los_z"].copy()

    t_max_eval = min(float(tr_ar["time_gyr"].quantile(0.92)), float(ev_ar["time_gyr"].quantile(0.92)), 7.5)
    eval_times = np.linspace(0.5, t_max_eval, 30)

    all_metrics = []
    for fset_name, feats, tr_df, ev_df in [
        ("F1_3D_infall", F1_FEATURES, tr_ar, ev_ar),
        ("F2_3D_z0", F2_FEATURES, tr_ar, ev_ar),
        ("F3_PPS_z0", F3_FEATURES, tr_ar_1los, ev_ar_1los),
    ]:
        print(f"\n--- Running {fset_name} on eval_split={args.eval_split} ---", flush=True)
        mdf, surv_preds, _, diag = m07.fit_and_evaluate_suite(
            tr=tr_df, ev=ev_df, features=feats, eval_times=eval_times, n_boot=args.n_boot, seed=seed
        )
        mdf.insert(0, "feature_set", fset_name)
        all_metrics.append(mdf)
        print(mdf[["feature_set", "model", "c_index", "c_ci_lo", "c_ci_hi", "ibs"]].to_string(index=False))

        if args.eval_split == "test" and fset_name == "F1_3D_infall":
            np.savez(
                DERIVED_DIR / "test_f1_predictions.npz",
                eval_times=eval_times,
                subfind_id=ev_df["subfind_id"].to_numpy(),
                fof_id=ev_df["fof_id"].to_numpy(),
                time_gyr=ev_df["time_gyr"].to_numpy(),
                event_quenched=ev_df["event_quenched"].to_numpy(),
                log_m200_infall=ev_df["log_m200_infall"].to_numpy(),
                log_mstar_infall=ev_df["log_mstar_infall"].to_numpy(),
                dth_bin_edges=diag["dth_bin_edges"],
                dth_hazards=diag["dth_hazards_eval"],
                **{f"surv_{k.replace('-', '_')}": v for k, v in surv_preds.items()},
            )

    out_df = pd.concat(all_metrics, ignore_index=True)
    out_name = "pps_degradation_val.csv" if args.eval_split == "val" else "test_final_metrics.csv"
    out_df.to_csv(RESULTS_DIR / out_name, index=False)

    # Also evaluate z=0 quenched fraction classifier on all 3 orthogonal projections (including pre-quenched, matching observations!)
    tr_all_pps = add_orthogonal_projections(tr_base, h0)
    ev_all_pps = add_orthogonal_projections(ev_base, h0)
    q_metrics, q_pred_df = eval_pps_quenched_classifier(tr_all_pps, ev_all_pps, seed=seed)
    q_pred_df.to_parquet(DERIVED_DIR / f"tng_pps_quenched_pred_{args.eval_split}.parquet", index=False)
    pd.DataFrame([q_metrics]).to_csv(RESULTS_DIR / f"tng_pps_quenched_metrics_{args.eval_split}.csv", index=False)
    print(f"\n=== TNG PPS z=0 Quenched Classifier ({args.eval_split}) ===")
    print(q_metrics)


if __name__ == "__main__":
    main()
