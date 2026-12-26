"""Phase 2: Extract satellite infall times, quenching times, censoring, and competing risks from SubLink MPBs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from common import (
    DERIVED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    load_config,
    load_snapshot_times,
    periodic_delta,
)

G_KPC_KMS2_MSUN = 4.30091e-6  # Gravitational constant in kpc * (km/s)^2 / Msun


def compute_log_ssfr(sfr: np.ndarray, mstar: np.ndarray, floor: float = -13.0) -> np.ndarray:
    sfr = np.asarray(sfr, dtype=np.float64)
    mstar = np.asarray(mstar, dtype=np.float64)
    out = np.full_like(sfr, floor, dtype=np.float64)
    pos = (sfr > 0.0) & (mstar > 0.0)
    out[pos] = np.maximum(np.log10(sfr[pos] / mstar[pos]), floor)
    return out


def find_quench_index(
    log_ssfr: np.ndarray,
    infall_idx: int,
    threshold: float = -11.0,
    consec: int = 2,
) -> tuple[int | None, bool]:
    """
    Given chronological arrays (oldest -> z=0) and infall_idx:
    Returns (quench_idx, is_pre_quenched).
    - Pre-quenched if log_ssfr[infall_idx] < threshold.
    - Otherwise searches j > infall_idx for the first index where log_ssfr stays
      < threshold for `consec` consecutive snapshots (or at the final z=0 snapshot)
      AND remains quenched at z=0 (to filter transient dips / rejuvenation).
    """
    n = len(log_ssfr)
    if infall_idx < 0 or infall_idx >= n:
        return None, False
    if log_ssfr[infall_idx] < threshold:
        return None, True

    # Must be quenched at z=0 to count as permanent quenching (otherwise censored / rejuvenated)
    if log_ssfr[-1] >= threshold:
        return None, False

    # Walk forward from infall_idx + 1 to find first sustained quenching
    for j in range(infall_idx + 1, n):
        if log_ssfr[j] < threshold:
            end = min(j + consec, n)
            if np.all(log_ssfr[j:end] < threshold):
                return j, False
    return None, False


def classify_competing_risk(
    event_quenched: int,
    t_quench_gyr: float,
    merger_times_gyr: list[float],
    window_gyr: float = 0.5,
) -> int:
    """
    0 = right-censored
    1 = environmental quenching (no merger within +-window_gyr of t_quench)
    2 = merger-associated quenching (Major or Minor merger within +-window_gyr of t_quench)
    """
    if event_quenched == 0 or not np.isfinite(t_quench_gyr):
        return 0
    for tm in merger_times_gyr:
        if np.isfinite(tm) and abs(t_quench_gyr - tm) <= window_gyr:
            return 2
    return 1


def extract_infall_indices(
    snaps: np.ndarray,
    is_sat: np.ndarray,
    log_m200: np.ndarray,
    r3d_over_r200: np.ndarray,
    same_host_fof: np.ndarray | None,
    min_log_m200: float = 12.0,
) -> dict[str, int | None]:
    """
    Arrays must be sorted chronologically (ascending SnapNum, ending at z=0).
    Returns indices for:
      - infall_host: first snapshot sharing the z=0 host FoF (or r3d < R200 of host if host matched)
      - infall_any: first snapshot being a satellite in ANY halo with log_m200 >= min_log_m200
      - infall_last: last crossing into r3d_over_r200 < 1.0 (for splashback sensitivity)
    """
    n = len(snaps)
    in_any = is_sat & (log_m200 >= min_log_m200)
    any_idxs = np.where(in_any)[0]
    idx_any = int(any_idxs[0]) if len(any_idxs) > 0 else None

    if same_host_fof is not None:
        in_host = is_sat & same_host_fof
        host_idxs = np.where(in_host)[0]
        idx_host = int(host_idxs[0]) if len(host_idxs) > 0 else idx_any
    else:
        idx_host = idx_any

    # Last crossing into r3d < R200 (while satellite)
    inside_r200 = is_sat & np.isfinite(r3d_over_r200) & (r3d_over_r200 <= 1.0)
    if same_host_fof is not None:
        inside_r200 = inside_r200 & same_host_fof
    idx_last = idx_host
    if np.any(inside_r200):
        # Find last False -> True transition (or first True if always inside)
        in_idx = np.where(inside_r200)[0]
        transitions = [i for i in in_idx if i == 0 or not inside_r200[i - 1]]
        if transitions:
            idx_last = int(transitions[-1])

    return {
        "infall_host": idx_host,
        "infall_any": idx_any,
        "infall_last": idx_last,
    }


def load_central_grnr_map(mpb_path: Path) -> dict[int, int]:
    """Return {snap: SubhaloGrNr} for a host central's MPB."""
    if not mpb_path.exists():
        return {}
    with h5py.File(mpb_path, "r") as hf:
        snaps = hf["SnapNum"][:]
        grnrs = hf["SubhaloGrNr"][:]
    return {int(s): int(g) for s, g in zip(snaps, grnrs)}


def process_single_satellite(
    row: pd.Series,
    mpb_path: Path,
    central_grnr_map: dict[int, int],
    snap_age_map: dict[int, float],
    snap_z_map: dict[int, float],
    cfg: dict,
) -> dict[str, Any] | None:
    if not mpb_path.exists():
        return None

    h = float(cfg["simulation"]["cosmology"]["h"])
    box = float(cfg["simulation"]["box_size_ckpc_h"])
    min_log_m200 = float(cfg["selection"]["min_log_m200_msun"])
    ssfr_floor = float(cfg["survival"]["ssfr_zero_floor"])
    thresh_main = float(cfg["survival"]["quench_log_ssfr_threshold"])
    consec = int(cfg["survival"]["quench_consecutive_snaps"])
    cr_win = float(cfg["survival"]["competing_risk_merger_window_gyr"])

    with h5py.File(mpb_path, "r") as hf:
        snaps = hf["SnapNum"][:].astype(np.int32)
        order = np.argsort(snaps)  # chronological: oldest -> z=0
        snaps = snaps[order]
        subfind_ids = hf["SubfindID"][:][order].astype(np.int64)
        grnrs = hf["SubhaloGrNr"][:][order].astype(np.int64)
        g_first = hf["GroupFirstSub"][:][order].astype(np.int64)
        g_m200 = hf["Group_M_Crit200"][:][order].astype(np.float64) * 1e10 / h
        g_r200_ckpc_h = hf["Group_R_Crit200"][:][order].astype(np.float64)
        g_pos = hf["GroupPos"][:][order].astype(np.float64)
        g_vel = hf["GroupVel"][:][order].astype(np.float64)
        s_pos = hf["SubhaloPos"][:][order].astype(np.float64)
        s_vel = hf["SubhaloVel"][:][order].astype(np.float64)
        s_mtype = hf["SubhaloMassType"][:][order].astype(np.float64) * 1e10 / h
        s_mtype_inrad = hf["SubhaloMassInRadType"][:][order].astype(np.float64) * 1e10 / h
        s_sfr = hf["SubhaloSFR"][:][order].astype(np.float64)
        s_sfr_inrad = hf["SubhaloSFRinRad"][:][order].astype(np.float64)
        s_mbh = hf["SubhaloBHMass"][:][order].astype(np.float64) * 1e10 / h

    if len(snaps) < 2 or snaps[-1] != 99:
        return None

    ages = np.array([snap_age_map[int(s)] for s in snaps], dtype=np.float64)
    redshifts = np.array([snap_z_map[int(s)] for s in snaps], dtype=np.float64)
    scale_factors = 1.0 / (1.0 + redshifts)
    t0 = float(snap_age_map[99])

    is_sat = (g_first >= 0) & (subfind_ids != g_first)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_m200 = np.where(g_m200 > 0, np.log10(g_m200), np.nan)

    dpos_ckpc_h = periodic_delta(s_pos, g_pos, box_size=box)
    r3d_ckpc_h = np.linalg.norm(dpos_ckpc_h, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r3d_over_r200 = np.where(g_r200_ckpc_h > 0, r3d_ckpc_h / g_r200_ckpc_h, np.nan)

    same_host_fof = None
    if central_grnr_map:
        same_host_fof = np.array(
            [central_grnr_map.get(int(s), -999) == int(g) for s, g in zip(snaps, grnrs)],
            dtype=bool,
        )

    infall_idxs = extract_infall_indices(
        snaps=snaps,
        is_sat=is_sat,
        log_m200=log_m200,
        r3d_over_r200=r3d_over_r200,
        same_host_fof=same_host_fof,
        min_log_m200=min_log_m200,
    )
    i_host = infall_idxs["infall_host"]
    if i_host is None:
        return None

    mstar_inrad = s_mtype_inrad[:, 4]
    mstar_tot = s_mtype[:, 4]
    mgas_tot = s_mtype[:, 0]
    log_ssfr_inrad = compute_log_ssfr(s_sfr_inrad, mstar_inrad, floor=ssfr_floor)
    log_ssfr_tot = compute_log_ssfr(s_sfr, mstar_tot, floor=ssfr_floor)

    # Merger times from Snap 99 Merger History catalog
    merger_times = []
    for col in ("snap_last_major_merger", "snap_last_minor_merger"):
        if col in row and pd.notna(row[col]):
            msnap = int(row[col])
            if 0 <= msnap <= 99:
                merger_times.append(float(snap_age_map[msnap]))

    def build_outcome(
        infall_i: int | None,
        ssfr_arr: np.ndarray,
        thresh: float,
        snap_shift: int = 0,
    ) -> dict[str, Any]:
        if infall_i is None:
            return {"pre_quenched": np.nan, "event": np.nan, "time_gyr": np.nan, "t_quench_gyr": np.nan}
        ii = int(np.clip(infall_i + snap_shift, 0, len(snaps) - 1))
        t_inf = float(ages[ii])
        q_idx, pre_q = find_quench_index(ssfr_arr, ii, threshold=thresh, consec=consec)
        if pre_q:
            return {"pre_quenched": True, "event": 0, "time_gyr": 0.0, "t_quench_gyr": np.nan}
        if q_idx is not None:
            t_q = float(ages[q_idx])
            return {"pre_quenched": False, "event": 1, "time_gyr": max(t_q - t_inf, 1e-4), "t_quench_gyr": t_q}
        return {"pre_quenched": False, "event": 0, "time_gyr": max(t0 - t_inf, 1e-4), "t_quench_gyr": np.nan}

    main_out = build_outcome(i_host, log_ssfr_inrad, thresh_main, snap_shift=0)

    # Physical velocities at infall (GroupVel is in km/s/a in TNG! SubhaloVel is in km/s)
    # Wait: TNG spec: SubhaloVel is peculiar velocity [km/s], GroupVel is [km/s/a], so peculiar GroupVel = GroupVel * a!
    v_rel_all = s_vel - g_vel * scale_factors[:, None]
    r_pkpc_all = dpos_ckpc_h * scale_factors[:, None] / h
    r_norm_all = np.linalg.norm(r_pkpc_all, axis=1)
    r200_pkpc_all = g_r200_ckpc_h * scale_factors / h
    v200_all = np.where(
        (g_m200 > 0) & (r200_pkpc_all > 0),
        np.sqrt(G_KPC_KMS2_MSUN * g_m200 / np.maximum(r200_pkpc_all, 1e-6)),
        np.nan,
    )

    # Radial & tangential velocity at infall
    r_vec = r_pkpc_all[i_host]
    v_vec = v_rel_all[i_host]
    r_mag = float(r_norm_all[i_host])
    if r_mag > 1e-6:
        vr = float(np.dot(v_vec, r_vec) / r_mag)
        vt = float(np.linalg.norm(v_vec - vr * (r_vec / r_mag)))
    else:
        vr, vt = 0.0, float(np.linalg.norm(v_vec))
    v200_inf = float(v200_all[i_host]) if np.isfinite(v200_all[i_host]) and v200_all[i_host] > 0 else np.nan

    # Post-infall pericenter
    r_post = r3d_over_r200[i_host:]
    r_peri = float(np.nanmin(r_post)) if np.any(np.isfinite(r_post)) else np.nan
    n_splash = int(np.sum((r_post[:-1] <= 1.0) & (r_post[1:] > 1.0))) if len(r_post) > 1 else 0

    # Pre-infall features (at i_host)
    mstar_inf = float(mstar_tot[i_host])
    mgas_inf = float(mgas_tot[i_host])
    fgas_inf = mgas_inf / max(mgas_inf + mstar_inf, 1e-30)
    log_mstar_inf = np.log10(mstar_inf) if mstar_inf > 0 else np.nan
    log_m200_inf = float(log_m200[i_host])
    log_mbh_inf = np.log10(s_mbh[i_host]) if s_mbh[i_host] > 0 else 0.0

    # Rejuvenation check: quenched at some snap > i_host, but star-forming at z=0
    rejuvenated = bool(
        (not main_out["pre_quenched"])
        and (log_ssfr_inrad[-1] >= thresh_main)
        and np.any(log_ssfr_inrad[i_host + 1 :] < thresh_main)
    )

    cr_main = classify_competing_risk(int(main_out["event"]), float(main_out["t_quench_gyr"]), merger_times, cr_win)

    rec: dict[str, Any] = {
        "subfind_id": int(row["subfind_id"]),
        "fof_id": int(row["fof_id"]),
        "host_central_id": int(row["host_central_id"]),
        # Main survival outcome
        "snap_infall_host": int(snaps[i_host]),
        "t_infall_gyr": float(ages[i_host]),
        "z_infall": float(redshifts[i_host]),
        "pre_quenched": bool(main_out["pre_quenched"]),
        "event_quenched": int(main_out["event"]),
        "time_gyr": float(main_out["time_gyr"]),
        "t_quench_gyr": float(main_out["t_quench_gyr"]),
        "cr_event": int(cr_main),
        "rejuvenated": rejuvenated,
        "n_splashback": n_splash,
        # Infall physical features (F1)
        "log_mstar_infall": float(log_mstar_inf),
        "log_m200_infall": float(log_m200_inf),
        "log_mstar_over_m200_infall": float(log_mstar_inf - log_m200_inf),
        "fgas_infall": float(fgas_inf),
        "log_ssfr_infall": float(log_ssfr_inrad[i_host]),
        "log_mbh_infall": float(log_mbh_inf),
        "r3d_over_r200_infall": float(r3d_over_r200[i_host]),
        "vr_over_v200_infall": float(vr / v200_inf) if np.isfinite(v200_inf) else np.nan,
        "vt_over_v200_infall": float(vt / v200_inf) if np.isfinite(v200_inf) else np.nan,
        "r_peri_over_r200": float(r_peri),
        # z=0 features (F2 / F3 base — read from row if present, else directly from MPB snap 99!)
        "log_mstar_tot_z0": float(row["log_mstar_tot_z0"]) if "log_mstar_tot_z0" in row else float(np.log10(max(mstar_tot[-1], 1.0))),
        "log_mstar_inrad_z0": float(row["log_mstar_inrad_z0"]) if "log_mstar_inrad_z0" in row else float(np.log10(max(mstar_inrad[-1], 1.0))),
        "log_m200_z0": float(row["log_m200_z0"]) if "log_m200_z0" in row else float(log_m200[-1]),
        "r200_pkpc_z0": float(row["r200_pkpc_z0"]) if "r200_pkpc_z0" in row else float(r200_pkpc_all[-1]),
        "v200_kms_z0": float(v200_all[-1]),
        "log_ssfr_inrad_z0": float(row["log_ssfr_inrad_z0"]) if "log_ssfr_inrad_z0" in row else float(log_ssfr_inrad[-1]),
        "quenched_z0": int((float(row["log_ssfr_inrad_z0"]) if "log_ssfr_inrad_z0" in row else float(log_ssfr_inrad[-1])) < thresh_main),
        "r3d_over_r200_z0": float(row["r3d_over_r200_z0"]) if "r3d_over_r200_z0" in row else float(r3d_over_r200[-1]),
        "v3d_over_v200_z0": float((float(row["v3d_kms_z0"]) if "v3d_kms_z0" in row else float(np.linalg.norm(v_rel_all[-1]))) / v200_all[-1]) if np.isfinite(v200_all[-1]) and v200_all[-1] > 0 else np.nan,
        "dx_pkpc_z0": float(row["dx_pkpc_z0"]) if "dx_pkpc_z0" in row else float(r_pkpc_all[-1, 0]),
        "dy_pkpc_z0": float(row["dy_pkpc_z0"]) if "dy_pkpc_z0" in row else float(r_pkpc_all[-1, 1]),
        "dz_pkpc_z0": float(row["dz_pkpc_z0"]) if "dz_pkpc_z0" in row else float(r_pkpc_all[-1, 2]),
        "dvx_kms_z0": float(row["dvx_kms_z0"]) if "dvx_kms_z0" in row else float(v_rel_all[-1, 0]),
        "dvy_kms_z0": float(row["dvy_kms_z0"]) if "dvy_kms_z0" in row else float(v_rel_all[-1, 1]),
        "dvz_kms_z0": float(row["dvz_kms_z0"]) if "dvz_kms_z0" in row else float(v_rel_all[-1, 2]),
    }

    # Sensitivity variants
    for label, inf_i, arr, th, sh in [
        ("thresh_m10p5", i_host, log_ssfr_inrad, -10.5, 0),
        ("thresh_m11p5", i_host, log_ssfr_inrad, -11.5, 0),
        ("ssfr_tot", i_host, log_ssfr_tot, thresh_main, 0),
        ("infall_any", infall_idxs["infall_any"], log_ssfr_inrad, thresh_main, 0),
        ("infall_last", infall_idxs["infall_last"], log_ssfr_inrad, thresh_main, 0),
        ("shift_m1", i_host, log_ssfr_inrad, thresh_main, -1),
        ("shift_p1", i_host, log_ssfr_inrad, thresh_main, +1),
    ]:
        o = build_outcome(inf_i, arr, th, snap_shift=sh)
        rec[f"preq_{label}"] = o["pre_quenched"]
        rec[f"event_{label}"] = o["event"]
        rec[f"time_{label}"] = o["time_gyr"]

    # Competing risk window sensitivity
    for w_label, w_val in [("w0p25", 0.25), ("w1p00", 1.0)]:
        rec[f"cr_{w_label}"] = classify_competing_risk(int(main_out["event"]), float(main_out["t_quench_gyr"]), merger_times, w_val)

    return rec


def build_table(sats_df: pd.DataFrame, mpb_dir: Path, cfg: dict) -> pd.DataFrame:
    snap_df = load_snapshot_times(cfg)
    snap_age_map = dict(zip(snap_df["snap"].astype(int), snap_df["age_gyr"].astype(float)))
    snap_z_map = dict(zip(snap_df["snap"].astype(int), snap_df["redshift"].astype(float)))

    # Preload central grnr maps
    central_maps: dict[int, dict[int, int]] = {}
    for cid in sats_df["host_central_id"].unique():
        cid_int = int(cid)
        central_maps[cid_int] = load_central_grnr_map(mpb_dir / f"mpb_{cid_int}.hdf5")

    records = []
    n_missing = 0
    for _, row in sats_df.iterrows():
        sid = int(row["subfind_id"])
        cid = int(row["host_central_id"])
        rec = process_single_satellite(
            row=row,
            mpb_path=mpb_dir / f"mpb_{sid}.hdf5",
            central_grnr_map=central_maps.get(cid, {}),
            snap_age_map=snap_age_map,
            snap_z_map=snap_z_map,
            cfg=cfg,
        )
        if rec is None:
            n_missing += 1
        else:
            records.append(rec)

    df = pd.DataFrame(records)
    df.attrs["n_missing_mpb"] = n_missing
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Build survival table for pilot satellites only")
    args = parser.parse_args()

    cfg = load_config()
    in_file = DERIVED_DIR / ("pilot_satellites.parquet" if args.pilot else "snap99_satellites.parquet")
    out_file = DERIVED_DIR / ("pilot_survival_table.parquet" if args.pilot else "survival_table.parquet")

    sats = pd.read_parquet(in_file)
    df = build_table(sats, RAW_DIR / "mpb", cfg)
    df.to_parquet(out_file, index=False)

    at_risk = df[~df["pre_quenched"]]
    lines = [
        f"# {'Pilot' if args.pilot else 'Full'} Survival Table Audit",
        "",
        f"- Input satellites: {len(sats)}",
        f"- Valid MPB extracted: {len(df)} (missing/unlinked: {df.attrs.get('n_missing_mpb', 0)})",
        f"- Pre-quenched at infall (excluded from at-risk cohort): {df['pre_quenched'].sum()} ({100*df['pre_quenched'].mean():.1f}%)",
        f"- At-risk cohort (star-forming at infall): {len(at_risk)}",
        f"  - Quenched post-infall (event=1): {int((at_risk['event_quenched'] == 1).sum())} ({100*(at_risk['event_quenched'] == 1).mean():.1f}%)",
        f"  - Right-censored at z=0 (event=0): {int((at_risk['event_quenched'] == 0).sum())} ({100*(at_risk['event_quenched'] == 0).mean():.1f}%)",
        f"  - Competing risk k=1 (environmental): {int((at_risk['cr_event'] == 1).sum())}",
        f"  - Competing risk k=2 (merger-associated, +-0.5 Gyr): {int((at_risk['cr_event'] == 2).sum())}",
        f"  - Rejuvenated (transient dip, SF at z=0): {int(at_risk['rejuvenated'].sum())}",
        f"  - Median survival/censoring time: {at_risk['time_gyr'].median():.2f} Gyr",
    ]
    report_path = RESULTS_DIR / ("pilot_survival_audit.md" if args.pilot else "full_survival_audit.md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
