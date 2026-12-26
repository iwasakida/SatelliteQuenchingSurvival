"""Phase 1A: Fetch TNG100-1 Snapshot 99 single-field GroupCat + Merger History and audit satellite sample."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import (
    DERIVED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    TNG_API,
    check_disk_guard,
    download_tng_file,
    load_config,
    load_snapshot_times,
    periodic_delta,
)


GROUP_FIELDS = [
    "GroupFirstSub",
    "Group_M_Crit200",
    "Group_R_Crit200",
    "GroupPos",
    "GroupVel",
    "GroupNsubs",
]

SUBHALO_FIELDS = [
    "SubhaloFlag",
    "SubhaloGrNr",
    "SubhaloMassType",
    "SubhaloMassInRadType",
    "SubhaloSFR",
    "SubhaloSFRinRad",
    "SubhaloPos",
    "SubhaloVel",
    "SubhaloHalfmassRadType",
]


def load_h5_field(path: Path, group: str, field: str) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        if group in hf and field in hf[group]:
            return hf[group][field][:]
        if field in hf:
            return hf[field][:]
        # Fallback: search first matching dataset
        found = []
        hf.visititems(lambda name, obj: found.append(name) if isinstance(obj, h5py.Dataset) and name.endswith(field) else None)
        if found:
            return hf[found[0]][:]
        raise KeyError(f"Field {group}/{field} not found in {path.name}; root keys={list(hf.keys())}")


def fetch_snap99(cfg: dict) -> list[str]:
    snap = int(cfg["simulation"]["snapshot_z0"])
    min_free = float(cfg["storage"]["min_free_gib"])
    logs: list[str] = []

    for field in GROUP_FIELDS:
        url = f"{TNG_API}/files/groupcat-{snap}/?Group={field}"
        dest = RAW_DIR / "snap99" / f"{field}.hdf5"
        status = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free)
        logs.append(f"{dest.name}: {status} ({dest.stat().st_size / 1e6:.2f} MB)")
        print(logs[-1], flush=True)

    for field in SUBHALO_FIELDS:
        url = f"{TNG_API}/files/groupcat-{snap}/?Subhalo={field}"
        dest = RAW_DIR / "snap99" / f"{field}.hdf5"
        status = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free)
        logs.append(f"{dest.name}: {status} ({dest.stat().st_size / 1e6:.2f} MB)")
        print(logs[-1], flush=True)

    # Also fetch merger_history.99.hdf5 for competing risks validation
    mh_url = f"{TNG_API}/files/merger_history.{snap}.hdf5"
    mh_dest = RAW_DIR / "snap99" / f"merger_history.{snap}.hdf5"
    try:
        status = download_tng_file(mh_url, mh_dest, kind="hdf5", min_free_gib=min_free)
        logs.append(f"{mh_dest.name}: {status} ({mh_dest.stat().st_size / 1e6:.2f} MB)")
        print(logs[-1], flush=True)
    except Exception as exc:
        logs.append(f"{mh_dest.name}: FAILED ({exc})")
        print(logs[-1], flush=True)

    return logs


def build_snap99_satellite_catalog(cfg: dict) -> pd.DataFrame:
    snap_dir = RAW_DIR / "snap99"
    h = float(cfg["simulation"]["cosmology"]["h"])
    box = float(cfg["simulation"]["box_size_ckpc_h"])
    min_log_m200 = float(cfg["selection"]["min_log_m200_msun"])
    min_log_mstar = float(cfg["selection"]["min_log_mstar_msun"])
    ssfr_floor = float(cfg["survival"]["ssfr_zero_floor"])

    g_first = load_h5_field(snap_dir / "GroupFirstSub.hdf5", "Group", "GroupFirstSub")
    g_m200 = load_h5_field(snap_dir / "Group_M_Crit200.hdf5", "Group", "Group_M_Crit200") * 1e10 / h
    g_r200 = load_h5_field(snap_dir / "Group_R_Crit200.hdf5", "Group", "Group_R_Crit200") / h  # pkpc at z=0
    g_pos = load_h5_field(snap_dir / "GroupPos.hdf5", "Group", "GroupPos")
    g_vel = load_h5_field(snap_dir / "GroupVel.hdf5", "Group", "GroupVel")  # km/s (at z=0, a=1)
    g_nsubs = load_h5_field(snap_dir / "GroupNsubs.hdf5", "Group", "GroupNsubs")

    s_flag = load_h5_field(snap_dir / "SubhaloFlag.hdf5", "Subhalo", "SubhaloFlag").astype(bool)
    s_grnr = load_h5_field(snap_dir / "SubhaloGrNr.hdf5", "Subhalo", "SubhaloGrNr").astype(np.int64)
    s_mtype = load_h5_field(snap_dir / "SubhaloMassType.hdf5", "Subhalo", "SubhaloMassType") * 1e10 / h
    s_mtype_inrad = load_h5_field(snap_dir / "SubhaloMassInRadType.hdf5", "Subhalo", "SubhaloMassInRadType") * 1e10 / h
    s_sfr = load_h5_field(snap_dir / "SubhaloSFR.hdf5", "Subhalo", "SubhaloSFR")
    s_sfr_inrad = load_h5_field(snap_dir / "SubhaloSFRinRad.hdf5", "Subhalo", "SubhaloSFRinRad")
    s_pos = load_h5_field(snap_dir / "SubhaloPos.hdf5", "Subhalo", "SubhaloPos")
    s_vel = load_h5_field(snap_dir / "SubhaloVel.hdf5", "Subhalo", "SubhaloVel")
    s_rhalf = load_h5_field(snap_dir / "SubhaloHalfmassRadType.hdf5", "Subhalo", "SubhaloHalfmassRadType") / h

    n_sub = len(s_flag)
    sub_ids = np.arange(n_sub, dtype=np.int64)
    valid_gr = (s_grnr >= 0) & (s_grnr < len(g_first))
    host_central = np.full(n_sub, -1, dtype=np.int64)
    host_central[valid_gr] = g_first[s_grnr[valid_gr]]
    is_sat = valid_gr & (host_central >= 0) & (sub_ids != host_central)

    host_m200 = np.full(n_sub, np.nan, dtype=np.float64)
    host_r200 = np.full(n_sub, np.nan, dtype=np.float64)
    host_m200[valid_gr] = g_m200[s_grnr[valid_gr]]
    host_r200[valid_gr] = g_r200[s_grnr[valid_gr]]

    mstar_tot = s_mtype[:, 4].astype(np.float64)
    mstar_inrad = s_mtype_inrad[:, 4].astype(np.float64)
    mgas_tot = s_mtype[:, 0].astype(np.float64)
    mgas_inrad = s_mtype_inrad[:, 0].astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_m200 = np.where(host_m200 > 0, np.log10(host_m200), np.nan)
        log_mstar_tot = np.where(mstar_tot > 0, np.log10(mstar_tot), np.nan)
        log_mstar_inrad = np.where(mstar_inrad > 0, np.log10(mstar_inrad), np.nan)

    # Sample flow audit
    flow = []
    m0 = np.ones(n_sub, dtype=bool)
    m1 = m0 & s_flag
    m2 = m1 & is_sat
    m3 = m2 & (log_m200 >= min_log_m200) & (host_r200 > 0)
    m4 = m3 & (log_mstar_tot >= min_log_mstar)
    m5 = m4 & (mstar_inrad > 0)

    for step_name, mask in [
        ("all_subhalos_snap99", m0),
        ("subhalo_flag_eq_1", m1),
        ("is_satellite_of_fof", m2),
        (f"host_log_m200_ge_{min_log_m200}", m3),
        (f"log_mstar_tot_ge_{min_log_mstar}", m4),
        ("mstar_inrad_gt_0", m5),
    ]:
        n_gals = int(mask.sum())
        n_grps = int(len(np.unique(s_grnr[mask & valid_gr]))) if n_gals > 0 else 0
        flow.append({"step": step_name, "n_subhalos": n_gals, "n_unique_fof_groups": n_grps})

    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(RESULTS_DIR / "sample_flow_snap99.csv", index=False)

    idx = np.where(m5)[0]
    gr = s_grnr[idx]
    dpos_ckpc_h = periodic_delta(s_pos[idx], g_pos[gr], box_size=box)
    dpos_pkpc = dpos_ckpc_h / h  # at z=0, a=1
    r3d_pkpc = np.linalg.norm(dpos_pkpc, axis=1)
    dvel = s_vel[idx] - g_vel[gr]  # km/s
    v3d_kms = np.linalg.norm(dvel, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ssfr_inrad = np.where(mstar_inrad[idx] > 0, s_sfr_inrad[idx] / mstar_inrad[idx], 0.0)
        log_ssfr_inrad = np.where(ssfr_inrad > 0, np.maximum(np.log10(ssfr_inrad), ssfr_floor), ssfr_floor)
        ssfr_tot = np.where(mstar_tot[idx] > 0, s_sfr[idx] / mstar_tot[idx], 0.0)
        log_ssfr_tot = np.where(ssfr_tot > 0, np.maximum(np.log10(ssfr_tot), ssfr_floor), ssfr_floor)

    df = pd.DataFrame({
        "subfind_id": sub_ids[idx],
        "fof_id": gr,
        "host_central_id": host_central[idx],
        "group_nsubs": g_nsubs[gr].astype(np.int64),
        "log_m200_z0": log_m200[idx],
        "r200_pkpc_z0": host_r200[idx],
        "log_mstar_tot_z0": log_mstar_tot[idx],
        "log_mstar_inrad_z0": log_mstar_inrad[idx],
        "mgas_tot_z0": mgas_tot[idx],
        "mgas_inrad_z0": mgas_inrad[idx],
        "fgas_tot_z0": mgas_tot[idx] / np.maximum(mgas_tot[idx] + mstar_tot[idx], 1e-30),
        "sfr_inrad_z0": s_sfr_inrad[idx].astype(np.float64),
        "sfr_tot_z0": s_sfr[idx].astype(np.float64),
        "log_ssfr_inrad_z0": log_ssfr_inrad,
        "log_ssfr_tot_z0": log_ssfr_tot,
        "sfr_inrad_is_zero_z0": (s_sfr_inrad[idx] <= 0),
        "rhalf_star_pkpc_z0": s_rhalf[idx, 4].astype(np.float64),
        "dx_pkpc_z0": dpos_pkpc[:, 0],
        "dy_pkpc_z0": dpos_pkpc[:, 1],
        "dz_pkpc_z0": dpos_pkpc[:, 2],
        "r3d_pkpc_z0": r3d_pkpc,
        "r3d_over_r200_z0": r3d_pkpc / host_r200[idx],
        "dvx_kms_z0": dvel[:, 0],
        "dvy_kms_z0": dvel[:, 1],
        "dvz_kms_z0": dvel[:, 2],
        "v3d_kms_z0": v3d_kms,
    })

    # Attach merger_history.99 if present (validated by length match to n_sub)
    mh_path = snap_dir / "merger_history.99.hdf5"
    if mh_path.exists():
        with h5py.File(mh_path, "r") as hf:
            if "SnapNumLastMajorMerger" in hf and len(hf["SnapNumLastMajorMerger"]) == n_sub:
                df["snap_last_major_merger"] = hf["SnapNumLastMajorMerger"][idx].astype(np.int64)
                df["snap_last_minor_merger"] = hf["SnapNumLastMinorMerger"][idx].astype(np.int64)
                df["num_major_mergers_total"] = hf["NumMajorMergersTotal"][idx].astype(np.int64)
                df["num_minor_mergers_total"] = hf["NumMinorMergersTotal"][idx].astype(np.int64)

    df.to_parquet(DERIVED_DIR / "snap99_satellites.parquet", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Fetch missing Snap 99 files from TNG API")
    args = parser.parse_args()

    cfg = load_config()
    snaps = load_snapshot_times(cfg)
    snaps.to_csv(RESULTS_DIR / "snapshot_times.csv", index=False)

    logs = []
    if args.fetch:
        logs.extend(fetch_snap99(cfg))

    df = build_snap99_satellite_catalog(cfg)
    free_gib = check_disk_guard(float(cfg["storage"]["min_free_gib"]))

    # Summary inventory
    summary = [
        "=== TNG100-1 Snapshot 99 Satellite Inventory ===",
        f"Disk free: {free_gib:.2f} GiB",
        f"Eligible satellites: {len(df)} across {df['fof_id'].nunique()} unique FoF groups",
        f"Unique host centrals needed: {df['host_central_id'].nunique()}",
        f"Quenched at z=0 (log sSFR_inrad < -11): {(df['log_ssfr_inrad_z0'] < -11.0).sum()} ({100*(df['log_ssfr_inrad_z0'] < -11.0).mean():.1f}%)",
        "",
        "By host log(M200/Msun) bin:",
    ]
    bins = cfg["selection"]["m200_bins"]
    df["m200_bin"] = pd.cut(df["log_m200_z0"], bins=bins, right=False)
    for b, sub in df.groupby("m200_bin", observed=False):
        qfrac = (sub["log_ssfr_inrad_z0"] < -11.0).mean() if len(sub) else np.nan
        summary.append(
            f"  {b}: N_sat={len(sub)}, N_fof={sub['fof_id'].nunique()}, quenched_z0={100*qfrac:.1f}%"
        )

    summary.append("\nFetch logs:")
    summary.extend(f"  {line}" for line in logs)
    out = "\n".join(summary) + "\n"
    (RESULTS_DIR / "inventory.txt").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
