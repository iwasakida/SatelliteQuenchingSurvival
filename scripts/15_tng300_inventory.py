"""Extension 2A: Fetch TNG300-1 Snapshot 99 single-field GroupCat and select a FoF-stratified external validation cohort."""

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
    TNG_BASE,
    check_disk_guard,
    download_tng_file,
    load_config,
    periodic_delta,
)

TNG300_API = f"{TNG_BASE}/api/TNG300-1"
TNG300_BOX_CKPC_H = 205000.0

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
]


def load_h5(path: Path, group: str, field: str) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        if group in hf and field in hf[group]:
            return hf[group][field][:]
        if field in hf:
            return hf[field][:]
        raise KeyError(f"{group}/{field} not in {path.name}")


def fetch_tng300_snap99(min_free_gib: float = 30.0) -> None:
    snap_dir = RAW_DIR / "tng300_snap99"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for field in GROUP_FIELDS:
        url = f"{TNG300_API}/files/groupcat-99/?Group={field}"
        dest = snap_dir / f"{field}.hdf5"
        st = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free_gib)
        print(f"TNG300 {dest.name}: {st} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    for field in SUBHALO_FIELDS:
        url = f"{TNG300_API}/files/groupcat-99/?Subhalo={field}"
        dest = snap_dir / f"{field}.hdf5"
        st = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free_gib)
        print(f"TNG300 {dest.name}: {st} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def build_tng300_stratified_sample(cfg: dict, seed: int = 20261226) -> pd.DataFrame:
    snap_dir = RAW_DIR / "tng300_snap99"
    h = float(cfg["simulation"]["cosmology"]["h"])
    ssfr_floor = float(cfg["survival"]["ssfr_zero_floor"])

    g_first = load_h5(snap_dir / "GroupFirstSub.hdf5", "Group", "GroupFirstSub")
    g_m200 = load_h5(snap_dir / "Group_M_Crit200.hdf5", "Group", "Group_M_Crit200") * 1e10 / h
    g_r200 = load_h5(snap_dir / "Group_R_Crit200.hdf5", "Group", "Group_R_Crit200") / h
    g_pos = load_h5(snap_dir / "GroupPos.hdf5", "Group", "GroupPos")
    g_vel = load_h5(snap_dir / "GroupVel.hdf5", "Group", "GroupVel")
    g_nsubs = load_h5(snap_dir / "GroupNsubs.hdf5", "Group", "GroupNsubs")

    s_flag = load_h5(snap_dir / "SubhaloFlag.hdf5", "Subhalo", "SubhaloFlag").astype(bool)
    s_grnr = load_h5(snap_dir / "SubhaloGrNr.hdf5", "Subhalo", "SubhaloGrNr").astype(np.int64)
    s_mtype = load_h5(snap_dir / "SubhaloMassType.hdf5", "Subhalo", "SubhaloMassType") * 1e10 / h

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
    mgas_tot = s_mtype[:, 0].astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_m200 = np.where(host_m200 > 0, np.log10(host_m200), np.nan)
        log_mstar_tot = np.where(mstar_tot > 0, np.log10(mstar_tot), np.nan)

    # TNG300-1 has ~8x lower mass resolution than TNG100-1 -> use log M* >= 9.5 (>=~300 star particles)
    eligible = s_flag & is_sat & (log_m200 >= 12.0) & (host_r200 > 0) & (log_mstar_tot >= 9.5)
    idx_all = np.where(eligible)[0]
    gr_all = s_grnr[idx_all]
    lm200_all = log_m200[idx_all]

    # Audit full TNG300-1 counts
    bins = [12.0, 13.0, 14.0, 16.0]
    labels = ["12-13", "13-14", "14+"]
    bin_all = pd.cut(lm200_all, bins=bins, labels=labels, right=False).astype(str)
    audit_lines = [
        "=== TNG300-1 Snapshot 99 Eligible Satellites (log M* >= 9.5, log M200 >= 12.0) ===",
        f"Total eligible satellites: {len(idx_all):,} across {len(np.unique(gr_all)):,} FoF groups",
    ]
    for lb in labels:
        m = bin_all == lb
        audit_lines.append(f"  {lb}: N_sat={int(m.sum()):,}, N_fof={len(np.unique(gr_all[m])):,}")

    # Stratified FoF group sampling: target ~2,200 satellites spanning ~25 clusters + ~60 large groups + ~320 small groups
    rng = np.random.default_rng(seed)
    chosen_fofs: list[int] = []
    fof_targets = {"12-13": 320, "13-14": 60, "14+": 25}
    for lb in labels:
        m = bin_all == lb
        fofs = np.unique(gr_all[m])
        k = min(fof_targets[lb], len(fofs))
        picked = rng.choice(fofs, size=k, replace=False)
        chosen_fofs.extend(int(x) for x in picked)

    chosen_set = set(chosen_fofs)
    sel_mask = np.array([int(g) in chosen_set for g in gr_all], dtype=bool)
    idx = idx_all[sel_mask]
    gr = s_grnr[idx]

    df = pd.DataFrame({
        "subfind_id": sub_ids[idx],
        "fof_id": gr,
        "host_central_id": host_central[idx],
        "group_nsubs": g_nsubs[gr].astype(np.int64),
        "log_m200_z0": log_m200[idx],
        "r200_pkpc_z0": host_r200[idx],
        "log_mstar_tot_z0": log_mstar_tot[idx],
        "mgas_tot_z0": mgas_tot[idx],
        "fgas_tot_z0": mgas_tot[idx] / np.maximum(mgas_tot[idx] + mstar_tot[idx], 1e-30),
    })

    df["m200_bin"] = pd.cut(df["log_m200_z0"], bins=bins, labels=labels, right=False).astype(str)
    parts = []
    for lb, cap in [("12-13", 700), ("13-14", 800), ("14+", 1000)]:
        sub = df[df["m200_bin"] == lb]
        if len(sub) > cap:
            sub = sub.sample(n=cap, random_state=seed)
        parts.append(sub)
    df_sel = pd.concat(parts, ignore_index=True).drop(columns=["m200_bin"])
    df_sel.to_parquet(DERIVED_DIR / "tng300_snap99_sample.parquet", index=False)

    audit_lines.append("")
    audit_lines.append(
        f"Selected external validation cohort: {len(df_sel):,} satellites across {df_sel['fof_id'].nunique()} FoF groups "
        f"(unique MPB targets incl. centrals: {len(set(df_sel['subfind_id']).union(set(df_sel['host_central_id']))):,})"
    )
    for lb in labels:
        m = pd.cut(df_sel["log_m200_z0"], bins=bins, labels=labels, right=False).astype(str) == lb
        sub = df_sel[m]
        audit_lines.append(f"  Selected {lb}: N_sat={len(sub)}, N_fof={sub['fof_id'].nunique()}")

    out = "\n".join(audit_lines) + "\n"
    (RESULTS_DIR / "tng300_inventory.txt").write_text(out, encoding="utf-8")
    print(out)
    return df_sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    check_disk_guard(float(cfg["storage"]["min_free_gib"]))
    if args.fetch:
        fetch_tng300_snap99(float(cfg["storage"]["min_free_gib"]))
    build_tng300_stratified_sample(cfg)


if __name__ == "__main__":
    main()
