"""Extension 1: Forward-tracked z=0.5 (Snap 67) TNG100-1 satellite cohort to quantify disruption competing risk (k=3) & survivor bias."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import h5py
from lifelines import AalenJohansenFitter, KaplanMeierFitter
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from common import (
    DERIVED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    TNG_API,
    check_disk_guard,
    download_tng_file,
    get_tng_api_key,
    load_config,
    load_snapshot_times,
)

SNAP_START = 67  # z = 0.50 in TNG100-1

GROUP_FIELDS = ["GroupFirstSub", "Group_M_Crit200", "Group_R_Crit200"]
SUBHALO_FIELDS = ["SubhaloFlag", "SubhaloGrNr", "SubhaloMassType", "SubhaloMassInRadType", "SubhaloSFRinRad"]

_tl = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_tl, "session"):
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
        _tl.session = s
    return _tl.session


def load_h5(path: Path, group: str, field: str) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        if group in hf and field in hf[group]:
            return hf[group][field][:]
        if field in hf:
            return hf[field][:]
        raise KeyError(f"{group}/{field} not in {path.name}")


def fetch_snap67(min_free_gib: float = 30.0) -> None:
    snap_dir = RAW_DIR / "snap67"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for field in GROUP_FIELDS:
        url = f"{TNG_API}/files/groupcat-{SNAP_START}/?Group={field}"
        dest = snap_dir / f"{field}.hdf5"
        st = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free_gib)
        print(f"Snap67 {dest.name}: {st} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    for field in SUBHALO_FIELDS:
        url = f"{TNG_API}/files/groupcat-{SNAP_START}/?Subhalo={field}"
        dest = snap_dir / f"{field}.hdf5"
        st = download_tng_file(url, dest, kind="hdf5", min_free_gib=min_free_gib)
        print(f"Snap67 {dest.name}: {st} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def select_z05_sf_satellites(cfg: dict, max_sats: int = 2000, seed: int = 20261226) -> pd.DataFrame:
    snap_dir = RAW_DIR / "snap67"
    h = float(cfg["simulation"]["cosmology"]["h"])
    ssfr_floor = float(cfg["survival"]["ssfr_zero_floor"])

    g_first = load_h5(snap_dir / "GroupFirstSub.hdf5", "Group", "GroupFirstSub")
    g_m200 = load_h5(snap_dir / "Group_M_Crit200.hdf5", "Group", "Group_M_Crit200") * 1e10 / h

    s_flag = load_h5(snap_dir / "SubhaloFlag.hdf5", "Subhalo", "SubhaloFlag").astype(bool)
    s_grnr = load_h5(snap_dir / "SubhaloGrNr.hdf5", "Subhalo", "SubhaloGrNr").astype(np.int64)
    s_mtype = load_h5(snap_dir / "SubhaloMassType.hdf5", "Subhalo", "SubhaloMassType") * 1e10 / h
    s_mtype_inrad = load_h5(snap_dir / "SubhaloMassInRadType.hdf5", "Subhalo", "SubhaloMassInRadType") * 1e10 / h
    s_sfr_inrad = load_h5(snap_dir / "SubhaloSFRinRad.hdf5", "Subhalo", "SubhaloSFRinRad")

    n_sub = len(s_flag)
    sub_ids = np.arange(n_sub, dtype=np.int64)
    valid_gr = (s_grnr >= 0) & (s_grnr < len(g_first))
    host_central = np.full(n_sub, -1, dtype=np.int64)
    host_central[valid_gr] = g_first[s_grnr[valid_gr]]
    is_sat = valid_gr & (host_central >= 0) & (sub_ids != host_central)

    host_m200 = np.full(n_sub, np.nan, dtype=np.float64)
    host_m200[valid_gr] = g_m200[s_grnr[valid_gr]]
    mstar_tot = s_mtype[:, 4].astype(np.float64)
    mstar_inrad = s_mtype_inrad[:, 4].astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_m200 = np.where(host_m200 > 0, np.log10(host_m200), np.nan)
        log_mstar = np.where(mstar_tot > 0, np.log10(mstar_tot), np.nan)
        ssfr = np.where(mstar_inrad > 0, s_sfr_inrad / mstar_inrad, 0.0)
        log_ssfr = np.where(ssfr > 0, np.maximum(np.log10(ssfr), ssfr_floor), ssfr_floor)

    # Star-forming satellites at z=0.5 (Snap 67)
    mask = s_flag & is_sat & (log_m200 >= 12.0) & (log_mstar >= 9.0) & (mstar_inrad > 0) & (log_ssfr >= -11.0)
    idx = np.where(mask)[0]
    df = pd.DataFrame({
        "subfind_id_67": sub_ids[idx],
        "fof_id_67": s_grnr[idx],
        "log_m200_67": log_m200[idx],
        "log_mstar_67": log_mstar[idx],
        "log_ssfr_67": log_ssfr[idx],
    })
    print(f"Snap 67 (z=0.5) star-forming satellites: {len(df):,} across {df['fof_id_67'].nunique():,} FoF groups", flush=True)
    if len(df) > max_sats:
        # Stratified FoF sampling to keep API time brisk (~8-10 min)
        rng = np.random.default_rng(seed)
        fofs = df["fof_id_67"].unique()
        perm = rng.permutation(fofs)
        picked = []
        total = 0
        counts = df.groupby("fof_id_67").size().to_dict()
        for f in perm:
            picked.append(int(f))
            total += counts[f]
            if total >= max_sats:
                break
        df = df[df["fof_id_67"].isin(picked)].reset_index(drop=True)
        print(f"Subsampled (FoF-intact) to {len(df):,} satellites across {df['fof_id_67'].nunique():,} FoF groups", flush=True)
    df.to_parquet(DERIVED_DIR / "z05_sf_satellites.parquet", index=False)
    return df


def fetch_one_mdb(subfind_id: int, out_dir: Path, api_key: str, retries: int = 3) -> tuple[int, str, int]:
    dest = out_dir / f"mdb_{subfind_id}.hdf5"
    if dest.exists() and dest.stat().st_size > 0:
        return subfind_id, "cached", dest.stat().st_size

    url = f"{TNG_API}/snapshots/{SNAP_START}/subhalos/{subfind_id}/sublink/mdb.hdf5"
    tmp = out_dir / f"mdb_{subfind_id}.hdf5.part"
    sess = get_session()
    headers = {"api-key": api_key}
    last_err = ""

    for attempt in range(retries):
        try:
            with sess.get(url, headers=headers, timeout=(15, 120), stream=True, allow_redirects=False) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location", "")
                    loc_o = urlsplit(loc)
                    if loc_o.scheme != "https" or loc_o.netloc not in {
                        "data-eu.tng-project.org", "data-us.tng-project.org", "www.tng-project.org"
                    }:
                        return subfind_id, f"error:bad_redirect:{loc}", 0
                    fwd = headers if loc_o.netloc == "www.tng-project.org" else {}
                    r2 = sess.get(loc, headers=fwd, timeout=(15, 120), stream=True, allow_redirects=False)
                else:
                    r2 = resp
                with r2:
                    if r2.status_code == 404:
                        return subfind_id, "404", 0
                    if r2.status_code in (401, 403):
                        return subfind_id, f"auth:{r2.status_code}", 0
                    if r2.status_code == 429 or r2.status_code >= 500:
                        last_err = f"http:{r2.status_code}"
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    r2.raise_for_status()
                    with tmp.open("wb") as out:
                        for chunk in r2.iter_content(chunk_size=262144):
                            if chunk:
                                out.write(chunk)
            if not h5py.is_hdf5(tmp):
                tmp.unlink(missing_ok=True)
                last_err = "invalid_hdf5"
                time.sleep(1.0)
                continue
            sz = tmp.stat().st_size
            tmp.replace(dest)
            return subfind_id, "downloaded", sz
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return subfind_id, f"error:{last_err}", 0


def fetch_all_mdbs(df: pd.DataFrame, workers: int, min_free_gib: float) -> None:
    check_disk_guard(min_free_gib)
    api_key = get_tng_api_key()
    mdb_dir = RAW_DIR / "snap67_mdb"
    mdb_dir.mkdir(parents=True, exist_ok=True)

    f404 = DERIVED_DIR / "snap67_mdb_404.txt"
    known_404 = {int(x.strip()) for x in f404.read_text().splitlines() if x.strip().isdigit()} if f404.exists() else set()

    all_ids = sorted(int(x) for x in df["subfind_id_67"].unique())
    todo = [sid for sid in all_ids if sid not in known_404 and not (mdb_dir / f"mdb_{sid}.hdf5").exists()]
    print(f"Snap67 MDB targets: {len(all_ids)}, cached: {len(all_ids)-len(todo)-len(known_404)}, remaining: {len(todo)}", flush=True)
    if not todo:
        return

    t0 = time.time()
    n_dl = n_404 = n_err = bytes_dl = 0
    new_404s = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_one_mdb, sid, mdb_dir, api_key) for sid in todo]
        for idx, fut in enumerate(as_completed(futs), 1):
            sid, st, sz = fut.result()
            if st == "downloaded":
                n_dl += 1
                bytes_dl += sz
            elif st == "404":
                n_404 += 1
                new_404s.append(sid)
            elif st != "cached":
                n_err += 1
            if idx % 200 == 0 or idx == len(todo):
                el = time.time() - t0
                rate = idx / max(el, 1e-6)
                eta = (len(todo) - idx) / max(rate, 1e-6) / 60.0
                print(f"[{idx}/{len(todo)}] dl={n_dl} 404={n_404} err={n_err} size={bytes_dl/1e6:.1f} MB rate={rate:.2f}/s ETA={eta:.1f} min", flush=True)
                check_disk_guard(min_free_gib)

    if new_404s:
        f404.write_text("\n".join(str(x) for x in sorted(known_404.union(new_404s))) + "\n", encoding="utf-8")


def analyze_forward_cohort(cfg: dict) -> None:
    df = pd.read_parquet(DERIVED_DIR / "z05_sf_satellites.parquet")
    snaps_df = load_snapshot_times(cfg)
    snap_age = dict(zip(snaps_df["snap"].astype(int), snaps_df["age_gyr"].astype(float)))
    t_start = float(snap_age[SNAP_START])
    t_end = float(snap_age[99])
    h = float(cfg["simulation"]["cosmology"]["h"])
    ssfr_floor = float(cfg["survival"]["ssfr_zero_floor"])
    thresh = float(cfg["survival"]["quench_log_ssfr_threshold"])

    mdb_dir = RAW_DIR / "snap67_mdb"
    records = []
    for _, row in df.iterrows():
        sid = int(row["subfind_id_67"])
        p = mdb_dir / f"mdb_{sid}.hdf5"
        if not p.exists():
            continue
        with h5py.File(p, "r") as hf:
            snaps = hf["SnapNum"][:].astype(np.int32)
            order = np.argsort(snaps)
            snaps = snaps[order]
            # Keep only snap >= 67
            fwd = snaps >= SNAP_START
            snaps = snaps[fwd]
            if len(snaps) == 0 or snaps[0] != SNAP_START:
                continue
            sub_ids = hf["SubfindID"][:][order][fwd].astype(np.int64)
            g_first = hf["GroupFirstSub"][:][order][fwd].astype(np.int64)
            mtype_inrad = hf["SubhaloMassInRadType"][:][order][fwd].astype(np.float64) * 1e10 / h
            sfr_inrad = hf["SubhaloSFRinRad"][:][order][fwd].astype(np.float64)
            mstar_tot = hf["SubhaloMassType"][:][order][fwd, 4].astype(np.float64) * 1e10 / h

        ages = np.array([snap_age[int(s)] for s in snaps], dtype=np.float64)
        mstar_in = mtype_inrad[:, 4]
        with np.errstate(divide="ignore", invalid="ignore"):
            ssfr = np.where(mstar_in > 0, sfr_inrad / mstar_in, 0.0)
            log_ssfr = np.where(ssfr > 0, np.maximum(np.log10(ssfr), ssfr_floor), ssfr_floor)

        # Detect merger/disruption along the forward descendant branch:
        # 1) Descendant merges into a much more massive galaxy (mstar jumps > 3x in 1 snap AND becomes central or much larger)
        # 2) Or branch terminates before snap 99 (tidally disrupted below Subfind resolution)
        disrupt_idx = None
        for j in range(1, len(snaps)):
            mass_ratio = mstar_tot[j] / max(mstar_tot[j - 1], 1e5)
            became_central = (g_first[j] >= 0) and (sub_ids[j] == g_first[j]) and (sub_ids[j - 1] != g_first[j - 1])
            if (mass_ratio >= 3.0) or (became_central and mass_ratio >= 1.5):
                disrupt_idx = j
                break

        # Detect quenching strictly BEFORE disruption (if any)
        search_end = disrupt_idx if disrupt_idx is not None else len(snaps)
        quench_idx = None
        for j in range(1, search_end):
            if log_ssfr[j] < thresh:
                end_c = min(j + 2, search_end)
                if np.all(log_ssfr[j:end_c] < thresh):
                    quench_idx = j
                    break

        survived_to_z0 = (disrupt_idx is None) and (snaps[-1] == 99)

        if quench_idx is not None:
            cr_fwd = 1  # Quenched as satellite
            dt_gyr = max(float(ages[quench_idx] - t_start), 1e-4)
        elif disrupt_idx is not None:
            cr_fwd = 3  # Merged / disrupted before quenching
            dt_gyr = max(float(ages[disrupt_idx] - t_start), 1e-4)
        elif snaps[-1] < 99:
            cr_fwd = 3  # Tidally disrupted (branch terminated) before snap 99 while SF
            dt_gyr = max(float(ages[-1] - t_start), 1e-4)
        else:
            cr_fwd = 0  # Survived to z=0 still star-forming (right-censored)
            dt_gyr = max(float(t_end - t_start), 1e-4)

        records.append({
            "subfind_id_67": sid,
            "fof_id_67": int(row["fof_id_67"]),
            "log_m200_67": float(row["log_m200_67"]),
            "log_mstar_67": float(row["log_mstar_67"]),
            "survived_to_z0": bool(survived_to_z0),
            "cr_forward": int(cr_fwd),
            "dt_gyr": float(dt_gyr),
            "quenched_by_z0_if_survived": int(cr_fwd == 1) if survived_to_z0 else np.nan,
        })

    res = pd.DataFrame(records)
    res.to_parquet(DERIVED_DIR / "z05_forward_survival.parquet", index=False)

    # Compare Forward Competing-Risks CIF(quench) vs Naive Survivor-Only (z=0 surviving) 1 - KM(t)
    t_eval = np.linspace(0.2, 5.0, 25)
    aj_q = AalenJohansenFitter(calculate_variance=False)
    aj_q.fit(res["dt_gyr"], res["cr_forward"], event_of_interest=1)
    aj_d = AalenJohansenFitter(calculate_variance=False)
    aj_d.fit(res["dt_gyr"], res["cr_forward"], event_of_interest=3)

    surv_only = res[res["survived_to_z0"]].copy()
    km_surv = KaplanMeierFitter()
    km_surv.fit(surv_only["dt_gyr"], event_observed=(surv_only["cr_forward"] == 1).astype(int))

    # Also cause-specific KM (treating disruption as censoring)
    km_cs = KaplanMeierFitter()
    km_cs.fit(res["dt_gyr"], event_observed=(res["cr_forward"] == 1).astype(int))

    comp_rows = []
    for t in t_eval:
        cif_q = float(aj_q.predict(t))
        cif_d = float(aj_d.predict(t))
        q_surv_only = 1.0 - float(km_surv.predict(t))
        q_cs = 1.0 - float(km_cs.predict(t))
        comp_rows.append({
            "t_since_z05_gyr": float(t),
            "cif_quench_forward": cif_q,
            "cif_disrupt_forward": cif_d,
            "quench_prob_survivor_only": q_surv_only,
            "quench_prob_cause_specific": q_cs,
            "survivor_bias_diff": q_surv_only - cif_q,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RESULTS_DIR / "z05_survivor_bias_curves.csv", index=False)

    n_tot = len(res)
    n_q = int((res["cr_forward"] == 1).sum())
    n_d = int((res["cr_forward"] == 3).sum())
    n_c = int((res["cr_forward"] == 0).sum())
    n_surv = int(res["survived_to_z0"].sum())
    at_5 = comp_df.iloc[-1]

    md = [
        "# Forward-Tracked z=0.5 (Snap 67 -> Snap 99) Survivor-Bias Audit",
        "",
        f"- Initial star-forming satellites at $z=0.5$ (valid MDB): **{n_tot:,}** across **{res['fof_id_67'].nunique():,}** FoF groups",
        f"- Forward outcomes over $\\Delta t = 5.18\\,$Gyr ($z=0.5 \\to 0$):",
        f"  - Quenched as satellite ($k=1$): **{n_q:,} ({100*n_q/n_tot:.1f}%)**",
        f"  - Merged/disrupted while star-forming ($k=3$): **{n_d:,} ({100*n_d/n_tot:.1f}%)**",
        f"  - Survived to $z=0$ still star-forming ($k=0$, censored): **{n_c:,} ({100*n_c/n_tot:.1f}%)**",
        f"- Overall $z=0$ satellite survival fraction (incl. those quenched before merging later): **{n_surv:,}/{n_tot:,} ({100*n_surv/n_tot:.1f}%)**",
        "",
        "## Survivor Bias Quantification at $\\Delta t = 5.0\\,$Gyr",
        f"- Forward Aalen-Johansen $\\mathrm{{CIF}}_{{\\mathrm{{quench}}}}(5\\,\\mathrm{{Gyr}})$: **{at_5['cif_quench_forward']:.3f}**",
        f"- Forward Aalen-Johansen $\\mathrm{{CIF}}_{{\\mathrm{{disrupt}}}}(5\\,\\mathrm{{Gyr}})$: **{at_5['cif_disrupt_forward']:.3f}**",
        f"- Cause-specific $1 - S_{{\\mathrm{{CS}}}}(5\\,\\mathrm{{Gyr}})$ (disruption treated as censoring): **{at_5['quench_prob_cause_specific']:.3f}**",
        f"- Backward-only ($z=0$ survivors only) $1 - S_{{\\mathrm{{KM}}}}(5\\,\\mathrm{{Gyr}})$: **{at_5['quench_prob_survivor_only']:.3f}**",
        f"- **Survivor bias ($P_{{\\mathrm{{surv-only}}}} - \\mathrm{{CIF}}_{{\\mathrm{{quench}}}}$)**: **{at_5['survivor_bias_diff']:+.3f}**",
    ]
    (RESULTS_DIR / "z05_survivor_bias_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-sats", type=int, default=2000)
    args = parser.parse_args()
    cfg = load_config()
    if args.fetch:
        fetch_snap67(float(cfg["storage"]["min_free_gib"]))
        df = select_z05_sf_satellites(cfg, max_sats=args.max_sats)
        fetch_all_mdbs(df, args.workers, float(cfg["storage"]["min_free_gib"]))
    analyze_forward_cohort(cfg)


if __name__ == "__main__":
    main()
