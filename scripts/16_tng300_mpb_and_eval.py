"""Extension 2B: Fetch TNG300-1 MPBs, build survival table, and run zero-shot external validation from TNG100-1."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from common import (
    DERIVED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    TNG_BASE,
    check_disk_guard,
    get_tng_api_key,
    load_config,
)

TNG300_API = f"{TNG_BASE}/api/TNG300-1"
m03 = import_module("03_build_survival_table")
m06 = import_module("06_nonparametric_hazard")
m07 = import_module("07_train_survival_models")
m08 = import_module("08_projected_phase_space")

_tl = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_tl, "session"):
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
        _tl.session = s
    return _tl.session


def fetch_one_tng300_mpb(subfind_id: int, out_dir: Path, api_key: str, retries: int = 3) -> tuple[int, str, int]:
    dest = out_dir / f"mpb_{subfind_id}.hdf5"
    if dest.exists() and dest.stat().st_size > 0:
        return subfind_id, "cached", dest.stat().st_size

    url = f"{TNG300_API}/snapshots/99/subhalos/{subfind_id}/sublink/mpb.hdf5"
    tmp = out_dir / f"mpb_{subfind_id}.hdf5.part"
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


def fetch_all_mpbs(sats: pd.DataFrame, workers: int, min_free_gib: float) -> None:
    check_disk_guard(min_free_gib)
    api_key = get_tng_api_key()
    mpb_dir = RAW_DIR / "tng300_mpb"
    mpb_dir.mkdir(parents=True, exist_ok=True)

    f404 = DERIVED_DIR / "tng300_mpb_404.txt"
    known_404 = {int(x.strip()) for x in f404.read_text().splitlines() if x.strip().isdigit()} if f404.exists() else set()

    all_ids = sorted(set(int(x) for x in sats["subfind_id"]).union(int(x) for x in sats["host_central_id"]))
    todo = [sid for sid in all_ids if sid not in known_404 and not (mpb_dir / f"mpb_{sid}.hdf5").exists()]
    print(f"TNG300 MPB targets: {len(all_ids)}, cached: {len(all_ids)-len(todo)-len(known_404)}, remaining: {len(todo)}", flush=True)
    if not todo:
        return

    t0 = time.time()
    n_dl = n_404 = n_err = bytes_dl = 0
    new_404s = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_one_tng300_mpb, sid, mpb_dir, api_key) for sid in todo]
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
                if n_err <= 10:
                    print(f"  WARN TNG300 sid={sid}: {st}", flush=True)
            if idx % 200 == 0 or idx == len(todo):
                el = time.time() - t0
                rate = idx / max(el, 1e-6)
                eta = (len(todo) - idx) / max(rate, 1e-6) / 60.0
                print(f"[{idx}/{len(todo)}] dl={n_dl} 404={n_404} err={n_err} size={bytes_dl/1e6:.1f} MB rate={rate:.2f}/s ETA={eta:.1f} min", flush=True)
                check_disk_guard(min_free_gib)

    if new_404s:
        f404.write_text("\n".join(str(x) for x in sorted(known_404.union(new_404s))) + "\n", encoding="utf-8")
    print(f"TNG300 MPB fetch done in {(time.time()-t0)/60:.2f} min: dl={n_dl} ({bytes_dl/1e6:.1f} MB), 404={n_404}, err={n_err}", flush=True)


def run_external_validation(cfg: dict, n_boot: int = 500) -> None:
    tng300_cfg = dict(cfg)
    tng300_cfg["simulation"] = dict(cfg["simulation"])
    tng300_cfg["simulation"]["box_size_ckpc_h"] = 205000.0

    sats300 = pd.read_parquet(DERIVED_DIR / "tng300_snap99_sample.parquet")
    df300 = m03.build_table(sats300, RAW_DIR / "tng300_mpb", tng300_cfg)
    df300.to_parquet(DERIVED_DIR / "tng300_survival_table.parquet", index=False)

    ar300 = df300[~df300["pre_quenched"]].copy()
    print(
        f"\nTNG300-1 valid MPBs: {len(df300)}/{len(sats300)}, pre_quenched={df300['pre_quenched'].sum()} "
        f"({100*df300['pre_quenched'].mean():.1f}%), at_risk={len(ar300)}, events={int(ar300['event_quenched'].sum())} "
        f"({100*ar300['event_quenched'].mean():.1f}%)",
        flush=True,
    )

    # Nonparametric hazard summary on TNG300-1
    t_grid = np.linspace(0.1, 9.0, 90)
    ar300["m200_bin"] = pd.cut(ar300["log_m200_z0"], bins=[12.0, 13.0, 14.0, 16.0], labels=["12-13", "13-14", "14+"], right=False).astype(str)
    np_rows = []
    curve_rows = []
    for axis, label in [("all", "all"), ("m200_bin", "12-13"), ("m200_bin", "13-14"), ("m200_bin", "14+")]:
        sub = ar300 if axis == "all" else ar300[ar300[axis] == label]
        if len(sub) < 20:
            continue
        t_arr = sub["time_gyr"].to_numpy(dtype=np.float64)
        e_arr = sub["event_quenched"].to_numpy(dtype=np.int64)
        surv, cumh, haz, med = m06.fit_km_na_group(t_arr, e_arr, t_grid, bandwidth=0.6)
        vp = (t_grid >= 0.2) & (t_grid <= 7.0) & np.isfinite(haz)
        h_pk = float(np.max(haz[vp]))
        t_pk = float(t_grid[vp][int(np.argmax(haz[vp]))])
        h_03 = float(haz[np.argmin(np.abs(t_grid - 0.3))])
        np_rows.append({
            "axis": axis, "stratum": label, "n_at_risk": len(sub), "n_fof": sub["fof_id"].nunique(),
            "n_events": int(e_arr.sum()), "event_frac": float(e_arr.mean()),
            "median_survival_gyr": med, "h_at_0p3": h_03, "h_peak": h_pk, "t_peak_gyr": t_pk,
            "peak_to_early_ratio": h_pk / max(h_03, 1e-6),
        })
        for ti, si, hi in zip(t_grid, surv, haz):
            curve_rows.append({"axis": axis, "stratum": label, "t_gyr": float(ti), "survival": float(si), "hazard_bw06": float(hi)})

    np_df = pd.DataFrame(np_rows)
    np_df.to_csv(RESULTS_DIR / "tng300_nonparam_summary.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(RESULTS_DIR / "tng300_nonparam_curves.csv", index=False)
    print("\n=== TNG300-1 Nonparametric Hazard Summary ===")
    print(np_df.to_string(index=False))

    # Zero-shot transfer: train on TNG100-1 (log M* >= 9.5 to match TNG300-1 resolution, and also all TNG100-1) -> evaluate on TNG300-1
    df100 = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    ar100 = df100[(~df100["pre_quenched"]) & (df100["log_mstar_tot_z0"] >= 9.5)].copy()

    h0 = float(cfg["simulation"]["cosmology"]["H0"])
    ar100_1los = m08.add_orthogonal_projections(ar100, h0)
    ar100_1los = ar100_1los[ar100_1los["los_axis"] == "los_z"].copy()
    ar300_1los = m08.add_orthogonal_projections(ar300, h0)
    ar300_1los = ar300_1los[ar300_1los["los_axis"] == "los_z"].copy()

    t_max_eval = min(float(ar100["time_gyr"].quantile(0.92)), float(ar300["time_gyr"].quantile(0.92)), 7.5)
    eval_times = np.linspace(0.5, t_max_eval, 30)
    seed = int(cfg["splits"]["seed"])

    all_m = []
    for fset_name, feats, tr_df, ev_df in [
        ("F1_3D_infall", m08.F1_FEATURES, ar100, ar300),
        ("F2_3D_z0", m08.F2_FEATURES, ar100, ar300),
        ("F3_PPS_z0", m08.F3_FEATURES, ar100_1los, ar300_1los),
    ]:
        print(f"\n--- Zero-shot TNG100-1 -> TNG300-1 ({fset_name}) ---", flush=True)
        mdf, _, _, _ = m07.fit_and_evaluate_suite(
            tr=tr_df, ev=ev_df, features=feats, eval_times=eval_times, n_boot=n_boot, seed=seed
        )
        mdf.insert(0, "feature_set", fset_name)
        all_m.append(mdf)
        print(mdf[["feature_set", "model", "c_index", "c_ci_lo", "c_ci_hi", "ibs"]].to_string(index=False))

    out_m = pd.concat(all_m, ignore_index=True)
    out_m.to_csv(RESULTS_DIR / "tng300_zero_shot_metrics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()
    cfg = load_config()
    if args.fetch:
        sats = pd.read_parquet(DERIVED_DIR / "tng300_snap99_sample.parquet")
        fetch_all_mpbs(sats, args.workers, float(cfg["storage"]["min_free_gib"]))
    run_external_validation(cfg, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
