"""Phase 3A: Resumable concurrent fetcher for all TNG100-1 eligible satellite & host-central SubLink MPBs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import h5py
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from common import (
    DERIVED_DIR,
    RAW_DIR,
    TNG_API,
    check_disk_guard,
    get_tng_api_key,
    load_config,
)


_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        _thread_local.session = s
    return _thread_local.session


def fetch_one_mpb(subfind_id: int, out_dir: Path, api_key: str, retries: int = 3) -> tuple[int, str, int]:
    dest = out_dir / f"mpb_{subfind_id}.hdf5"
    if dest.exists() and dest.stat().st_size > 0:
        return subfind_id, "cached", dest.stat().st_size

    url = f"{TNG_API}/snapshots/99/subhalos/{subfind_id}/sublink/mpb.hdf5"
    tmp = out_dir / f"mpb_{subfind_id}.hdf5.part"
    sess = get_session()
    headers = {"api-key": api_key}

    last_err = ""
    for attempt in range(retries):
        try:
            with sess.get(url, headers=headers, timeout=(15, 120), stream=True, allow_redirects=False) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location", "")
                    loc_origin = urlsplit(loc)
                    if loc_origin.scheme != "https" or loc_origin.netloc not in {
                        "data-eu.tng-project.org",
                        "data-us.tng-project.org",
                        "www.tng-project.org",
                    }:
                        return subfind_id, f"error:bad_redirect:{loc}", 0
                    fwd = headers if loc_origin.netloc == "www.tng-project.org" else {}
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12, help="Concurrent download workers")
    parser.add_argument("--min-log-mstar", type=float, default=None, help="Optional subset mass threshold")
    args = parser.parse_args()

    cfg = load_config()
    min_free = float(cfg["storage"]["min_free_gib"])
    check_disk_guard(min_free)
    api_key = get_tng_api_key()

    sats = pd.read_parquet(DERIVED_DIR / "snap99_satellites.parquet")
    if args.min_log_mstar is not None:
        sats = sats[sats["log_mstar_tot_z0"] >= args.min_log_mstar]

    mpb_dir = RAW_DIR / "mpb"
    mpb_dir.mkdir(parents=True, exist_ok=True)

    # Load known 404s to avoid re-fetching
    f404_path = DERIVED_DIR / "mpb_404_ids.txt"
    known_404: set[int] = set()
    if f404_path.exists():
        known_404 = {int(x.strip()) for x in f404_path.read_text().splitlines() if x.strip().isdigit()}

    all_ids = sorted(set(int(x) for x in sats["subfind_id"]).union(int(x) for x in sats["host_central_id"]))
    todo_ids = [sid for sid in all_ids if sid not in known_404 and not (mpb_dir / f"mpb_{sid}.hdf5").exists()]

    print(
        f"Total targets: {len(all_ids)}, already cached: {len(all_ids) - len(todo_ids) - len(known_404)}, "
        f"known 404: {len(known_404)}, remaining to fetch: {len(todo_ids)} (workers={args.workers})",
        flush=True,
    )
    if not todo_ids:
        print("Nothing to download.", flush=True)
        return

    t0 = time.time()
    n_dl = 0
    n_404 = 0
    n_err = 0
    bytes_dl = 0
    new_404s: list[int] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_one_mpb, sid, mpb_dir, api_key) for sid in todo_ids]
        for idx, fut in enumerate(as_completed(futs), 1):
            sid, status, sz = fut.result()
            if status == "downloaded":
                n_dl += 1
                bytes_dl += sz
            elif status == "404":
                n_404 += 1
                new_404s.append(sid)
            elif status != "cached":
                n_err += 1
                if n_err <= 20:
                    print(f"  WARN sid={sid}: {status}", flush=True)

            if idx % 200 == 0 or idx == len(todo_ids):
                elapsed = time.time() - t0
                rate = idx / max(elapsed, 1e-6)
                eta_min = (len(todo_ids) - idx) / max(rate, 1e-6) / 60.0
                print(
                    f"[{idx}/{len(todo_ids)}] dl={n_dl} 404={n_404} err={n_err} "
                    f"size={bytes_dl/1e6:.1f} MB rate={rate:.2f}/s ETA={eta_min:.1f} min",
                    flush=True,
                )
                check_disk_guard(min_free)

    if new_404s:
        all_404 = sorted(known_404.union(new_404s))
        f404_path.write_text("\n".join(str(x) for x in all_404) + "\n", encoding="utf-8")

    print(
        f"Done in {(time.time()-t0)/60.0:.2f} min: dl={n_dl} ({bytes_dl/1e6:.1f} MB), 404={n_404}, err={n_err}",
        flush=True,
    )


if __name__ == "__main__":
    main()
