"""Phase 1B: Fetch a small stratified pilot of SubLink MPB files and audit schema, size, and speed."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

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
)


def select_pilot_sample(sats: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[int]]:
    rng = np.random.default_rng(int(cfg["pilot"]["seed"]))
    max_sats = int(cfg["pilot"]["max_satellites"])
    bins = cfg["selection"]["m200_bins"]
    sats = sats.copy()
    sats["m200_bin"] = pd.cut(sats["log_m200_z0"], bins=bins, right=False).astype(str)

    # Pick stratified FoF groups: 4 small groups, 3 large groups, 1 cluster (or available)
    targets = {0: 4, 1: 3, 2: 1}
    chosen_fofs = []
    for idx, (_, sub) in enumerate(sats.groupby("m200_bin", observed=False)):
        fofs = sub["fof_id"].unique()
        k = min(targets.get(idx, 2), len(fofs))
        if k > 0:
            picked = rng.choice(fofs, size=k, replace=False)
            chosen_fofs.extend(int(x) for x in picked)

    pilot = sats[sats["fof_id"].isin(chosen_fofs)].copy()
    if len(pilot) > max_sats:
        # Keep all satellites from smaller groups and subsample the cluster cleanly
        pilot = pilot.sample(n=max_sats, random_state=int(cfg["pilot"]["seed"])).sort_values(["fof_id", "subfind_id"])
    centrals = sorted(int(x) for x in pilot["host_central_id"].unique())
    return pilot, centrals


def fetch_mpb(subfind_id: int, out_dir: Path, min_free_gib: float) -> tuple[str, int]:
    url = f"{TNG_API}/snapshots/99/subhalos/{subfind_id}/sublink/mpb.hdf5"
    dest = out_dir / f"mpb_{subfind_id}.hdf5"
    status = download_tng_file(url, dest, kind="hdf5", record=False, min_free_gib=min_free_gib)
    return status, dest.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-sats", type=int, default=None, help="Override max pilot satellites")
    args = parser.parse_args()

    cfg = load_config()
    if args.max_sats is not None:
        cfg["pilot"]["max_satellites"] = args.max_sats
    min_free = float(cfg["storage"]["min_free_gib"])

    sats = pd.read_parquet(DERIVED_DIR / "snap99_satellites.parquet")
    pilot, centrals = select_pilot_sample(sats, cfg)
    pilot.to_parquet(DERIVED_DIR / "pilot_satellites.parquet", index=False)

    mpb_dir = RAW_DIR / "mpb"
    mpb_dir.mkdir(parents=True, exist_ok=True)

    all_ids = sorted(set(int(x) for x in pilot["subfind_id"]).union(centrals))
    t0 = time.time()
    n_ok = 0
    n_cached = 0
    n_fail = 0
    total_bytes = 0
    failures: list[tuple[int, str]] = []

    for i, sid in enumerate(all_ids, 1):
        try:
            status, sz = fetch_mpb(sid, mpb_dir, min_free)
            total_bytes += sz
            if status == "cached":
                n_cached += 1
            else:
                n_ok += 1
        except Exception as exc:
            n_fail += 1
            failures.append((sid, str(exc)))
        if i % 25 == 0 or i == len(all_ids):
            elapsed = time.time() - t0
            print(
                f"[{i}/{len(all_ids)}] downloaded={n_ok} cached={n_cached} fail={n_fail} "
                f"total={total_bytes/1e6:.2f} MB elapsed={elapsed:.1f}s",
                flush=True,
            )

    elapsed = time.time() - t0
    avg_kb = (total_bytes / max(n_ok + n_cached, 1)) / 1024.0
    n_full_unique = len(set(int(x) for x in sats["subfind_id"]).union(int(x) for x in sats["host_central_id"]))
    est_full_gb = (avg_kb * n_full_unique) / (1024.0 * 1024.0)
    rate_per_s = n_ok / max(elapsed, 1e-6) if n_ok > 0 else float("nan")
    est_full_min = (n_full_unique / rate_per_s / 60.0) if (n_ok > 0 and rate_per_s > 0) else float("nan")

    # Inspect schema of first successful MPB file
    sample_files = sorted(mpb_dir.glob("mpb_*.hdf5"))
    schema_lines = []
    if sample_files:
        with h5py.File(sample_files[0], "r") as hf:
            schema_lines.append(f"Sample file: {sample_files[0].name} ({sample_files[0].stat().st_size} bytes)")
            for k in sorted(hf.keys()):
                obj = hf[k]
                if isinstance(obj, h5py.Dataset):
                    schema_lines.append(f"  {k}: shape={obj.shape}, dtype={obj.dtype}")

    free_gib = check_disk_guard(min_free)
    report = [
        "# Phase 1B Pilot MPB Audit",
        "",
        f"- Pilot satellites: {len(pilot)} across {pilot['fof_id'].nunique()} FoF groups (+ {len(centrals)} host centrals)",
        f"- Unique MPB targets requested: {len(all_ids)}",
        f"- Downloaded: {n_ok}, Cached: {n_cached}, Failed: {n_fail}",
        f"- Pilot MPB total size: {total_bytes / 1e6:.2f} MB (mean {avg_kb:.1f} KB/file)",
        f"- Elapsed: {elapsed:.1f} s (rate: {rate_per_s:.2f} files/s)",
        f"- Projected full sample ({n_full_unique} unique subhalos): ~{est_full_gb:.2f} GB, ~{est_full_min:.1f} min",
        f"- Disk free: {free_gib:.2f} GiB",
        "",
        "## MPB HDF5 Schema",
        "```text",
        *schema_lines,
        "```",
    ]
    if failures:
        report.append("\n## Failures (first 10)")
        for sid, msg in failures[:10]:
            report.append(f"- {sid}: {msg}")

    out_path = RESULTS_DIR / "pilot_mpb_audit.md"
    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
