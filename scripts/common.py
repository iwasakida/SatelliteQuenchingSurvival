"""Shared utilities for SatelliteQuenchingSurvival (Topic 33)."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from time import sleep
from urllib.parse import urlsplit

from astropy.cosmology import FlatLambdaCDM
import h5py
import numpy as np
import pandas as pd
import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

TNG_BASE = "https://www.tng-project.org"
TNG_API = f"{TNG_BASE}/api/TNG100-1"

for _d in (RAW_DIR, DERIVED_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or (ROOT / "configs" / "pilot.yaml")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def check_disk_guard(min_free_gib: float = 30.0) -> float:
    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Disk free space {free_gib:.2f} GiB is below guard {min_free_gib:.2f} GiB. Halting downloads."
        )
    return free_gib


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def record_manifest(path: Path, url: str) -> None:
    manifest_path = DATA_DIR / "manifest.csv"
    header = ["source_url", "recorded_at_utc", "filename", "bytes", "sha256", "access_terms"]
    if not manifest_path.exists():
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)
    rel = str(path.relative_to(DATA_DIR))
    digest = sha256_file(path)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r["filename"] == rel and r["sha256"] == digest for r in rows):
        return
    with manifest_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            url,
            datetime.now(timezone.utc).isoformat(),
            rel,
            path.stat().st_size,
            digest,
            "https://www.tng-project.org/data/ (IllustrisTNG Public Data Release)",
        ])


def get_tng_api_key() -> str:
    key = os.environ.get("TNG_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "TNG_API_KEY is not set. Run with --env-file .env.tng or --env-file ../GalaxyMergerMemory/.env.tng"
        )
    return key


@contextmanager
def tng_stream(url: str, key: str, timeout: tuple[int, int] = (15, 180)):
    origin = urlsplit(url)
    if origin.scheme != "https" or origin.netloc != "www.tng-project.org":
        raise ValueError(f"Unsupported origin: {url}")
    headers = {"api-key": key}
    with requests.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=False) as resp:
        if resp.status_code not in (301, 302, 303, 307, 308):
            yield resp
            return
        loc = resp.headers.get("Location", "")
        loc_origin = urlsplit(loc)
        if loc_origin.scheme != "https" or loc_origin.netloc not in {
            "data-eu.tng-project.org",
            "data-us.tng-project.org",
            "www.tng-project.org",
        }:
            raise ValueError(f"Unexpected redirect origin: {loc}")
        # Follow redirect without leaking api-key to storage host unless same host
        fwd_headers = headers if loc_origin.netloc == "www.tng-project.org" else {}
        with requests.get(loc, headers=fwd_headers, timeout=timeout, stream=True, allow_redirects=False) as resp2:
            yield resp2


def download_tng_file(
    url: str,
    dest: Path,
    kind: str = "hdf5",
    key: str | None = None,
    record: bool = True,
    retries: int = 3,
    min_free_gib: float = 30.0,
) -> str:
    def validate(p: Path) -> None:
        if not p.exists() or p.stat().st_size == 0:
            raise ValueError(f"{p.name}: empty file")
        if kind == "hdf5":
            if not h5py.is_hdf5(p):
                raise ValueError(f"{p.name}: not a valid HDF5 file")
            with h5py.File(p, "r") as hf:
                if len(hf.keys()) == 0:
                    raise ValueError(f"{p.name}: empty HDF5 root")
        elif kind == "json":
            json.loads(p.read_text(encoding="utf-8"))

    if dest.exists():
        validate(dest)
        return "cached"

    check_disk_guard(min_free_gib)
    api_key = key or get_tng_api_key()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with tng_stream(url, api_key) as resp:
                if resp.status_code in (401, 403):
                    raise PermissionError(f"HTTP {resp.status_code} for {url}")
                if resp.status_code == 404:
                    raise FileNotFoundError(f"HTTP 404 for {url}")
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise RuntimeError(f"Transient HTTP {resp.status_code} for {url}")
                resp.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out.write(chunk)
            validate(tmp)
            tmp.replace(dest)
            if record:
                record_manifest(dest, url)
            return "downloaded"
        except (PermissionError, FileNotFoundError):
            if tmp.exists():
                tmp.unlink()
            raise
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 < retries:
                sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def load_snapshot_times(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    local_snaps = RAW_DIR / "snapshots_api.json"
    shared_snaps = WORK_ROOT / "GalaxyMergerMemory" / "data" / "raw" / "snapshots_api.json"
    snaps_path = local_snaps if local_snaps.exists() else shared_snaps
    if not snaps_path.exists():
        raise FileNotFoundError("snapshots_api.json not found locally or in GalaxyMergerMemory")

    snaps = json.loads(snaps_path.read_text(encoding="utf-8"))
    cosmo = FlatLambdaCDM(
        H0=cfg["simulation"]["cosmology"]["H0"],
        Om0=cfg["simulation"]["cosmology"]["Om0"],
    )
    rows = []
    for s in snaps:
        snap_num = int(s["number"])
        z = float(s["redshift"])
        a = 1.0 / (1.0 + z)
        age_gyr = float(cosmo.age(z).value)
        rows.append({"snap": snap_num, "redshift": z, "scale_factor": a, "age_gyr": age_gyr})
    df = pd.DataFrame(rows).sort_values("snap").reset_index(drop=True)
    t0 = float(df.loc[df["snap"] == 99, "age_gyr"].iloc[0])
    df["lookback_gyr"] = t0 - df["age_gyr"]
    return df


def periodic_delta(pos1: np.ndarray, pos2: np.ndarray, box_size: float = 75000.0) -> np.ndarray:
    """Minimum-image displacement pos1 - pos2 in a periodic cubic box."""
    delta = np.asarray(pos1, dtype=np.float64) - np.asarray(pos2, dtype=np.float64)
    delta -= box_size * np.round(delta / box_size)
    return delta
