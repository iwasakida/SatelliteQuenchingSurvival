"""Phase 0: Verify Python packages, disk space, and read-only local assets."""

import json
from pathlib import Path
import shutil
import sys

import astropy
from astropy.io import fits
import h5py
import lifelines
import matplotlib
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn
import sksurv
import yaml


ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    lines = []
    lines.append(f"Python: {sys.version.split()[0]}")
    for name, mod in [
        ("numpy", np),
        ("scipy", scipy),
        ("pandas", pd),
        ("pyarrow", pyarrow),
        ("h5py", h5py),
        ("astropy", astropy),
        ("scikit-learn", sklearn),
        ("lifelines", lifelines),
        ("scikit-survival", sksurv),
        ("matplotlib", matplotlib),
    ]:
        lines.append(f"  {name}: {getattr(mod, '__version__', 'unknown')}")

    usage = shutil.disk_usage(ROOT)
    free_gib = usage.free / (1024**3)
    lines.append(f"Disk free: {free_gib:.2f} GiB (min guard: 30.00 GiB)")

    tng_env = WORK_ROOT / "GalaxyMergerMemory" / ".env.tng"
    lines.append(f"Existing TNG env file present: {tng_env.exists()}")

    snaps_path = WORK_ROOT / "GalaxyMergerMemory" / "data" / "raw" / "snapshots_api.json"
    if snaps_path.exists():
        snaps = json.loads(snaps_path.read_text())
        lines.append(f"TNG100-1 snapshots_api.json: {len(snaps)} snapshots (snap 0 z={snaps[0]['redshift']:.2f}, snap 99 z={snaps[-1]['redshift']:.4f})")
    else:
        lines.append("TNG100-1 snapshots_api.json: NOT FOUND")

    bgs_path = WORK_ROOT / "GalaxyPhysicalTaxonomy" / "data" / "raw" / "bgs-groups-dr1-v1.0.fits"
    if bgs_path.exists():
        with fits.open(bgs_path, memmap=True) as hdul:
            lines.append(f"DESI BGS Group Catalog: {len(hdul)} HDUs")
            for idx, hdu in enumerate(hdul):
                cols = list(hdu.columns.names) if getattr(hdu, "columns", None) is not None else []
                nrows = len(hdu.data) if hdu.data is not None else 0
                lines.append(f"  HDU {idx} ({hdu.name}): rows={nrows}, cols={cols[:15]}{'...' if len(cols) > 15 else ''}")
    else:
        lines.append("DESI BGS Group Catalog: NOT FOUND")

    out = "\n".join(lines) + "\n"
    (RESULTS / "env_check.txt").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
