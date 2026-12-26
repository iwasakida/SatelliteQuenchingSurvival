"""Phase 7B: Audit the DESI DR1 BGS vs TNG100-1 2D Projected Phase Space velocity-axis discrepancy."""

from __future__ import annotations

from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
import numpy as np
import pandas as pd

from common import DERIVED_DIR, RESULTS_DIR, WORK_ROOT, load_config

C_KMS = 299792.458
G_KPC_KMS2_MSUN = 4.30091e-6


def main() -> None:
    cfg = load_config()
    cosmo = FlatLambdaCDM(H0=cfg["simulation"]["cosmology"]["H0"], Om0=cfg["simulation"]["cosmology"]["Om0"])
    bgs_path = WORK_ROOT / "GalaxyPhysicalTaxonomy" / "data/raw/bgs-groups-dr1-v1.0.fits"
    with fits.open(bgs_path, memmap=True) as hdul:
        d = hdul[1].data
        df = pd.DataFrame({
            "RA": np.asarray(d["RA"], dtype=np.float64),
            "DEC": np.asarray(d["DEC"], dtype=np.float64),
            "Z": np.asarray(d["Z"], dtype=np.float64),
            "M_HALO": np.asarray(d["M_HALO"], dtype=np.float64),
            "N_SAT": np.asarray(d["N_SAT"], dtype=np.int64),
            "IGRP": np.asarray(d["IGRP"], dtype=np.int64),
            "IS_SAT": np.asarray(d["IS_SAT"]).astype(bool),
            "QUIESCENT": np.asarray(d["QUIESCENT"]).astype(bool),
            "LOGMSTAR": np.asarray(d["LOGMSTAR"], dtype=np.float64),
            "Z_ASSIGNED_FLAG": np.asarray(d["Z_ASSIGNED_FLAG"], dtype=np.int64),
        })

    df["log_mhalo"] = np.where(df["M_HALO"] > 1e5, np.log10(np.maximum(df["M_HALO"], 1.0)), df["M_HALO"])
    lowz = df[(df["Z_ASSIGNED_FLAG"] == 0) & (df["Z"] >= 0.01) & (df["Z"] <= 0.10) & (df["log_mhalo"] >= 12.0) & (df["N_SAT"] >= 1)].copy()
    cens = lowz[~lowz["IS_SAT"]].drop_duplicates("IGRP")[["IGRP", "RA", "DEC", "Z", "log_mhalo"]].rename(
        columns={"RA": "RA_C", "DEC": "DEC_C", "Z": "Z_C", "log_mhalo": "log_m200"}
    )
    sats = lowz[lowz["IS_SAT"] & (lowz["LOGMSTAR"] >= 9.0)].merge(cens, on="IGRP", how="inner")

    ra1, dec1 = np.deg2rad(sats["RA"]), np.deg2rad(sats["DEC"])
    ra2, dec2 = np.deg2rad(sats["RA_C"]), np.deg2rad(sats["DEC_C"])
    a_h = np.sin((dec1 - dec2) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra1 - ra2) / 2) ** 2
    theta = 2 * np.arcsin(np.sqrt(np.clip(a_h, 0, 1)))

    zg = np.linspace(0.005, 0.12, 200)
    da = np.interp(sats["Z_C"], zg, cosmo.angular_diameter_distance(zg).to("kpc").value)
    rhoc = np.interp(sats["Z_C"], zg, cosmo.critical_density(zg).to("Msun / kpc3").value)
    m200 = 10.0 ** sats["log_m200"].to_numpy()
    r200 = (3.0 * m200 / (4.0 * np.pi * 200.0 * rhoc)) ** (1.0 / 3.0)
    v200 = np.sqrt(G_KPC_KMS2_MSUN * m200 / np.maximum(r200, 1.0))
    sats["r_over_r200"] = (da * theta) / np.maximum(r200, 1.0)
    sats["dv_over_sig"] = (C_KMS * np.abs(sats["Z"] - sats["Z_C"]) / (1.0 + sats["Z_C"])) / np.maximum(v200 / np.sqrt(2.0), 10.0)
    sats["quenched"] = sats["QUIESCENT"].astype(int)

    tng = pd.read_parquet(DERIVED_DIR / "tng_pps_quenched_pred_test.parquet").rename(
        columns={"log_m200_z0": "log_m200", "r_proj_over_r200": "r_over_r200", "abs_dv_over_sigma": "dv_over_sig", "quenched_z0": "quenched"}
    )

    # Check within fixed halo mass bins: 1D velocity profile inside R/R200 < 1.0
    v_edges = [0.0, 0.5, 1.0, 1.5, 2.5]
    m_edges = [12.0, 13.0, 14.0, 16.0]
    m_labels = ["12-13", "13-14", "14+"]

    rows = []
    for src, sub in [("DESI_BGS", sats), ("TNG100_1", tng)]:
        sub = sub[sub["r_over_r200"] < 1.0].copy()
        sub["m200_bin"] = pd.cut(sub["log_m200"], bins=m_edges, labels=m_labels, right=False).astype(str)
        sub["v_bin"] = pd.cut(sub["dv_over_sig"], bins=v_edges, right=False)
        for mb in m_labels:
            for vb, g in sub[sub["m200_bin"] == mb].groupby("v_bin", observed=False):
                if len(g) < 10:
                    continue
                rows.append({
                    "source": src,
                    "m200_bin": mb,
                    "v_bin": str(vb),
                    "v_mid": 0.5 * (vb.left + vb.right),
                    "n": len(g),
                    "qfrac": float(g["quenched"].mean()),
                    "med_log_m200": float(g["log_m200"].median()),
                })
    vdf = pd.DataFrame(rows)
    vdf.to_csv(RESULTS_DIR / "desi_tng_velocity_audit.csv", index=False)

    piv = vdf.pivot(index=["m200_bin", "v_mid"], columns="source", values="qfrac").dropna()
    r_vel = float(piv["DESI_BGS"].corr(piv["TNG100_1"]))
    print(vdf.to_string(index=False))
    print(f"\nWithin fixed M200 bins & R/R200 < 1, velocity-bin Pearson r (DESI vs TNG, {len(piv)} bins) = {r_vel:.3f}")


if __name__ == "__main__":
    main()
