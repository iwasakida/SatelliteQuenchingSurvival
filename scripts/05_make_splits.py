"""Phase 3B: Create and lock FoF-group-stratified Train/Val/Test (60/20/20) split with leak verification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import DERIVED_DIR, RESULTS_DIR, load_config


def make_fof_splits(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    seed = int(cfg["splits"]["seed"])
    train_frac = float(cfg["splits"]["train_frac"])
    val_frac = float(cfg["splits"]["val_frac"])
    bins = cfg["selection"]["m200_bins"]

    rng = np.random.default_rng(seed)

    # Group-level table for stratification
    grp = (
        df.groupby("fof_id", as_index=False)
        .agg(log_m200_z0=("log_m200_z0", "first"), n_sat=("subfind_id", "count"))
        .sort_values("fof_id")
        .reset_index(drop=True)
    )
    grp["m200_stratum"] = pd.cut(grp["log_m200_z0"], bins=bins, right=False).astype(str)

    fof_to_split: dict[int, str] = {}
    fof_to_stratum: dict[int, str] = {}

    for stratum, sub in grp.groupby("m200_stratum", sort=True):
        fofs = sub["fof_id"].to_numpy(dtype=np.int64)
        # Shuffle deterministically within stratum, then assign 60/20/20
        perm = rng.permutation(fofs)
        n = len(perm)
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1
        for i, fid in enumerate(perm):
            if i < n_train:
                sp = "train"
            elif i < n_train + n_val:
                sp = "val"
            else:
                sp = "test"
            fof_to_split[int(fid)] = sp
            fof_to_stratum[int(fid)] = str(stratum)

    split_df = pd.DataFrame({
        "subfind_id": df["subfind_id"].astype(np.int64),
        "fof_id": df["fof_id"].astype(np.int64),
        "split": df["fof_id"].map(fof_to_split),
        "stratum": df["fof_id"].map(fof_to_stratum),
    })

    # Strict leak check
    train_fofs = set(split_df.loc[split_df["split"] == "train", "fof_id"])
    val_fofs = set(split_df.loc[split_df["split"] == "val", "fof_id"])
    test_fofs = set(split_df.loc[split_df["split"] == "test", "fof_id"])
    assert train_fofs.isdisjoint(val_fofs), "FoF leak between train and val!"
    assert train_fofs.isdisjoint(test_fofs), "FoF leak between train and test!"
    assert val_fofs.isdisjoint(test_fofs), "FoF leak between val and test!"
    assert split_df["split"].isin(["train", "val", "test"]).all(), "Invalid split assignment!"

    return split_df


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(DERIVED_DIR / "survival_table.parquet")
    split_df = make_fof_splits(df, cfg)
    split_df.to_parquet(DERIVED_DIR / "split_assignment.parquet", index=False)

    merged = df.merge(split_df[["subfind_id", "split", "stratum"]], on="subfind_id", how="inner")
    lines = ["# FoF-Stratified Split Summary", ""]
    for sp in ("train", "val", "test"):
        sub = merged[merged["split"] == sp]
        ar = sub[~sub["pre_quenched"]]
        lines.append(
            f"- **{sp}**: N_all={len(sub)}, N_fof={sub['fof_id'].nunique()}, "
            f"pre_quenched={int(sub['pre_quenched'].sum())} ({100*sub['pre_quenched'].mean():.1f}%), "
            f"at_risk={len(ar)}, events={int(ar['event_quenched'].sum())} ({100*ar['event_quenched'].mean():.1f}%)"
        )
    lines.append("\n## By Stratum and Split (N_sat / N_fof)")
    for (st, sp), sub in merged.groupby(["stratum", "split"], sort=True):
        lines.append(f"- {st} | {sp}: {len(sub)} sats / {sub['fof_id'].nunique()} FoF groups")

    out = "\n".join(lines) + "\n"
    (RESULTS_DIR / "split_summary.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
