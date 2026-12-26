"""Verify that key numbers reported in paper/manuscript.tex match results/*.csv exactly."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEX = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")


def assert_in_tex(token: str, desc: str) -> None:
    assert token in TEX, f"MISMATCH ({desc}): '{token}' not found in paper/manuscript.tex"


def main() -> None:
    test_m = pd.read_csv(RESULTS / "test_final_metrics.csv")
    dth_f1 = test_m[(test_m["feature_set"] == "F1_3D_infall") & (test_m["model"] == "Discrete-Hazard-HGB")].iloc[0]
    rsf_f1 = test_m[(test_m["feature_set"] == "F1_3D_infall") & (test_m["model"] == "RSF")].iloc[0]
    rsf_f3 = test_m[(test_m["feature_set"] == "F3_PPS_z0") & (test_m["model"] == "RSF")].iloc[0]

    assert_in_tex(f"{dth_f1['c_index']:.3f}", "DTH F1 C-index")
    assert_in_tex(f"{dth_f1['ibs']:.4f}", "DTH F1 IBS")
    assert_in_tex(f"{rsf_f1['c_index']:.3f}", "RSF F1 C-index")
    assert_in_tex(f"{rsf_f1['ibs']:.4f}", "RSF F1 IBS")
    assert_in_tex(f"{rsf_f3['c_index']:.3f}", "RSF F3 C-index")

    imp = pd.read_csv(RESULTS / "test_feature_importance.csv")
    assert_in_tex(f"{imp.iloc[0]['delta_c_mean']:.3f}", "Top feature importance (fgas)")
    assert_in_tex(f"{imp.iloc[1]['delta_c_mean']:.3f}", "2nd feature importance (M200)")

    np_sum = pd.read_csv(RESULTS / "nonparam_summary_all.csv")
    all_row = np_sum[np_sum["axis"] == "all"].iloc[0]
    assert_in_tex(f"{all_row['peak_to_early_ratio']:.2f}", "Overall hazard peak-to-early ratio")
    assert_in_tex(f"{all_row['median_survival_gyr']:.2f}", "Overall median survival")

    t300 = pd.read_csv(RESULTS / "tng300_zero_shot_metrics.csv")
    t300_f1 = t300[(t300["feature_set"] == "F1_3D_infall") & (t300["model"] == "Discrete-Hazard-HGB")].iloc[0]
    t300_f3 = t300[(t300["feature_set"] == "F3_PPS_z0") & (t300["model"] == "Discrete-Hazard-HGB")].iloc[0]
    assert_in_tex(f"{t300_f1['c_index']:.3f}", "TNG300 F1 DTH C-index")
    assert_in_tex(f"{t300_f3['c_index']:.3f}", "TNG300 F3 DTH C-index")

    sb = pd.read_csv(RESULTS / "z05_survivor_bias_curves.csv").iloc[-1]
    assert_in_tex(f"{sb['cif_quench_forward']:.3f}", "z=0.5 forward CIF_quench")
    assert_in_tex(f"{sb['cif_disrupt_forward']:.3f}", "z=0.5 forward CIF_disrupt")
    assert_in_tex(f"{sb['quench_prob_survivor_only']:.3f}", "z=0.5 survivor-only 1-KM")

    # Verify all referenced PDF figures exist
    for fig_name in [
        "fig01_sample_and_prequenched.pdf",
        "fig02_hazard_and_survival.pdf",
        "fig03_competing_risks_cif.pdf",
        "fig04_model_and_pps_comparison.pdf",
        "fig05_desi_vs_tng_pps.pdf",
        "fig06_calibration_and_importance.pdf",
        "fig07_tng300_and_survivor_bias.pdf",
    ]:
        assert (ROOT / "figures" / fig_name).exists(), f"Missing figure {fig_name}"

    print("ALL MANUSCRIPT NUMBERS AND FIGURE LINKS VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
