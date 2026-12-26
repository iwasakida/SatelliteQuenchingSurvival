"""Phase 2: Boundary-value unit tests for survival labels, censoring, competing risks, and periodic geometry."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import periodic_delta  # noqa: E402
from importlib import import_module  # noqa: E402

surv = import_module("03_build_survival_table")


def test_normal_quenching_event():
    # Star-forming at infall (idx=2), drops below -11 at idx=5 and stays below
    log_ssfr = np.array([-9.8, -9.9, -10.0, -10.2, -10.5, -11.2, -12.0, -13.0])
    q_idx, pre_q = surv.find_quench_index(log_ssfr, infall_idx=2, threshold=-11.0, consec=2)
    assert pre_q is False
    assert q_idx == 5


def test_right_censored_star_forming_at_z0():
    log_ssfr = np.array([-9.8, -10.0, -10.1, -10.3, -10.4, -10.6])
    q_idx, pre_q = surv.find_quench_index(log_ssfr, infall_idx=2, threshold=-11.0, consec=2)
    assert pre_q is False
    assert q_idx is None


def test_pre_quenched_at_infall():
    log_ssfr = np.array([-10.2, -11.5, -12.0, -12.5, -13.0])
    q_idx, pre_q = surv.find_quench_index(log_ssfr, infall_idx=2, threshold=-11.0, consec=2)
    assert pre_q is True
    assert q_idx is None


def test_transient_dip_and_rejuvenation_not_misclassified():
    # Dips below -11 at idx=4 for 1 snap, recovers, then permanently quenches at idx=7
    log_ssfr = np.array([-9.8, -9.9, -10.0, -10.4, -11.2, -10.5, -10.8, -11.3, -12.1])
    q_idx, pre_q = surv.find_quench_index(log_ssfr, infall_idx=2, threshold=-11.0, consec=2)
    assert pre_q is False
    assert q_idx == 7

    # Dips for 2 snaps but rejuvenates and is SF at z=0 -> right-censored
    log_ssfr_rej = np.array([-9.8, -10.0, -10.1, -11.5, -11.6, -10.2, -10.1])
    q_idx2, pre_q2 = surv.find_quench_index(log_ssfr_rej, infall_idx=1, threshold=-11.0, consec=2)
    assert pre_q2 is False
    assert q_idx2 is None


def test_splashback_first_vs_last_infall():
    snaps = np.arange(90, 100)
    is_sat = np.array([False, False, True, True, True, True, True, True, True, True])
    log_m200 = np.array([11.5, 11.6, 12.5, 12.6, 12.6, 12.6, 12.7, 12.7, 12.7, 12.8])
    # Crosses inside R200 at idx=2, exits at idx=5, re-enters at idx=7
    r3d_over_r200 = np.array([2.5, 1.8, 0.9, 0.5, 0.8, 1.3, 1.2, 0.9, 0.6, 0.4])
    same_host = np.array([False, False, True, True, True, True, True, True, True, True])

    res = surv.extract_infall_indices(snaps, is_sat, log_m200, r3d_over_r200, same_host, min_log_m200=12.0)
    assert res["infall_host"] == 2
    assert res["infall_any"] == 2
    assert res["infall_last"] == 7


def test_competing_risk_boundary():
    # Censored -> 0
    assert surv.classify_competing_risk(0, np.nan, [10.0], window_gyr=0.5) == 0
    # Exactly on boundary |10.5 - 10.0| == 0.5 -> merger-associated (2)
    assert surv.classify_competing_risk(1, 10.5, [10.0], window_gyr=0.5) == 2
    # Outside boundary -> environmental (1)
    assert surv.classify_competing_risk(1, 10.51, [10.0], window_gyr=0.5) == 1
    # No merger -> environmental (1)
    assert surv.classify_competing_risk(1, 10.5, [], window_gyr=0.5) == 1


def test_periodic_boundary_distance():
    box = 75000.0
    pos1 = np.array([[100.0, 74950.0, 30000.0]])
    pos2 = np.array([[74900.0, 50.0, 30000.0]])
    d = periodic_delta(pos1, pos2, box_size=box)
    assert np.allclose(d, [[200.0, -100.0, 0.0]])
