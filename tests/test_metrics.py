"""Unit & contract tests for ORCS Humanoid Dodge Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path

from orcs_project.config import ACCURACY_TARGET, RESULTS_DIR
from orcs_project.metrics import (
    ThrowTracker,
    aggregate_seed_results,
    mcnemar_exact_pvalue,
    wilson_ci,
)


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(15, 16)
    assert 0.65 < lo < 0.9375 < hi < 1.0
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson_ci(0, 16)
    assert lo0 == 0.0 and 0.1 < hi0 < 0.3
    lo1, hi1 = wilson_ci(16, 16)
    assert 0.7 < lo1 < 0.9 and hi1 == 1.0


def test_mcnemar_exact_pvalue():
    assert mcnemar_exact_pvalue(0, 0) == 1.0
    assert mcnemar_exact_pvalue(10, 10) == 1.0
    assert mcnemar_exact_pvalue(15, 0) < 1e-4
    p = mcnemar_exact_pvalue(6, 0)
    assert math.isclose(p, 2.0 / (2**6), rel_tol=1e-9)


def test_throw_tracker_separates_dodged_hits_and_censored():
    tr = ThrowTracker(num_envs=3)
    # Step 0: env 0 and env 1 launch throws (counter jumps 0 -> 50); env 2 stays parked.
    tr.update([50, 50, 0], [True, True, True], [2.5, 2.5, 8.0], [2.2, 2.2, 7.8], [False, False, False], [False, False, False], [False, False, False])
    # Step 1: env 0 approaches then clears; env 1 gets hit mid-flight; env 2 launches.
    tr.update([49, 0, 50], [True, True, True], [0.6, 0.12, 2.4], [0.3, 0.0, 2.1], [False, True, False], [False, False, False], [False, False, False])
    # Step 2: env 0 completes flight window cleanly; env 2 hits timeout while still mid-flight (censored!).
    tr.update([0, 0, 0], [True, False, True], [1.2, 0.0, 1.5], [0.9, 0.0, 1.2], [False, False, False], [False, False, False], [False, False, True])

    s = tr.to_summary()
    assert s["total_launched"] == 3
    assert s["dodged"] == 1
    assert s["hits"] == 1
    assert s["censored_timeout"] == 1
    assert s["resolved_total"] == 2
    assert math.isclose(s["dodge_accuracy"], 0.5)


def test_aggregate_seed_results():
    r1 = {
        "seed": 1,
        "num_episodes": 2,
        "episodes_survived": 2,
        "episodes_hit": 0,
        "episodes_fall": 0,
        "episode_survival_accuracy": 1.0,
        "episode_outcomes": ["survived", "survived"],
        "episode_returns": [10.0, 11.0],
        "episode_survival_s": [10.0, 10.0],
        "episode_mean_action_l2": [1.2, 1.1],
        "episode_max_station_drift_m": [0.4, 0.5],
        "resolved_min_pelvis_distances": [0.6, 0.7],
        "resolved_min_body_surface_distances": [0.3, 0.4],
        "throws": {
            "total_launched": 6,
            "dodged": 5,
            "hits": 0,
            "unresolved_fall": 0,
            "censored_timeout": 1,
            "resolved_total": 5,
            "dodge_accuracy": 1.0,
        },
        "wall_time_s": 1.5,
    }
    agg = aggregate_seed_results([r1], target=ACCURACY_TARGET)
    assert agg["passes_90_episode_survival"] is True
    assert agg["passes_90_throw_dodge"] is True
    assert agg["throws"]["censored_timeout"] == 1


def test_benchmark_report_passes_90_pct_if_present():
    report_path = Path(RESULTS_DIR) / "benchmark_report.json"
    if not report_path.is_file():
        return
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["integrity"]["all_checks_passed"] is True
    assert data["benchmark"]["overall_gate_passed"] is True
    rel = data["benchmark"]["primary"]["release"]
    assert rel["episode_survival_accuracy"] >= ACCURACY_TARGET
    assert rel["throws"]["dodge_accuracy"] >= ACCURACY_TARGET
