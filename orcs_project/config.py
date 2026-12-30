"""Scenario, policy, and path definitions for the ORCS Humanoid Dodge Lab."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORCS_ROOT = PROJECT_ROOT / "orcs"
RESULTS_DIR = PROJECT_ROOT / "results"
RECORDINGS_DIR = RESULTS_DIR / "recordings"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

ACCURACY_TARGET = 0.90  # Required >= 90% accuracy gate
STEP_DT = 0.02          # 50 Hz control rate (sim dt=0.005 * decimation=4)
EPISODE_STEPS = 500     # 10.0 s full evaluation episode

TASK_SONIC = "Orcs-Dodge-AdaptSonic"
TASK_SUPERMIMIC = "Orcs-Dodge-AdaptSuperMimic"

DEFAULT_SEEDS = (101, 202, 303, 404)
QUICK_SEEDS = (101,)


@dataclass(frozen=True)
class PolicySpec:
    """One controller evaluated under the ORCS Dodge benchmark."""

    id: str
    label: str
    task_id: str
    mode: str  # "release" | "initial" | "zero"
    description: str
    color: str


POLICIES: dict[str, PolicySpec] = {
    "release": PolicySpec(
        id="release",
        label="SONIC + LoRA (release)",
        task_id=TASK_SONIC,
        mode="release",
        description="Frozen GEAR-SONIC WBC adapted with released LoRA checkpoint (model_7500.pt, 230k trainable params).",
        color="#0ea5e9",
    ),
    "initial": PolicySpec(
        id="initial",
        label="SONIC Base (zero-init LoRA)",
        task_id=TASK_SONIC,
        mode="initial",
        description="Frozen GEAR-SONIC base with zero-initialized LoRA — bit-exact untrained baseline.",
        color="#f97316",
    ),
    "zero": PolicySpec(
        id="zero",
        label="Zero-Action Stander",
        task_id=TASK_SONIC,
        mode="zero",
        description="Outputs zero joint delta targets (holds default knees-bent stance passively).",
        color="#64748b",
    ),
    "supermimic_initial": PolicySpec(
        id="supermimic_initial",
        label="SuperMimic Base (zero-init LoRA)",
        task_id=TASK_SUPERMIMIC,
        mode="initial",
        description="Frozen SuperMimic base with zero-initialized LoRA — alternate ORCS WBC baseline.",
        color="#a855f7",
    ),
}


@dataclass(frozen=True)
class ScenarioSpec:
    """One evaluation condition applied cleanly on top of play=True defaults."""

    id: str
    label: str
    description: str
    is_primary: bool = False
    enable_obs_noise: bool = False
    throw_overrides: dict[str, Any] = field(default_factory=dict)
    default_num_envs: int = 16
    default_seeds: tuple[int, ...] = (101,)


SCENARIOS: dict[str, ScenarioSpec] = {
    "nominal_eval": ScenarioSpec(
        id="nominal_eval",
        label="Nominal Eval (ORCS Official)",
        description=(
            "Exact Orcs-Dodge-AdaptSonic play=True configuration: 2.0–3.0 m cone (±25°), "
            "0.55–0.62 s flight window, 50% low-arc / 50% descending, 1.0–4.0 s interval, "
            "0.1 m aim noise, stand_fraction=0."
        ),
        is_primary=True,
        default_num_envs=16,
        default_seeds=DEFAULT_SEEDS,
    ),
    "noisy_eval": ScenarioSpec(
        id="noisy_eval",
        label="Sensor Noise (Sim2Real)",
        description=(
            "Nominal throw model with ORCS OBS_NOISE corruption enabled on proprioceptive "
            "policy inputs (IMU, joint encoders, gravity)."
        ),
        enable_obs_noise=True,
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
    "laser_aim": ScenarioSpec(
        id="laser_aim",
        label="Zero Aim Jitter",
        description="Removes throw aim_noise (0.0 m) so every ball targets the robot's predicted XY directly.",
        throw_overrides={"aim_noise": 0.0},
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
    "low_arc_heavy": ScenarioSpec(
        id="low_arc_heavy",
        label="Low-Arc Torso/Head Shots",
        description="100% rising waist-to-head trajectories (low_arc_fraction=1.0), eliminating easy descending drops.",
        throw_overrides={"low_arc_fraction": 1.0},
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
    "rapid_barrage": ScenarioSpec(
        id="rapid_barrage",
        label="Rapid Barrage",
        description="Halves throw recovery interval to 0.8–1.8 s for continuous multi-dodge pressure.",
        throw_overrides={"interval_range_s": (0.8, 1.8)},
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
    "wide_angle": ScenarioSpec(
        id="wide_angle",
        label="Wide Cone (±55°)",
        description="More than doubles the frontal launch bearing cone from ±25° to ±55°.",
        throw_overrides={"angle_deg": 55.0},
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
    "fast_reaction": ScenarioSpec(
        id="fast_reaction",
        label="Fast Reaction (0.42–0.50 s)",
        description="Out-of-distribution speed stress test tightening flight time from 0.55–0.62 s to 0.42–0.50 s.",
        throw_overrides={"flight_time_range": (0.42, 0.50)},
        default_num_envs=16,
        default_seeds=(101, 202),
    ),
}

PRIMARY_POLICIES = ("release", "initial", "zero")
STRESS_SCENARIOS = (
    "noisy_eval",
    "laser_aim",
    "low_arc_heavy",
    "rapid_barrage",
    "wide_angle",
    "fast_reaction",
)
