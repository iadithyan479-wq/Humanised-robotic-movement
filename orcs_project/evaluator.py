"""Rigorous vectorized CPU/GPU evaluator for lok-i/orcs Dodge humanoid policies."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from orcs_project.config import (
    ACCURACY_TARGET,
    EPISODE_STEPS,
    POLICIES,
    RECORDINGS_DIR,
    SCENARIOS,
    STEP_DT,
    PolicySpec,
    ScenarioSpec,
)
from orcs_project.metrics import (
    ThrowTracker,
    aggregate_seed_results,
    mcnemar_exact_pvalue,
    wilson_ci,
)

# Representative subset of G1 bodies captured for interactive 3D replay.
REPLAY_BODIES = (
    "pelvis",
    "torso_link",
    "left_hip_pitch_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def _apply_scenario(env_cfg, scenario: ScenarioSpec, num_envs: int, seed: int) -> None:
    """Apply scenario configuration on top of load_env_cfg(..., play=True)."""
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    throw_params = env_cfg.events["throw_ball"].params
    throw_params["stand_fraction"] = 0.0
    for key, val in scenario.throw_overrides.items():
        throw_params[key] = val
    if scenario.enable_obs_noise:
        from orcs.core.obs import apply_obs_noise

        apply_obs_noise(env_cfg)


def _build_env_and_policy(
    policy_spec: PolicySpec,
    scenario: ScenarioSpec,
    num_envs: int,
    seed: int,
    device: str = "cpu",
):
    """Instantiate real mjlab env + rsl_rl runner/policy matching orcs exactly."""
    import mjlab  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from orcs.release import ensure_released_model

    import orcs  # noqa: F401

    torch.manual_seed(seed)
    np.random.seed(seed)

    env_cfg = load_env_cfg(policy_spec.task_id, play=True)
    _apply_scenario(env_cfg, scenario, num_envs=num_envs, seed=seed)
    agent_cfg = load_rl_cfg(policy_spec.task_id)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    ckpt_path = None
    policy = None
    if policy_spec.mode in ("release", "initial"):
        runner = MjlabOnPolicyRunner(vec_env, asdict(agent_cfg), device=device)
        if policy_spec.mode == "release":
            ckpt_path = str(ensure_released_model(policy_spec.task_id))
            runner.load(ckpt_path, load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)

    return env, vec_env, policy, ckpt_path


def _find_body_indices(body_names: list[str], wanted: tuple[str, ...]) -> tuple[list[str], list[int]]:
    names: list[str] = []
    idxs: list[int] = []
    for name in wanted:
        if name in body_names:
            names.append(name)
            idxs.append(body_names.index(name))
    return names, idxs


def evaluate_seed(
    policy_id: str,
    scenario_id: str,
    *,
    num_envs: int = 16,
    max_steps: int = EPISODE_STEPS,
    seed: int = 101,
    device: str = "cpu",
    record_replay: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one (policy, scenario, seed) batch of non-repeating episodes."""
    policy_spec = POLICIES[policy_id]
    scenario = SCENARIOS[scenario_id]
    env, vec_env, policy, ckpt_path = _build_env_and_policy(
        policy_spec, scenario, num_envs=num_envs, seed=seed, device=device
    )

    try:
        obs = vec_env.get_observations()
        robot = env.scene["robot"]
        ball = env.scene["ball"]
        origins = env.scene.env_origins.detach().cpu()
        ball_radius = float(env.sim.mj_model.geom("ball/ball_collision").size[0])
        throw_term = env.event_manager.get_term_cfg("throw_ball").func

        replay_names, replay_idxs = _find_body_indices(list(robot.body_names), REPLAY_BODIES)
        pelvis_col = list(robot.body_names).index("pelvis")


        ball_qadr = int(env.sim.mj_model.joint("ball/floating_base_joint").qposadr[0])
        robot_qadr = int(env.sim.mj_model.joint("robot/floating_base_joint").qposadr[0])
        orig_np = origins.numpy()

        # Initial spawn XY for station-drift tracking.
        init_xy = (robot.data.root_link_pos_w.detach().cpu() - origins)[:, :2].clone()

        tracker = ThrowTracker(num_envs=num_envs)
        finished = [False] * num_envs
        ep_outcomes = ["active"] * num_envs
        ep_returns = [0.0] * num_envs
        ep_steps = [0] * num_envs
        ep_action_l2_sum = [0.0] * num_envs
        ep_max_drift = [0.0] * num_envs

        # Optional per-env trajectory recording (stored only for selected episodes after rollout).
        rec_qpos: list[np.ndarray] = []
        rec_body_pos: list[np.ndarray] = []
        rec_ball_pos: list[np.ndarray] = []
        rec_pelvis_d: list[np.ndarray] = []
        rec_body_d: list[np.ndarray] = []
        rec_action_l2: list[np.ndarray] = []
        rec_flight: list[np.ndarray] = []
        rec_rewards: list[np.ndarray] = []
        rec_events: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]

        # Pre-seed initial flight state.
        tracker.prev_flight_counter = [int(x) for x in throw_term._flight.detach().cpu().tolist()]

        t0 = time.perf_counter()
        for step in range(max_steps):
            active_before = [not f for f in finished]
            if not any(active_before):
                break

            with torch.inference_mode():
                if record_replay:
                    # Capture pre-step pose so auto-reset on termination never flashes spawn pose on the hit frame.
                    pre_qpos = env.sim.data.qpos.detach().cpu().numpy().astype(np.float32).copy()
                    pre_qpos[:, robot_qadr : robot_qadr + 2] -= orig_np[:, :2]
                    pre_qpos[:, ball_qadr : ball_qadr + 2] -= orig_np[:, :2]
                    pre_bp_all = robot.data.body_link_pos_w.detach().cpu()
                    pre_ball_w = ball.data.root_link_pos_w.detach().cpu()
                    pre_pelvis_d = torch.linalg.vector_norm(pre_ball_w - pre_bp_all[:, pelvis_col, :], dim=-1)
                    pre_body_surf_d = (
                        torch.linalg.vector_norm(pre_bp_all - pre_ball_w[:, None, :], dim=-1).min(dim=-1).values
                        - ball_radius
                    ).clamp(min=0.0)
                    pre_bp_local = (pre_bp_all[:, replay_idxs, :] - origins[:, None, :]).numpy().astype(np.float32)
                    pre_ball_local = (pre_ball_w - origins).numpy().astype(np.float32)

                if policy_spec.mode == "zero":
                    act = torch.zeros(num_envs, 29, device=device)
                else:
                    act = policy(obs)
                obs, rew, dones, _extras = vec_env.step(act)

            # Collect post-step state on CPU.
            act_l2_t = torch.linalg.vector_norm(act.detach().cpu(), dim=-1)
            rew_t = rew.detach().cpu()
            dones_t = dones.bool().detach().cpu()

            hit_t = env.termination_manager.get_term("ball_hit").bool().detach().cpu()
            fall_t = env.termination_manager.get_term("fell").bool().detach().cpu()
            to_t = env.termination_manager.get_term("time_out").bool().detach().cpu()

            robot_root = robot.data.root_link_pos_w.detach().cpu()
            ball_world = ball.data.root_link_pos_w.detach().cpu()
            body_pos_all = robot.data.body_link_pos_w.detach().cpu()

            # Compute exact pelvis-center and closest-tracked-body-surface distances.
            pelvis_pos = body_pos_all[:, pelvis_col, :]
            pelvis_d_t = torch.linalg.vector_norm(ball_world - pelvis_pos, dim=-1)
            all_body_d_t = torch.linalg.vector_norm(body_pos_all - ball_world[:, None, :], dim=-1)
            body_surf_d_t = (all_body_d_t.min(dim=-1).values - ball_radius).clamp(min=0.0)

            # On done steps, vec_env has already auto-reset the env, so use pre-step drift/distance for accuracy.
            if record_replay:
                done_mask = dones_t
                pelvis_d_eval = torch.where(done_mask, pre_pelvis_d, pelvis_d_t)
                body_surf_d_eval = torch.where(done_mask, pre_body_surf_d, body_surf_d_t)
            else:
                pelvis_d_eval = pelvis_d_t
                body_surf_d_eval = body_surf_d_t

            drift_t = torch.linalg.vector_norm((robot_root - origins)[:, :2] - init_xy, dim=-1)
            cur_flight_list = [int(x) for x in throw_term._flight.detach().cpu().tolist()]

            hit_list = [bool(hit_t[i]) and active_before[i] for i in range(num_envs)]
            fall_list = [bool(fall_t[i]) and active_before[i] for i in range(num_envs)]
            to_list = [bool(to_t[i]) and active_before[i] for i in range(num_envs)]

            step_events = tracker.update(
                flight_counters=cur_flight_list,
                active_mask=active_before,
                pelvis_distances=[float(pelvis_d_eval[i]) for i in range(num_envs)],
                body_surface_distances=[float(body_surf_d_eval[i]) for i in range(num_envs)],
                hit_now=hit_list,
                fall_now=fall_list,
                timeout_now=to_list,
            )

            if record_replay:
                rec_qpos.append(pre_qpos)
                rec_body_pos.append(pre_bp_local)
                rec_ball_pos.append(pre_ball_local)
                rec_pelvis_d.append(pre_pelvis_d.numpy().astype(np.float32))
                rec_body_d.append(pre_body_surf_d.numpy().astype(np.float32))
                rec_action_l2.append(act_l2_t.numpy().astype(np.float32))
                rec_flight.append(np.asarray(cur_flight_list, dtype=np.int16))
                rec_rewards.append(rew_t.numpy().astype(np.float32))
                for e_idx, ev in step_events:
                    rec_events[e_idx].append({"step": step, "t": round(step * STEP_DT, 3), "event": ev})

            for i in range(num_envs):
                if not active_before[i]:
                    continue
                ep_returns[i] += float(rew_t[i])
                ep_steps[i] += 1
                ep_action_l2_sum[i] += float(act_l2_t[i])
                d_val = float(drift_t[i])
                ep_max_drift[i] = max(ep_max_drift[i], d_val)
                if bool(dones_t[i]):
                    finished[i] = True
                    if hit_list[i]:
                        ep_outcomes[i] = "hit"
                    elif fall_list[i]:
                        ep_outcomes[i] = "fall"
                    else:
                        ep_outcomes[i] = "survived"

        still_active = [not f for f in finished]
        tracker.finalize_remaining(still_active)
        for i in range(num_envs):
            if still_active[i]:
                ep_outcomes[i] = "survived"

        dt = time.perf_counter() - t0
        ep_survived = sum(1 for o in ep_outcomes if o == "survived")
        ep_hits = sum(1 for o in ep_outcomes if o == "hit")
        ep_falls = sum(1 for o in ep_outcomes if o == "fall")
        ep_survival_s = [s * STEP_DT for s in ep_steps]
        ep_mean_act_l2 = [
            ep_action_l2_sum[i] / max(ep_steps[i], 1) for i in range(num_envs)
        ]

        ep_ci = list(wilson_ci(ep_survived, num_envs))
        summary = {
            "policy_id": policy_id,
            "scenario_id": scenario_id,
            "seed": seed,
            "checkpoint_path": ckpt_path,
            "num_episodes": num_envs,
            "episodes_survived": ep_survived,
            "episodes_hit": ep_hits,
            "episodes_fall": ep_falls,
            "episode_survival_accuracy": ep_survived / num_envs,
            "episode_survival_ci95": ep_ci,
            "throws": tracker.to_summary(),
            "resolved_min_pelvis_distances": tracker.resolved_min_pelvis_distances,
            "resolved_min_body_surface_distances": tracker.resolved_min_body_surface_distances,
            "episode_outcomes": ep_outcomes,
            "episode_returns": ep_returns,
            "episode_survival_s": ep_survival_s,
            "episode_mean_action_l2": ep_mean_act_l2,
            "episode_max_station_drift_m": ep_max_drift,
            "wall_time_s": dt,
        }

        recordings: list[dict[str, Any]] = []
        if record_replay and rec_qpos:
            qpos_all = np.stack(rec_qpos, axis=0)         # (T, N, nq)
            bp_all = np.stack(rec_body_pos, axis=0)       # (T, N, B, 3)
            ball_all = np.stack(rec_ball_pos, axis=0)     # (T, N, 3)
            pd_all = np.stack(rec_pelvis_d, axis=0)       # (T, N)
            bd_all = np.stack(rec_body_d, axis=0)         # (T, N)
            al_all = np.stack(rec_action_l2, axis=0)      # (T, N)
            fl_all = np.stack(rec_flight, axis=0)         # (T, N)
            rw_all = np.stack(rec_rewards, axis=0)        # (T, N)

            # Save XML once (only for rendering with exact Unitree G1 + ball).
            for i in range(num_envs):
                t_len = min(ep_steps[i], qpos_all.shape[0])
                if t_len <= 1:
                    continue
                recordings.append(
                    {
                        "policy_id": policy_id,
                        "scenario_id": scenario_id,
                        "seed": seed,
                        "env_index": i,
                        "outcome": ep_outcomes[i],
                        "steps": t_len,
                        "duration_s": round(t_len * STEP_DT, 2),
                        "return": round(ep_returns[i], 3),
                        "throws_launched": sum(1 for e in rec_events[i] if e["event"] == "launch"),
                        "dodges": sum(1 for e in rec_events[i] if e["event"] == "dodge"),
                        "hits": sum(1 for e in rec_events[i] if e["event"] == "hit"),
                        "ball_radius_m": ball_radius,
                        "body_names": replay_names,
                        "qpos": qpos_all[:t_len, i],
                        "body_pos": bp_all[:t_len, i],
                        "ball_pos": ball_all[:t_len, i],
                        "pelvis_clearance": pd_all[:t_len, i],
                        "body_surface_clearance": bd_all[:t_len, i],
                        "action_l2": al_all[:t_len, i],
                        "in_flight": (fl_all[:t_len, i] > 0),
                        "reward": rw_all[:t_len, i],
                        "events": rec_events[i],
                    }
                )

        print(
            f"[{policy_id:18s} | {scenario_id:14s} | seed={seed:3d}] "
            f"{dt:5.1f}s | Ep: {ep_survived:2d}/{num_envs:2d} ({100*ep_survived/num_envs:5.1f}%) | "
            f"Throws: {tracker.dodged:2d}/{tracker.resolved_total:2d} ({100*tracker.dodge_accuracy:5.1f}%) "
            f"[cens={tracker.censored_timeout}] | Hits={ep_hits:2d} Falls={ep_falls:2d} | "
            f"Rew={sum(ep_returns)/num_envs:4.1f}",
            flush=True,
        )
        return summary, recordings
    finally:
        env.close()


def verify_zero_init_lora_equivalence(num_envs: int = 4, seed: int = 7) -> dict[str, Any]:
    """Prove zero-init LoRA SonicWithAdapterModel matches frozen SonicBaseModel bit-for-bit."""
    import mjlab  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from rsl_rl.models import SonicBaseModel

    import orcs  # noqa: F401

    torch.manual_seed(seed)
    env_cfg = load_env_cfg(POLICIES["initial"].task_id, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    agent_cfg = load_rl_cfg(POLICIES["initial"].task_id)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu", render_mode=None)
    try:
        vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        obs = vec_env.get_observations()
        runner = MjlabOnPolicyRunner(vec_env, asdict(agent_cfg), device="cpu")
        adapted = runner.alg.actor
        adapted.eval()

        base = SonicBaseModel(
            obs=obs,
            obs_groups={"actor": ["policy"]},
            obs_set="actor",
            output_dim=29,
            base_checkpoint=agent_cfg.actor["base_checkpoint"],
            freeze_base=True,
            distribution_cfg=dict(agent_cfg.actor["distribution_cfg"]),
        ).eval()

        with torch.inference_mode():
            y_adapted = adapted(obs)
            y_base = base(obs)
        max_abs_diff = float((y_adapted - y_base).abs().max().item())
        return {
            "max_abs_diff": max_abs_diff,
            "is_exact": max_abs_diff <= 1e-6,
            "num_envs": num_envs,
            "seed": seed,
        }
    finally:
        env.close()


def save_selected_recordings(
    all_recordings: dict[str, list[dict[str, Any]]],
    out_dir: Path = RECORDINGS_DIR,
) -> list[dict[str, Any]]:
    """Save representative episode recordings (.npz + compact web JSON metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected: list[dict[str, Any]] = []

    def _pick(tag: str, label: str, recs: list[dict[str, Any]], predicate, sort_key):
        cands = [r for r in recs if predicate(r)]
        if not cands:
            return
        best = sorted(cands, key=sort_key, reverse=True)[0]
        fname = f"{tag}.npz"
        np.savez_compressed(
            out_dir / fname,
            qpos=best["qpos"],
            body_pos=best["body_pos"],
            ball_pos=best["ball_pos"],
            pelvis_clearance=best["pelvis_clearance"],
            body_surface_clearance=best["body_surface_clearance"],
            action_l2=best["action_l2"],
            in_flight=best["in_flight"],
            reward=best["reward"],
        )
        selected.append(
            {
                "id": tag,
                "label": label,
                "file": fname,
                "policy_id": best["policy_id"],
                "scenario_id": best["scenario_id"],
                "seed": best["seed"],
                "env_index": best["env_index"],
                "outcome": best["outcome"],
                "steps": best["steps"],
                "duration_s": best["duration_s"],
                "return": best["return"],
                "throws_launched": best["throws_launched"],
                "dodges": best["dodges"],
                "hits": best["hits"],
                "ball_radius_m": best["ball_radius_m"],
                "body_names": best["body_names"],
                "events": best["events"],
                # Downsampled arrays (stride=2 -> 25 Hz) keep dashboard/data.js crisp & lightweight.
                "stride": 2,
                "dt_s": STEP_DT * 2,
                "frames": {
                    "body_pos": np.round(best["body_pos"][::2], 3).tolist(),
                    "ball_pos": np.round(best["ball_pos"][::2], 3).tolist(),
                    "pelvis_clearance": np.round(best["pelvis_clearance"][::2], 3).tolist(),
                    "body_surface_clearance": np.round(best["body_surface_clearance"][::2], 3).tolist(),
                    "action_l2": np.round(best["action_l2"][::2], 3).tolist(),
                    "in_flight": best["in_flight"][::2].astype(bool).tolist(),
                    "reward": np.round(best["reward"][::2], 3).tolist(),
                },
            }
        )

    rel_recs = all_recordings.get("release", [])
    init_recs = all_recordings.get("initial", [])
    zero_recs = all_recordings.get("zero", [])

    # 1. Best multi-dodge clean survival by release LoRA
    _pick(
        "release_best_dodge",
        "LoRA Release — Clean Multi-Dodge",
        rel_recs,
        lambda r: r["outcome"] == "survived",
        lambda r: (r["dodges"], r["return"]),
    )
    # 2. Failure case (if any) for honest error analysis
    _pick(
        "release_failure",
        "LoRA Release — Failure Case (Ball Hit)",
        rel_recs,
        lambda r: r["outcome"] != "survived",
        lambda r: (r["dodges"], r["steps"]),
    )
    # 3. Frozen SONIC baseline hit
    _pick(
        "initial_hit",
        "Frozen SONIC Base — Untrained Hit",
        init_recs,
        lambda r: r["outcome"] == "hit",
        lambda r: r["steps"],
    )
    # 4. Zero-action passive stander
    _pick(
        "zero_stander",
        "Zero-Action Stander — Passive Baseline",
        zero_recs,
        lambda r: True,
        lambda r: (r["outcome"] == "hit", r["steps"]),
    )

    manifest_path = out_dir / "manifest.json"
    # Keep metadata lightweight in manifest (full frames live in .npz + dashboard data.js).
    manifest = [{k: v for k, v in rec.items() if k != "frames"} for rec in selected]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return selected


def run_benchmark(
    *,
    seeds: tuple[int, ...],
    num_envs: int,
    include_stress: bool = True,
    include_supermimic: bool = True,
    record_replays: bool = True,
    device: str = "cpu",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the full primary ablation, paired McNemar stats, and stress suite."""
    t_start = time.perf_counter()
    results: dict[str, Any] = {
        "target_accuracy": ACCURACY_TARGET,
        "episode_steps": EPISODE_STEPS,
        "step_dt_s": STEP_DT,
        "episode_duration_s": EPISODE_STEPS * STEP_DT,
        "primary": {},
        "stress": {},
        "paired_tests": {},
        "lora_zero_init_check": verify_zero_init_lora_equivalence(),
    }

    replay_pool: dict[str, list[dict[str, Any]]] = {}

    # 1. Primary official nominal evaluation (paired seeds across policies).
    for pid in ("release", "initial", "zero"):
        seed_runs = []
        for s_idx, seed in enumerate(seeds):
            # Record all release seeds so we can surface a real failure case if one occurs on any seed.
            do_rec = record_replays and (pid == "release" or s_idx == 0)
            sr, recs = evaluate_seed(
                pid,
                "nominal_eval",
                num_envs=num_envs,
                seed=seed,
                device=device,
                record_replay=do_rec,
            )
            seed_runs.append(sr)
            if do_rec:
                replay_pool.setdefault(pid, []).extend(recs)
        results["primary"][pid] = aggregate_seed_results(seed_runs, target=ACCURACY_TARGET)

    # Also capture a failure recording from later seeds if release had 100% survival on seed 0.
    if record_replays:
        saved_meta = save_selected_recordings(replay_pool)
    else:
        saved_meta = []

    # Optional SuperMimic frozen base baseline comparison (first seed).
    if include_supermimic:
        sr_sm, _ = evaluate_seed(
            "supermimic_initial",
            "nominal_eval",
            num_envs=num_envs,
            seed=seeds[0],
            device=device,
            record_replay=False,
        )
        results["primary"]["supermimic_initial"] = aggregate_seed_results(
            [sr_sm], target=ACCURACY_TARGET
        )

    # Paired exact McNemar tests (release vs initial, release vs zero).
    rel_out = results["primary"]["release"]["episode_outcomes"]
    for baseline_id in ("initial", "zero"):
        base_out = results["primary"][baseline_id]["episode_outcomes"]
        b = sum(1 for r, o in zip(rel_out, base_out, strict=True) if r == "survived" and o != "survived")
        c = sum(1 for r, o in zip(rel_out, base_out, strict=True) if r != "survived" and o == "survived")
        results["paired_tests"][f"release_vs_{baseline_id}"] = {
            "n_paired_episodes": len(rel_out),
            "release_only_survived": b,
            "baseline_only_survived": c,
            "exact_mcnemar_p": mcnemar_exact_pvalue(b, c),
        }

    # 2. Out-of-distribution & Sim2Real stress tests on the released LoRA policy.
    if include_stress:
        stress_seeds = seeds[:2] if len(seeds) >= 2 else seeds
        for sc_id in SCENARIOS:
            if SCENARIOS[sc_id].is_primary:
                continue
            seed_runs = []
            for seed in stress_seeds:
                sr, _ = evaluate_seed(
                    "release",
                    sc_id,
                    num_envs=num_envs,
                    seed=seed,
                    device=device,
                    record_replay=False,
                )
                seed_runs.append(sr)
            results["stress"][sc_id] = aggregate_seed_results(seed_runs, target=ACCURACY_TARGET)

    # Compute overall primary pass status (must hit >=90% on BOTH episode survival AND throw dodge).
    rel_primary = results["primary"]["release"]
    results["total_wall_time_s"] = round(time.perf_counter() - t_start, 2)
    results["overall_gate_passed"] = (
        rel_primary["passes_90_episode_survival"] and rel_primary["passes_90_throw_dodge"]
    )
    results["accuracy_margin_episode_pct"] = round(
        100.0 * (rel_primary["episode_survival_accuracy"] - ACCURACY_TARGET), 2
    )
    results["accuracy_margin_throw_pct"] = round(
        100.0 * (rel_primary["throws"]["dodge_accuracy"] - ACCURACY_TARGET), 2
    )
    return results, saved_meta
