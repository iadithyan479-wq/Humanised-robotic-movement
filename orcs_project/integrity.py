"""Repository, dependency, checkpoint SHA-256, and LoRA weight-structure audits."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from orcs_project.config import ORCS_ROOT, TASK_SONIC


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def audit_deps_lock() -> dict[str, Any]:
    """Compare checked-out dependency SHAs against orcs/deps.lock."""
    lock_path = ORCS_ROOT / "deps.lock"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    deps: dict[str, Any] = {}
    for name, spec in lock.items():
        if not spec["path"].startswith("dependencies/"):
            continue
        dep_dir = ORCS_ROOT / spec["path"]
        actual = _git_head(dep_dir)
        expected = spec["sha"]
        deps[name] = {
            "path": str(dep_dir),
            "expected_sha": expected,
            "actual_sha": actual,
            "match": actual == expected,
        }
    return {
        "orcs_sha": _git_head(ORCS_ROOT),
        "dependencies": deps,
        "all_code_deps_match": all(v["match"] for v in deps.values()),
    }


def audit_nominal_clip() -> dict[str, Any]:
    """Verify the generated nominal-stand reference clip used by Dodge."""
    clip_path = ORCS_ROOT / "data/nominal_motions/nominal/stand/sample1/motion.npz"
    if not clip_path.is_file():
        return {"exists": False, "path": str(clip_path)}
    data = np.load(clip_path)
    frames = int(data["joint_pos"].shape[0])
    fps = int(data["fps"][0])
    duration_s = frames / max(fps, 1)
    pelvis_z = float(data["body_pos_w"][0, 0, 2])
    joint_ptp = float(np.ptp(data["joint_pos"].astype(np.float64), axis=0).max())
    return {
        "exists": True,
        "path": str(clip_path),
        "frames": frames,
        "fps": fps,
        "duration_s": duration_s,
        "pelvis_z_m": pelvis_z,
        "joint_max_ptp": joint_ptp,
        "constant_pose_check": joint_ptp == 0.0,
        "covers_10s_episode": duration_s >= 10.0,
    }


def audit_release_checkpoint(task_id: str = TASK_SONIC) -> dict[str, Any]:
    """Verify cached release checkpoint integrity (size + SHA-256) and extract LoRA stats."""
    from orcs.release import ensure_released_model, release_manifest

    manifest = release_manifest("orcs")
    spec = manifest["models"][task_id]["checkpoint"]
    ckpt_path = ensure_released_model(task_id)
    actual_size = ckpt_path.stat().st_size
    actual_sha = _sha256(ckpt_path)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("actor_state_dict", payload.get("model_state_dict", {}))

    encoder_params = 0
    decoder_base_params = 0
    lora_params = 0
    norm_params = 0
    for k, t in sd.items():
        if ".adapters." in k:
            lora_params += int(t.numel())
        elif "adapter_normalizer" in k:
            norm_params += int(t.numel())
        elif k.startswith("encoder."):
            encoder_params += int(t.numel())
        elif k.startswith("decoder.base."):
            decoder_base_params += int(t.numel())
    base_params = encoder_params + decoder_base_params

    # LoRA scale = alpha / rank = 1.0 / 16 (orcs default)
    layers: list[dict[str, Any]] = []
    for i in range(16):
        uk = f"decoder.adapters.{i}.up.weight"
        dk = f"decoder.adapters.{i}.down.weight"
        if uk not in sd or dk not in sd:
            break
        up = sd[uk].float()
        down = sd[dk].float()
        rank = int(down.shape[0])
        dw = (up @ down) / float(rank)
        sv = torch.linalg.svdvals(dw)
        eff_rank = int((sv > 1e-4 * sv[0]).sum().item()) if sv.numel() and sv[0] > 0 else 0
        # Compare relative perturbation magnitude only where LoRA modifies the same matrix shape.
        base_key = f"decoder.base.{2 * i}.weight"
        same_shape_base = base_key in sd and tuple(sd[base_key].shape) == tuple(dw.shape)
        base_norm = float(sd[base_key].float().norm().item()) if same_shape_base else None
        dw_norm = float(dw.norm().item())
        layers.append(
            {
                "layer": i,
                "out_dim": int(up.shape[0]),
                "in_dim": int(down.shape[1]),
                "rank": rank,
                "params": int(up.numel() + down.numel()),
                "delta_w_fro_norm": dw_norm,
                "delta_w_spectral_norm": float(sv[0].item()) if sv.numel() else 0.0,
                "delta_w_max_abs": float(dw.abs().max().item()),
                "base_w_fro_norm": base_norm,
                "relative_delta_pct": (100.0 * dw_norm / base_norm) if base_norm else None,
                "effective_rank": eff_rank,
                "is_conditioning_injection": not same_shape_base,
            }
        )

    total_params = base_params + lora_params
    return {
        "task_id": task_id,
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "checkpoint_path": str(ckpt_path),
        "iteration": int(payload.get("iter", -1)),
        "common_step_counter": int(payload.get("infos", {}).get("env_state", {}).get("common_step_counter", -1)),
        "size_bytes": actual_size,
        "expected_size_bytes": int(spec["size_bytes"]),
        "sha256": actual_sha,
        "expected_sha256": spec["sha256"],
        "integrity_verified": actual_size == int(spec["size_bytes"]) and actual_sha == spec["sha256"],
        "encoder_params": encoder_params,
        "decoder_base_params": decoder_base_params,
        "frozen_base_params": base_params,
        "trainable_lora_params": lora_params,
        "adapter_norm_params": norm_params,
        "trainable_ratio_pct": (100.0 * lora_params / total_params) if total_params else 0.0,
        "trainable_decoder_ratio_pct": (100.0 * lora_params / (decoder_base_params + lora_params))
        if (decoder_base_params + lora_params)
        else 0.0,
        "lora_layers": layers,
    }


def check_registration() -> dict[str, Any]:
    """Check mjlab task registration diagnostics across all orcs tasks."""
    import mjlab  # noqa: F401

    import orcs

    return {
        "orcs_version": getattr(orcs, "__version__", "unknown"),
        "dodge_skip_reason": dict(orcs.tasks.dodge.SKIP_REASON),
        "registered_dodge_tasks": [
            tid for tid in ("Orcs-Dodge-AdaptSonic", "Orcs-Dodge-AdaptSuperMimic")
            if tid not in orcs.tasks.dodge.SKIP_REASON
        ],
    }


def verify_all() -> dict[str, Any]:
    """Run every non-simulation verification check and return a single report."""
    report = {
        "deps_lock": audit_deps_lock(),
        "registration": check_registration(),
        "nominal_clip": audit_nominal_clip(),
        "checkpoint": audit_release_checkpoint(),
        "runtime": {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
    }
    try:
        import mujoco
        import warp

        report["runtime"]["mujoco_version"] = mujoco.__version__
        report["runtime"]["warp_version"] = warp.__version__
    except Exception as exc:  # pragma: no cover
        report["runtime"]["sim_error"] = str(exc)

    report["all_checks_passed"] = (
        report["deps_lock"]["all_code_deps_match"]
        and len(report["registration"]["dodge_skip_reason"]) == 0
        and report["nominal_clip"]["exists"]
        and report["nominal_clip"]["constant_pose_check"]
        and report["nominal_clip"]["covers_10s_episode"]
        and report["checkpoint"]["integrity_verified"]
    )
    return report
