"""Unified CLI for ORCS Humanoid Dodge Lab."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

from orcs_project.config import (
    DASHBOARD_DIR,
    DEFAULT_SEEDS,
    QUICK_SEEDS,
    RECORDINGS_DIR,
    RESULTS_DIR,
    TASK_SONIC,
)
from orcs_project.evaluator import run_benchmark
from orcs_project.integrity import verify_all
from orcs_project.render import render_all_recordings
from orcs_project.report import save_reports


def cmd_verify(_args) -> int:
    report = verify_all()
    print(json.dumps(report, indent=2))
    return 0 if report["all_checks_passed"] else 1


def cmd_benchmark(args) -> int:
    integrity = verify_all()
    if not integrity["all_checks_passed"]:
        print("[ERROR] Integrity verification failed. Run verify_setup.py for details.", file=sys.stderr)
        return 2

    if args.quick:
        seeds = QUICK_SEEDS
        num_envs = args.num_envs or 16
        include_stress = False
        include_supermimic = False
    else:
        seeds = tuple(args.seeds) if args.seeds else DEFAULT_SEEDS
        num_envs = args.num_envs or 16
        include_stress = not args.no_stress
        include_supermimic = not args.no_supermimic

    print(
        f"[ORCS Dodge Lab] Starting benchmark: seeds={seeds}, num_envs={num_envs} "
        f"({len(seeds)*num_envs} primary eps/policy), stress={include_stress}",
        flush=True,
    )
    results, replays = run_benchmark(
        seeds=seeds,
        num_envs=num_envs,
        include_stress=include_stress,
        include_supermimic=include_supermimic,
        record_replays=not args.no_record,
        device=args.device,
    )

    rendered: dict[str, str] = {}
    if not args.no_render and replays:
        print("[ORCS Dodge Lab] Rendering real MuJoCo GIFs & keyframe strips...", flush=True)
        manifest = [{k: v for k, v in rec.items() if k != "frames"} for rec in replays]
        rendered = render_all_recordings(manifest, RECORDINGS_DIR, RESULTS_DIR)

    outputs = save_reports(results, integrity, replays, rendered)
    rel = results["primary"]["release"]
    print("\n=== SUMMARY ===")
    print(
        f"Episode Survival (10 s): {100*rel['episode_survival_accuracy']:.1f}% "
        f"({rel['episodes_survived']}/{rel['num_episodes']})  "
        f"95% CI [{100*rel['episode_survival_ci95'][0]:.1f}%, {100*rel['episode_survival_ci95'][1]:.1f}%]"
    )
    print(
        f"Resolved-Throw Dodge:    {100*rel['throws']['dodge_accuracy']:.1f}% "
        f"({rel['throws']['dodged']}/{rel['throws']['resolved_total']})  "
        f"95% CI [{100*rel['throws']['dodge_ci95'][0]:.1f}%, {100*rel['throws']['dodge_ci95'][1]:.1f}%]"
    )
    print(f"Accuracy Gate (>=90%):   {'PASS' if results['overall_gate_passed'] else 'FAIL'}")
    print(f"Saved report:            {outputs['markdown_summary']}")
    return 0 if results["overall_gate_passed"] else 1


def cmd_play(args) -> int:
    play_exe = Path(sys.executable).parent / "play.exe"
    cmd = [
        str(play_exe) if play_exe.exists() else "play",
        TASK_SONIC,
        "--agent",
        args.agent,
        "--num-envs",
        str(args.num_envs),
        "--viewer",
        args.viewer,
        "--device",
        "cpu",
    ]
    print("Launching:", " ".join(cmd))
    return subprocess.call(cmd)


def cmd_dashboard(_args) -> int:
    index = DASHBOARD_DIR / "index.html"
    if not index.is_file():
        print(f"[ERROR] Dashboard not found at {index}", file=sys.stderr)
        return 1
    uri = index.resolve().as_uri()
    print(f"Opening offline 3D dashboard: {uri}")
    webbrowser.open(uri)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ORCS Humanoid Dodge Lab CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sp_ver = sub.add_parser("verify", help="Run SHA-256, deps.lock, registration, and clip checks")
    sp_ver.set_defaults(func=cmd_verify)

    sp_b = sub.add_parser("benchmark", help="Run primary ablation, stress suite, charts, and MuJoCo replays")
    sp_b.add_argument("--quick", action="store_true", help="1 seed x 16 envs, no stress suite")
    sp_b.add_argument("--seeds", type=int, nargs="+", default=None)
    sp_b.add_argument("--num-envs", type=int, default=None)
    sp_b.add_argument("--no-stress", action="store_true")
    sp_b.add_argument("--no-supermimic", action="store_true")
    sp_b.add_argument("--no-record", action="store_true")
    sp_b.add_argument("--no-render", action="store_true")
    sp_b.add_argument("--device", default="cpu")
    sp_b.set_defaults(func=cmd_benchmark)

    sp_p = sub.add_parser("play", help="Launch live interactive mjlab MuJoCo/Viser viewer")
    sp_p.add_argument("--agent", default="release", choices=("release", "initial", "zero", "random"))
    sp_p.add_argument("--num-envs", type=int, default=1)
    sp_p.add_argument("--viewer", default="native", choices=("native", "viser"))
    sp_p.set_defaults(func=cmd_play)

    sp_d = sub.add_parser("dashboard", help="Open the offline 3D Replay & Analytics Dashboard")
    sp_d.set_defaults(func=cmd_dashboard)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
