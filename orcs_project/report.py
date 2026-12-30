"""Generate JSON/Markdown reports, Matplotlib charts, and offline dashboard data bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orcs_project.config import (
    ACCURACY_TARGET,
    DASHBOARD_DIR,
    POLICIES,
    RESULTS_DIR,
    SCENARIOS,
)


def _pct(val: float | None) -> str:
    return f"{100.0 * val:.1f}%" if val is not None else "—"


def _save_fig(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    return str(path)


def _style_ax(ax) -> None:
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", color="#1e293b", linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)


def generate_charts(
    results: dict[str, Any],
    integrity: dict[str, Any],
    replays: list[dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> dict[str, str]:
    """Generate 4 publication-quality dark-mode charts directly from benchmark outputs."""
    out_paths: dict[str, str] = {}

    # 1. Primary Accuracy Comparison (Episode Survival & Resolved-Throw Dodge with Wilson 95% CI)
    order = [p for p in ("release", "supermimic_initial", "initial", "zero") if p in results["primary"]]
    labels = [POLICIES[p].label.replace(" (", "\n(") for p in order]
    ep_vals = [100 * results["primary"][p]["episode_survival_accuracy"] for p in order]
    ep_err_lo = [ep_vals[i] - 100 * results["primary"][order[i]]["episode_survival_ci95"][0] for i in range(len(order))]
    ep_err_hi = [100 * results["primary"][order[i]]["episode_survival_ci95"][1] - ep_vals[i] for i in range(len(order))]

    th_vals = [100 * results["primary"][p]["throws"]["dodge_accuracy"] for p in order]
    th_err_lo = [th_vals[i] - 100 * results["primary"][order[i]]["throws"]["dodge_ci95"][0] for i in range(len(order))]
    th_err_hi = [100 * results["primary"][order[i]]["throws"]["dodge_ci95"][1] - th_vals[i] for i in range(len(order))]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="#0f172a")
    _style_ax(ax)
    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, ep_vals, w, yerr=[ep_err_lo, ep_err_hi], capsize=4, color="#0ea5e9", ecolor="#e2e8f0", label="Episode Survival (10 s, 0 hits & 0 falls)")
    b2 = ax.bar(x + w / 2, th_vals, w, yerr=[th_err_lo, th_err_hi], capsize=4, color="#22c55e", ecolor="#e2e8f0", label="Resolved-Throw Dodge Accuracy")
    ax.axhline(100 * ACCURACY_TARGET, color="#f59e0b", linestyle="--", linewidth=1.6, label="90% Target Threshold")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, min(h + 2.8, 106), f"{h:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Unitree G1 Dodge Accuracy — Official ORCS Nominal Eval (Wilson 95% CI)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper right")
    out_paths["accuracy_comparison"] = _save_fig(fig, out_dir / "accuracy_comparison.png")

    # 2. Stress & Sim2Real Robustness
    if results.get("stress"):
        short_labels = {
            "nominal_eval": "Nominal Eval\n(ORCS Official)",
            "noisy_eval": "Sensor Noise\n(Sim2Real)",
            "laser_aim": "Zero Aim\nJitter",
            "low_arc_heavy": "Low-Arc\nTorso/Head",
            "rapid_barrage": "Rapid\nBarrage",
            "wide_angle": "Wide Cone\n(±55°)",
            "fast_reaction": "Fast Reaction\n(0.42–0.50 s)",
        }
        sc_order = ["nominal_eval", *list(results["stress"].keys())]
        sc_labels = [
            short_labels.get(s, SCENARIOS[s].label.replace(" (", "\n(")) for s in sc_order
        ]
        sc_ep = [
            100 * (results["primary"]["release"] if s == "nominal_eval" else results["stress"][s])["episode_survival_accuracy"]
            for s in sc_order
        ]
        sc_th = [
            100 * (results["primary"]["release"] if s == "nominal_eval" else results["stress"][s])["throws"]["dodge_accuracy"]
            for s in sc_order
        ]
        fig, ax = plt.subplots(figsize=(10.8, 5.0), facecolor="#0f172a")
        _style_ax(ax)
        x = np.arange(len(sc_order))
        w = 0.36
        b1 = ax.bar(x - w / 2, sc_ep, w, color="#38bdf8", label="Episode Survival (10 s)")
        b2 = ax.bar(x + w / 2, sc_th, w, color="#34d399", label="Resolved-Throw Dodge")
        ax.axhline(100 * ACCURACY_TARGET, color="#f59e0b", linestyle="--", linewidth=1.6, label="90% Target")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, min(h + 1.8, 104), f"{h:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sc_labels, fontsize=8.3)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("SONIC + LoRA Robustness Across Sim2Real & OOD Stress Scenarios", fontsize=12, fontweight="bold", pad=12)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="lower left")
        out_paths["stress_robustness"] = _save_fig(fig, out_dir / "stress_robustness.png")

    # 3. LoRA Adapter Weight Norms & Effective Rank
    layers = integrity.get("checkpoint", {}).get("lora_layers", [])
    if layers:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), facecolor="#0f172a")
        _style_ax(ax1)
        _style_ax(ax2)
        idx = np.arange(len(layers))
        fro = [layer["delta_w_fro_norm"] for layer in layers]
        eff_r = [layer["effective_rank"] for layer in layers]
        names = [f"L{layer['layer']}\n{layer['out_dim']}×{layer['in_dim']}" for layer in layers]
        colors = ["#f59e0b" if layer["is_conditioning_injection"] else "#0ea5e9" for layer in layers]
        ax1.bar(idx, fro, color=colors)
        ax1.set_xticks(idx)
        ax1.set_xticklabels(names, fontsize=7.4, rotation=18, ha="right")
        ax1.set_ylabel("||ΔW||_F (scaled α/r)")
        ax1.set_title("LoRA ΔW Frobenius Norm per Decoder Layer", fontsize=10.5, fontweight="bold")
        ax2.bar(idx, eff_r, color="#a855f7")
        ax2.axhline(16, color="#94a3b8", linestyle="--", linewidth=1.1, label="Configured Rank r=16")
        ax2.set_xticks(idx)
        ax2.set_xticklabels(names, fontsize=7.4, rotation=18, ha="right")
        ax2.set_ylabel("Effective Rank (SVD)")
        ax2.set_ylim(0, 19)
        ax2.set_title("Effective Rank of Learned LoRA Deltas", fontsize=10.5, fontweight="bold")
        ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
        fig.subplots_adjust(wspace=0.25)
        out_paths["lora_diagnostics"] = _save_fig(fig, out_dir / "lora_diagnostics.png")

    # 4. Clearance & Action Magnitude Timeline (from real replay)
    best_rec = next((r for r in replays if r["id"] == "release_best_dodge"), None)
    hit_rec = next((r for r in replays if r["id"] == "initial_hit"), None)
    if best_rec:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 5.4), sharex=False, facecolor="#0f172a")
        _style_ax(ax1)
        _style_ax(ax2)
        t_rel = np.arange(len(best_rec["frames"]["body_surface_clearance"])) * best_rec["dt_s"]
        ax1.plot(t_rel, best_rec["frames"]["body_surface_clearance"], color="#0ea5e9", linewidth=1.9, label="LoRA Release — Closest Link-to-Ball Surface (m)")
        if hit_rec:
            t_hit = np.arange(len(hit_rec["frames"]["body_surface_clearance"])) * hit_rec["dt_s"]
            ax1.plot(t_hit, hit_rec["frames"]["body_surface_clearance"], color="#ef4444", linewidth=1.6, linestyle="--", label="Frozen SONIC Base — Terminated on Hit")
        ax1.axhline(0.0, color="#f97316", linewidth=1.0, linestyle=":")
        ax1.set_ylabel("Min Surface Clearance (m)")
        ax1.set_ylim(-0.08, 3.6)
        ax1.set_title("Real MuJoCo Trajectory: Ball Clearance & LoRA Control Effort", fontsize=11.5, fontweight="bold")
        ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

        ax2.plot(t_rel, best_rec["frames"]["action_l2"], color="#22c55e", linewidth=1.8, label="LoRA Release — ||a_t||_2 (joint delta norm)")
        if hit_rec:
            t_hit = np.arange(len(hit_rec["frames"]["action_l2"])) * hit_rec["dt_s"]
            ax2.plot(t_hit, hit_rec["frames"]["action_l2"], color="#f97316", linewidth=1.4, linestyle="--", label="Frozen SONIC Base — ||a_t||_2")
        ax2.set_xlabel("Episode Time (s)")
        ax2.set_ylabel("Action L2 Norm")
        ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
        out_paths["clearance_timeline"] = _save_fig(fig, out_dir / "clearance_timeline.png")

    return out_paths


def build_markdown_summary(
    results: dict[str, Any],
    integrity: dict[str, Any],
    charts: dict[str, str],
) -> str:
    """Format a concise, transparent scientific benchmark summary."""
    rel = results["primary"]["release"]
    lines = [
        "# ORCS Humanoid Dodge Lab — Verified Benchmark Report",
        "",
        "Built on [`lok-i/orcs`](https://github.com/lok-i/orcs) (Unitree G1 flat-hand, frozen GEAR-SONIC WBC + rank-16 LoRA adapter `model_7500.pt`).",
        "",
        f"- **Accuracy Gate (`>= 90%`)**: **{'PASS' if results['overall_gate_passed'] else 'FAIL'}**",
        f"- **Episode Survival (10 s, 0 hits & 0 falls)**: **{_pct(rel['episode_survival_accuracy'])}** "
        f"({rel['episodes_survived']}/{rel['num_episodes']}, 95% Wilson CI: "
        f"{_pct(rel['episode_survival_ci95'][0])}–{_pct(rel['episode_survival_ci95'][1])}, "
        f"margin: {results['accuracy_margin_episode_pct']:+.2f} pp)",
        f"- **Resolved-Throw Dodge Accuracy**: **{_pct(rel['throws']['dodge_accuracy'])}** "
        f"({rel['throws']['dodged']}/{rel['throws']['resolved_total']}, 95% Wilson CI: "
        f"{_pct(rel['throws']['dodge_ci95'][0])}–{_pct(rel['throws']['dodge_ci95'][1])}, "
        f"censored mid-flight at timeout: {rel['throws']['censored_timeout']}, "
        f"margin: {results['accuracy_margin_throw_pct']:+.2f} pp)",
        f"- **Zero-Init LoRA == Frozen Base Check**: `max_abs_diff = {results['lora_zero_init_check']['max_abs_diff']:.2e}` "
        f"({'EXACT' if results['lora_zero_init_check']['is_exact'] else 'DIFF'})",
        f"- **Checkpoint SHA-256 Verified**: `{integrity['checkpoint']['integrity_verified']}` "
        f"({integrity['checkpoint']['trainable_lora_params']:,} LoRA params = {integrity['checkpoint']['trainable_ratio_pct']:.2f}% of actor)",
        f"- **Total Eval Wall Time (CPU Warp)**: `{results['total_wall_time_s']:.1f} s`",
        "",
        "## 1. Primary Ablation — Official ORCS Nominal Eval",
        "",
        "| Policy | Episodes | Episode Survival (95% CI) | Resolved Throws | Per-Throw Dodge (95% CI) | Hits | Falls | Mean Return | Mean Alive (s) | Max Drift (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pid in ("release", "supermimic_initial", "initial", "zero"):
        if pid not in results["primary"]:
            continue
        r = results["primary"][pid]
        t = r["throws"]
        lines.append(
            f"| {POLICIES[pid].label} | {r['num_episodes']} | "
            f"{_pct(r['episode_survival_accuracy'])} ({_pct(r['episode_survival_ci95'][0])}–{_pct(r['episode_survival_ci95'][1])}) | "
            f"{t['dodged']}/{t['resolved_total']} | "
            f"{_pct(t['dodge_accuracy'])} ({_pct(t['dodge_ci95'][0])}–{_pct(t['dodge_ci95'][1])}) | "
            f"{r['episodes_hit']} | {r['episodes_fall']} | "
            f"{r['mean_return']:.2f} | {r['mean_survival_s']:.2f} | {r['mean_max_station_drift_m']:.2f} |"
        )

    lines += ["", "## 2. Paired Exact McNemar Significance Tests", ""]
    for name, st in results["paired_tests"].items():
        lines.append(
            f"- **{name}**: n={st['n_paired_episodes']} paired episodes, "
            f"release-only survived={st['release_only_survived']}, baseline-only survived={st['baseline_only_survived']}, "
            f"exact two-sided `p = {st['exact_mcnemar_p']:.3e}`"
        )

    if results.get("stress"):
        lines += [
            "",
            "## 3. Sim2Real & Out-of-Distribution Stress Suite (`release` LoRA)",
            "",
            "| Scenario | Episodes | Episode Survival | Per-Throw Dodge | Hits | Falls | Mean Return | >=90% Survival? |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sc_id, r in results["stress"].items():
            t = r["throws"]
            lines.append(
                f"| {SCENARIOS[sc_id].label} | {r['num_episodes']} | "
                f"{_pct(r['episode_survival_accuracy'])} | {_pct(t['dodge_accuracy'])} | "
                f"{r['episodes_hit']} | {r['episodes_fall']} | {r['mean_return']:.2f} | "
                f"{'PASS' if r['passes_90_episode_survival'] else 'BELOW 90%'} |"
            )

    if charts:
        lines += ["", "## 4. Generated Artifacts", ""]
        for k, v in charts.items():
            lines.append(f"- `{k}`: `{v}`")
    return "\n".join(lines) + "\n"


def save_reports(
    results: dict[str, Any],
    integrity: dict[str, Any],
    replays: list[dict[str, Any]],
    rendered_media: dict[str, str],
    out_dir: Path = RESULTS_DIR,
    dashboard_dir: Path = DASHBOARD_DIR,
) -> dict[str, str]:
    """Write JSON report, Markdown summary, PNG charts, and offline dashboard data.js."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    charts = generate_charts(results, integrity, replays, out_dir=out_dir)

    full_payload = {
        "integrity": integrity,
        "benchmark": results,
        "charts": charts,
        "media": rendered_media,
    }
    json_path = out_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")

    md_path = out_dir / "benchmark_summary.md"
    md_path.write_text(build_markdown_summary(results, integrity, charts), encoding="utf-8")

    # Strip episode_outcomes from dashboard copy to keep bundle compact while preserving everything rendered.
    slim_benchmark = json.loads(json.dumps(results))
    for grp in ("primary", "stress"):
        for r in slim_benchmark.get(grp, {}).values():
            r.pop("episode_outcomes", None)

    dash_payload = {
        "integrity": integrity,
        "benchmark": slim_benchmark,
        "policies": {k: vars(v) for k, v in POLICIES.items()},
        "scenarios": {k: {
            "id": v.id,
            "label": v.label,
            "description": v.description,
            "is_primary": v.is_primary,
        } for k, v in SCENARIOS.items()},
        "replays": replays,
    }
    data_js = dashboard_dir / "data.js"
    data_js.write_text(
        "window.ORCS_DASHBOARD_DATA = " + json.dumps(dash_payload) + ";\n",
        encoding="utf-8",
    )

    return {
        "json_report": str(json_path),
        "markdown_summary": str(md_path),
        "dashboard_data": str(data_js),
        **charts,
    }
