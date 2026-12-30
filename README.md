# ORCS Humanoid Dodge Lab

A reproducible humanoid robotics control, evaluation, and interactive 3D visualization project built directly on [`lok-i/orcs`](https://github.com/lok-i/orcs) (*Optimize, Retarget, Control Suite* — Unitree G1 flat-hand humanoid with frozen **GEAR-SONIC** whole-body control and rank-16 **LoRA** adaptation).

## Result Summary — `>= 90%` Accuracy Gate: **PASS**

Evaluated on the **unmodified official `Orcs-Dodge-AdaptSonic` `play=True` configuration** across **64 paired episodes** (`seeds = 101, 202, 303, 404`, 16 parallel envs/seed, full 10.0 s episodes @ 50 Hz, `stand_fraction=0`, any-link ball contact termination):

| Policy | Episodes | Episode Survival (95% Wilson CI) | Resolved Throws | Per-Throw Dodge (95% Wilson CI) | Hits | Falls | Mean Return | Mean Alive (s) | Max Drift (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SONIC + LoRA (`release`, `model_7500.pt`)** | **64** | **95.3% (87.1%–98.4%)** | **186/189** | **98.4% (95.4%–99.5%)** | **3** | **0** | **10.02** | **9.86** | **0.15** |
| SuperMimic Base (zero-init LoRA) | 16 | 0.0% (0.0%–19.4%) | 0/16 | 0.0% (0.0%–19.4%) | 16 | 0 | 3.63 | 3.27 | 0.05 |
| SONIC Base (zero-init LoRA) | 64 | 0.0% (0.0%–5.7%) | 1/65 | 1.5% (0.3%–8.2%) | 64 | 0 | 3.40 | 3.08 | 0.02 |
| Zero-Action Stander | 64 | 0.0% (0.0%–5.7%) | 41/105 | 39.0% (30.3%–48.6%) | 64 | 0 | 4.08 | 4.50 | 0.94 |

- **27** throws still mid-flight at the 10.0 s episode timeout were strictly **censored** (excluded from the resolved-throw denominator so accuracy is never inflated).
- **Paired exact McNemar test** (`release` vs. `initial` frozen SONIC): `p = 8.674e-19` (`61` release-only survivals, `0` baseline-only).
- **Paired exact McNemar test** (`release` vs. `zero` stander): `p = 8.674e-19` (`61` release-only survivals, `0` baseline-only).
- **Zero-init LoRA bit-exactness check**: `max_abs_diff = 0.00e+00` vs. frozen `SonicBaseModel`.
- **LoRA parameter efficiency**: `230,176` trainable parameters (`1.57%` of full actor including encoder, `2.21%` of decoder + LoRA).
- **Checkpoint integrity**: SHA-256 verified against `orcs/src/orcs/release.json` (`lkrajan/orcs`, `model_7500.pt`, 65,248,970 bytes).

### Per-Seed Breakdown (`release` LoRA, Official Nominal Eval)

| Seed | Episodes | Survived | Episode Survival | Resolved Throws | Per-Throw Dodge |
|---:|---:|---:|---:|---:|---:|
| 101 | 16 | 15 | 93.8% | 44/45 | 97.8% |
| 202 | 16 | 16 | 100.0% | 51/51 | 100.0% |
| 303 | 16 | 16 | 100.0% | 46/46 | 100.0% |
| 404 | 16 | 14 | 87.5% | 45/47 | 95.7% |

### Sim2Real & Out-of-Distribution Stress Suite (`release` LoRA)

To show real operating boundaries honestly rather than only nominal results:

| Scenario | Episodes | Episode Survival | Per-Throw Dodge | Hits | Falls | Mean Return | `>= 90%` Survival? |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sensor Noise (Sim2Real `OBS_NOISE`) | 32 | 90.6% | 96.7% | 3 | 0 | 9.66 | PASS |
| Zero Aim Jitter (`aim_noise=0.0`) | 32 | 100.0% | 100.0% | 0 | 0 | 9.98 | PASS |
| Low-Arc Torso/Head Shots (`low_arc_fraction=1.0`) | 32 | 100.0% | 100.0% | 0 | 0 | 10.12 | PASS |
| Rapid Barrage (`0.8–1.8 s` interval) | 32 | 78.1% | 96.6% | 7 | 0 | 7.48 | BELOW 90% |
| Wide Cone (`±55°` bearing) | 32 | 78.1% | 92.6% | 7 | 0 | 9.15 | BELOW 90% |
| Fast Reaction (`0.42–0.50 s` flight time) | 32 | 12.5% | 50.0% | 28 | 0 | 5.16 | BELOW 90% |

## Visual Outputs

- **Offline Interactive 3D Replay & Analytics Dashboard**: [`dashboard/index.html`](dashboard/index.html) (100% offline, zero external CDN dependencies — drag-to-orbit 3D Unitree G1 skeleton replay, trajectory trails, telemetry sparklines, ablation/stress/LoRA SVG charts, and native MuJoCo GIF gallery)
- **Native MuJoCo Renders** (compiled flat-hand Unitree G1 + ball):
  - `results/replay_release_best_dodge.gif` & `results/strip_release_best_dodge.png`
  - `results/replay_initial_hit.gif` & `results/strip_initial_hit.png`
  - `results/replay_release_failure.gif` & `results/strip_release_failure.png`
  - `results/replay_zero_stander.gif`
- **Analytical Charts**:
  - `results/accuracy_comparison.png`
  - `results/stress_robustness.png`
  - `results/lora_diagnostics.png`
  - `results/clearance_timeline.png`
- **Structured Reports**:
  - `results/benchmark_report.json`
  - `results/benchmark_summary.md`

## Project Structure

```text
.
├── orcs/                  # Unmodified lok-i/orcs clone + pinned deps.lock deps (mocke, rsl_rl, assets) + nominal stand clip
├── orcs_project/          # Core project package
│   ├── config.py          # Policies, nominal + 6 stress scenarios, target gate (0.90)
│   ├── metrics.py         # Wilson 95% CI, exact McNemar test, censored-aware ThrowTracker
│   ├── integrity.py       # deps.lock SHA, task registration, clip, checkpoint SHA-256 & LoRA SVD audit
│   ├── evaluator.py       # Vectorized mjlab / mujoco_warp evaluator + trajectory recorder + zero-init check
│   ├── render.py          # Native offscreen mujoco.Renderer GIF & keyframe strip generator
│   ├── report.py          # JSON, Markdown, 4 Matplotlib charts, and offline dashboard data.js builder
│   └── cli.py             # Unified CLI (verify | benchmark | play | dashboard)
├── dashboard/             # 100% offline interactive 3D replay & analytics studio
├── results/               # Generated benchmark reports, charts, recordings (.npz), GIFs, strips
├── tests/                 # Automated pytest unit & accuracy-gate checks
├── verify_setup.py        # Launcher: integrity & SHA-256 audit
├── run_benchmark.py       # Launcher: full benchmark + charts + renders
└── launch_viewer.py       # Launcher: offline dashboard or live mjlab MuJoCo/Viser viewer
```

## Quick Commands

```powershell
# 1. Verify pinned deps, checkpoint SHA-256, task registration, and nominal stand clip
.\.venv\Scripts\python.exe verify_setup.py

# 2. Run unit tests + accuracy gate assertion
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Open the offline interactive 3D Replay & Analytics Dashboard
.\.venv\Scripts\python.exe launch_viewer.py dashboard

# 4. Launch the live interactive mjlab MuJoCo viewer
.\.venv\Scripts\python.exe launch_viewer.py play --agent release --viewer native

# 5. Re-run the quick (16-ep) or full (64-ep + stress) benchmark
.\.venv\Scripts\python.exe run_benchmark.py --quick
.\.venv\Scripts\python.exe run_benchmark.py --seeds 101 202 303 404 --num-envs 16
```

## Windows CPU Compatibility Notes

This project runs the full `lok-i/orcs` + `mjlab 1.4.0` + `mujoco_warp 3.8.1` + `warp-lang 1.13.0` simulation stack natively on **Windows CPU** without requiring an NVIDIA GPU:

1. **PyTorch `2.10.0+cpu` pin**: `mjlab 1.4.0` uses `@torch.jit.script` at import time, which PyTorch `2.16` removed.
2. **NTFS reserved directory name `aux`**: `lok-i/rsl_rl` contains `rsl_rl/extensions/aux/` (a reserved name on Windows). `rsl_rl` is checked out without that unused directory and guarded with a `try/except ModuleNotFoundError` in `orcs/dependencies/rsl_rl/rsl_rl/extensions/__init__.py` and `orcs/dependencies/rsl_rl/rsl_rl/algorithms/__init__.py`. None of `orcs`'s Dodge/LoRA policies use `PPOAux`.
3. **Training vs. evaluation**: Evaluating released LoRA policies and running controlled benchmarks runs comfortably on CPU (`~55 s` per 16 full 10 s episodes once Warp CPU kernels are cached). Training new PPO policies from scratch at `4096` parallel envs requires a CUDA GPU (Linux recommended per upstream `mjlab`).
