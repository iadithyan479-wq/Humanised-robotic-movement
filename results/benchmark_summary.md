# ORCS Humanoid Dodge Lab — Verified Benchmark Report

Built on [`lok-i/orcs`](https://github.com/lok-i/orcs) (Unitree G1 flat-hand, frozen GEAR-SONIC WBC + rank-16 LoRA adapter `model_7500.pt`).

- **Accuracy Gate (`>= 90%`)**: **PASS**
- **Episode Survival (10 s, 0 hits & 0 falls)**: **95.3%** (61/64, 95% Wilson CI: 87.1%–98.4%, margin: +5.31 pp)
- **Resolved-Throw Dodge Accuracy**: **98.4%** (186/189, 95% Wilson CI: 95.4%–99.5%, censored mid-flight at timeout: 27, margin: +8.41 pp)
- **Zero-Init LoRA == Frozen Base Check**: `max_abs_diff = 0.00e+00` (EXACT)
- **Checkpoint SHA-256 Verified**: `True` (230,176 LoRA params = 1.57% of actor)
- **Total Eval Wall Time (CPU Warp)**: `1898.0 s`

## 1. Primary Ablation — Official ORCS Nominal Eval

| Policy | Episodes | Episode Survival (95% CI) | Resolved Throws | Per-Throw Dodge (95% CI) | Hits | Falls | Mean Return | Mean Alive (s) | Max Drift (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SONIC + LoRA (release) | 64 | 95.3% (87.1%–98.4%) | 186/189 | 98.4% (95.4%–99.5%) | 3 | 0 | 10.02 | 9.86 | 0.15 |
| SuperMimic Base (zero-init LoRA) | 16 | 0.0% (0.0%–19.4%) | 0/16 | 0.0% (0.0%–19.4%) | 16 | 0 | 3.63 | 3.27 | 0.05 |
| SONIC Base (zero-init LoRA) | 64 | 0.0% (0.0%–5.7%) | 1/65 | 1.5% (0.3%–8.2%) | 64 | 0 | 3.40 | 3.08 | 0.02 |
| Zero-Action Stander | 64 | 0.0% (0.0%–5.7%) | 41/105 | 39.0% (30.3%–48.6%) | 64 | 0 | 4.08 | 4.50 | 0.94 |

## 2. Paired Exact McNemar Significance Tests

- **release_vs_initial**: n=64 paired episodes, release-only survived=61, baseline-only survived=0, exact two-sided `p = 8.674e-19`
- **release_vs_zero**: n=64 paired episodes, release-only survived=61, baseline-only survived=0, exact two-sided `p = 8.674e-19`

## 3. Sim2Real & Out-of-Distribution Stress Suite (`release` LoRA)

| Scenario | Episodes | Episode Survival | Per-Throw Dodge | Hits | Falls | Mean Return | >=90% Survival? |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sensor Noise (Sim2Real) | 32 | 90.6% | 96.7% | 3 | 0 | 9.66 | PASS |
| Zero Aim Jitter | 32 | 100.0% | 100.0% | 0 | 0 | 9.98 | PASS |
| Low-Arc Torso/Head Shots | 32 | 100.0% | 100.0% | 0 | 0 | 10.12 | PASS |
| Rapid Barrage | 32 | 78.1% | 96.6% | 7 | 0 | 7.48 | BELOW 90% |
| Wide Cone (±55°) | 32 | 78.1% | 92.6% | 7 | 0 | 9.15 | BELOW 90% |
| Fast Reaction (0.42–0.50 s) | 32 | 12.5% | 50.0% | 28 | 0 | 5.16 | BELOW 90% |

## 4. Generated Artifacts

- `accuracy_comparison`: `C:\Users\manaf\Downloads\Humanoid Robotics Movement\results\accuracy_comparison.png`
- `stress_robustness`: `C:\Users\manaf\Downloads\Humanoid Robotics Movement\results\stress_robustness.png`
- `lora_diagnostics`: `C:\Users\manaf\Downloads\Humanoid Robotics Movement\results\lora_diagnostics.png`
- `clearance_timeline`: `C:\Users\manaf\Downloads\Humanoid Robotics Movement\results\clearance_timeline.png`
