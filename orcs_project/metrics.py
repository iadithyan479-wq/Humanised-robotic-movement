"""Pure statistical and throw-accounting utilities for dodge evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score confidence interval (fraction in [0, 1])."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value using the binomial distribution.

    Args:
        b: Paired cases where policy A succeeded and policy B failed.
        c: Paired cases where policy A failed and policy B succeeded.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided sum: 2 * sum_{i=0..k} C(n, i) * 0.5^n
    # Compute in log-space / iterative ratios to stay overflow-safe for large n.
    tail = 0.0
    for i in range(k + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


@dataclass
class ThrowTracker:
    """Tracks per-env throws and separates resolved dodges, hits, falls, and censored throws."""

    num_envs: int
    in_flight: list[bool] = field(init=False)
    prev_flight_counter: list[int] = field(init=False)
    current_min_pelvis_d: list[float] = field(init=False)
    current_min_body_surface_d: list[float] = field(init=False)
    total_launched: int = 0
    dodged: int = 0
    hits: int = 0
    unresolved_fall: int = 0
    censored_timeout: int = 0
    resolved_min_pelvis_distances: list[float] = field(default_factory=list)
    resolved_min_body_surface_distances: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.in_flight = [False] * self.num_envs
        self.prev_flight_counter = [0] * self.num_envs
        self.current_min_pelvis_d = [math.inf] * self.num_envs
        self.current_min_body_surface_d = [math.inf] * self.num_envs

    def update(
        self,
        flight_counters: list[int],
        active_mask: list[bool],
        pelvis_distances: list[float],
        body_surface_distances: list[float],
        hit_now: list[bool],
        fall_now: list[bool],
        timeout_now: list[bool],
    ) -> list[tuple[int, str]]:
        """Advance throw state by one control step.

        Returns list of (env_idx, event) for discrete events emitted on this step.
        """
        events: list[tuple[int, str]] = []
        for i in range(self.num_envs):
            if not active_mask[i]:
                continue
            cur = int(flight_counters[i])
            prev = self.prev_flight_counter[i]

            # If a previous throw just ended its flight window before a new one started, resolve it.
            # Guard against timeout auto-resets which also zero the flight counter.
            if self.in_flight[i] and cur == 0 and not hit_now[i] and not fall_now[i] and not timeout_now[i]:
                self.dodged += 1
                self.resolved_min_pelvis_distances.append(self.current_min_pelvis_d[i])
                self.resolved_min_body_surface_distances.append(self.current_min_body_surface_d[i])
                self.in_flight[i] = False
                events.append((i, "dodge"))

            # Detect a new throw launch (ThrowBall resets _flight from <=cur-1 up to flight_window_steps).
            if cur > prev:
                if self.in_flight[i] and not hit_now[i] and not fall_now[i]:
                    # Overlapping launch before prior flight window ended: prior throw missed!
                    self.dodged += 1
                    self.resolved_min_pelvis_distances.append(self.current_min_pelvis_d[i])
                    self.resolved_min_body_surface_distances.append(self.current_min_body_surface_d[i])
                    events.append((i, "dodge"))
                self.in_flight[i] = True
                self.total_launched += 1
                self.current_min_pelvis_d[i] = pelvis_distances[i]
                self.current_min_body_surface_d[i] = body_surface_distances[i]
                events.append((i, "launch"))
            elif self.in_flight[i]:
                self.current_min_pelvis_d[i] = min(self.current_min_pelvis_d[i], pelvis_distances[i])
                self.current_min_body_surface_d[i] = min(self.current_min_body_surface_d[i], body_surface_distances[i])

            # Resolve episode terminations.
            if hit_now[i]:
                self.hits += 1
                if self.in_flight[i]:
                    self.resolved_min_pelvis_distances.append(self.current_min_pelvis_d[i])
                    self.resolved_min_body_surface_distances.append(self.current_min_body_surface_d[i])
                    self.in_flight[i] = False
                else:
                    # Edge case: contact occurred after flight window counter hit 0.
                    self.total_launched += 1
                    self.resolved_min_pelvis_distances.append(pelvis_distances[i])
                    self.resolved_min_body_surface_distances.append(body_surface_distances[i])
                events.append((i, "hit"))
            elif fall_now[i]:
                if self.in_flight[i]:
                    self.unresolved_fall += 1
                    self.in_flight[i] = False
                events.append((i, "fall"))
            elif timeout_now[i]:
                if self.in_flight[i]:
                    self.censored_timeout += 1
                    self.in_flight[i] = False
                events.append((i, "timeout"))

            self.prev_flight_counter[i] = cur
        return events

    def finalize_remaining(self, still_active: list[bool]) -> None:
        """Censor any throws still mid-flight when evaluation stops at max_steps."""
        for i in range(self.num_envs):
            if still_active[i] and self.in_flight[i]:
                self.censored_timeout += 1
                self.in_flight[i] = False

    @property
    def resolved_total(self) -> int:
        return self.dodged + self.hits

    @property
    def dodge_accuracy(self) -> float:
        return self.dodged / self.resolved_total if self.resolved_total > 0 else 0.0

    def to_summary(self) -> dict:
        lo, hi = wilson_ci(self.dodged, self.resolved_total)
        mean_pelvis = (
            sum(self.resolved_min_pelvis_distances) / len(self.resolved_min_pelvis_distances)
            if self.resolved_min_pelvis_distances
            else None
        )
        mean_body = (
            sum(self.resolved_min_body_surface_distances) / len(self.resolved_min_body_surface_distances)
            if self.resolved_min_body_surface_distances
            else None
        )
        return {
            "total_launched": self.total_launched,
            "resolved_total": self.resolved_total,
            "dodged": self.dodged,
            "hits": self.hits,
            "unresolved_fall": self.unresolved_fall,
            "censored_timeout": self.censored_timeout,
            "dodge_accuracy": self.dodge_accuracy,
            "dodge_ci95": [lo, hi],
            "mean_min_pelvis_clearance_m": mean_pelvis,
            "mean_min_body_surface_clearance_m": mean_body,
        }


def aggregate_seed_results(seed_runs: list[dict], target: float = 0.90) -> dict:
    """Combine multiple per-seed evaluation dictionaries into one summary."""
    ep_outcomes: list[str] = []
    returns: list[float] = []
    survival_s: list[float] = []
    action_l2: list[float] = []
    station_drift_max: list[float] = []
    pelvis_clear: list[float] = []
    body_clear: list[float] = []
    total_launched = 0
    dodged = 0
    hits_throw = 0
    unresolved_fall = 0
    censored_timeout = 0
    wall_time_s = 0.0

    for run in seed_runs:
        ep_outcomes.extend(run["episode_outcomes"])
        returns.extend(run["episode_returns"])
        survival_s.extend(run["episode_survival_s"])
        action_l2.extend(run["episode_mean_action_l2"])
        station_drift_max.extend(run["episode_max_station_drift_m"])
        pelvis_clear.extend(run["resolved_min_pelvis_distances"])
        body_clear.extend(run["resolved_min_body_surface_distances"])
        t = run["throws"]
        total_launched += t["total_launched"]
        dodged += t["dodged"]
        hits_throw += t["hits"]
        unresolved_fall += t["unresolved_fall"]
        censored_timeout += t["censored_timeout"]
        wall_time_s += run["wall_time_s"]

    n_eps = len(ep_outcomes)
    ep_survived = sum(1 for o in ep_outcomes if o == "survived")
    ep_hits = sum(1 for o in ep_outcomes if o == "hit")
    ep_falls = sum(1 for o in ep_outcomes if o == "fall")
    resolved_total = dodged + hits_throw

    ep_acc = ep_survived / n_eps if n_eps > 0 else 0.0
    ep_ci = list(wilson_ci(ep_survived, n_eps))
    th_acc = dodged / resolved_total if resolved_total > 0 else 0.0
    th_ci = list(wilson_ci(dodged, resolved_total))

    def _mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "num_episodes": n_eps,
        "episodes_survived": ep_survived,
        "episodes_hit": ep_hits,
        "episodes_fall": ep_falls,
        "episode_survival_accuracy": ep_acc,
        "episode_survival_ci95": ep_ci,
        "hit_rate": ep_hits / n_eps if n_eps > 0 else 0.0,
        "fall_rate": ep_falls / n_eps if n_eps > 0 else 0.0,
        "throws": {
            "total_launched": total_launched,
            "resolved_total": resolved_total,
            "dodged": dodged,
            "hits": hits_throw,
            "unresolved_fall": unresolved_fall,
            "censored_timeout": censored_timeout,
            "dodge_accuracy": th_acc,
            "dodge_ci95": th_ci,
            "mean_min_pelvis_clearance_m": _mean(pelvis_clear),
            "mean_min_body_surface_clearance_m": _mean(body_clear),
        },
        "mean_return": _mean(returns),
        "mean_survival_s": _mean(survival_s),
        "mean_action_l2": _mean(action_l2),
        "mean_max_station_drift_m": _mean(station_drift_max),
        "passes_90_episode_survival": ep_acc >= target,
        "passes_90_throw_dodge": th_acc >= target,
        "wall_time_s": wall_time_s,
        "seeds": [r["seed"] for r in seed_runs],
        "episode_outcomes": ep_outcomes,
        "per_seed": [
            {
                "seed": r["seed"],
                "num_episodes": r["num_episodes"],
                "episodes_survived": r["episodes_survived"],
                "episode_survival_accuracy": r["episode_survival_accuracy"],
                "throw_dodge_accuracy": r["throws"]["dodge_accuracy"],
                "resolved_throws": r["throws"]["resolved_total"],
                "hits": r["throws"]["hits"],
                "falls": r["episodes_fall"],
            }
            for r in seed_runs
        ],
    }
