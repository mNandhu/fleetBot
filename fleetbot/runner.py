"""Episode driver and benchmark harness.

This is the only place that knows the order of the algorithm lifecycle:
``reset`` once, then ``act`` / ``step`` / ``observe`` per tick, then
``end_episode``. The web server and the CLI both go through here so a run looks
identical whether or not anybody is watching it.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from .algorithms import Algorithm, create
from .core.types import Action, Metrics, Observation, StepResult, WorldSpec
from .core.world import World

StepHook = Callable[[int, Observation, StepResult], None]


@dataclass(slots=True)
class EpisodeResult:
    """One episode's outcome, plus the delivery curve for plotting."""

    algorithm: str
    layout: str
    seed: int
    metrics: Metrics
    timeline: list[int] = field(default_factory=list)
    wall_seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "layout": self.layout,
            "seed": self.seed,
            "metrics": self.metrics.as_dict(),
            "timeline": self.timeline,
            "wall_seconds": round(self.wall_seconds, 4),
        }


@dataclass(slots=True)
class BenchmarkRow:
    """An algorithm's aggregate across seeds. Mean plus spread, never a single run."""

    algorithm: str
    label: str
    episodes: int
    delivered: float
    delivered_spread: float
    ticks: float
    throughput: float
    mean_latency: float
    energy_per_delivery: float
    conflicts: float
    bumps: float
    stranded: float
    lost: float
    idle_ratio: float
    wall_seconds: float
    timeline: list[float]

    def as_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "label": self.label,
            "episodes": self.episodes,
            "delivered": round(self.delivered, 2),
            "delivered_spread": round(self.delivered_spread, 2),
            "ticks": round(self.ticks, 1),
            "throughput": round(self.throughput, 5),
            "mean_latency": round(self.mean_latency, 2),
            "energy_per_delivery": round(self.energy_per_delivery, 2),
            "conflicts": round(self.conflicts, 2),
            "bumps": round(self.bumps, 2),
            "stranded": round(self.stranded, 2),
            "lost": round(self.lost, 2),
            "idle_ratio": round(self.idle_ratio, 4),
            "wall_seconds": round(self.wall_seconds, 3),
            "timeline": [round(v, 2) for v in self.timeline],
        }


def run_episode(
    algorithm: Algorithm,
    spec: WorldSpec | None = None,
    seed: int = 0,
    world: World | None = None,
    episode: int = 0,
    on_step: StepHook | None = None,
    learn: bool = True,
) -> EpisodeResult:
    """Play one episode to termination and return its result.

    Reuses ``world`` when given, which is how training loops avoid rebuilding the
    layout every episode. ``learn=False`` suppresses the :meth:`observe` hook so
    a trained agent can be evaluated without further updates.
    """
    if world is None:
        world = World(spec or WorldSpec(), seed)
    else:
        world.reset(seed)

    algorithm.reset(world.context(episode))
    started = time.perf_counter()
    timeline: list[int] = [0]
    obs = world.observe()

    while not world.done:
        actions = _sanitise(algorithm.act(obs))
        result = world.step(actions)
        if learn:
            algorithm.observe(obs, actions, result)
        if on_step is not None:
            on_step(world.tick, obs, result)
        obs = result.observation
        timeline.append(world.metrics.delivered)

    elapsed = time.perf_counter() - started
    algorithm.end_episode(obs, world.metrics.as_dict())
    return EpisodeResult(
        algorithm=algorithm.key,
        layout=world.spec.layout,
        seed=seed,
        metrics=world.metrics,
        timeline=timeline,
        wall_seconds=elapsed,
    )


def _sanitise(actions) -> dict[int, Action]:
    """Accept a mapping or a sequence from ``act`` and hand the world a mapping."""
    if isinstance(actions, Mapping):
        return dict(actions)
    return dict(enumerate(actions))


def train(
    algorithm: Algorithm,
    spec: WorldSpec | None = None,
    episodes: int = 200,
    seed: int = 0,
    on_episode: Callable[[int, EpisodeResult], None] | None = None,
) -> list[EpisodeResult]:
    """Run ``episodes`` learning episodes, varying the seed each time.

    Seeds walk forward so the agent sees different package layouts and cannot
    memorise one episode. Works for any algorithm; it is just a no-op for the
    ones that do not implement :meth:`Algorithm.observe`.
    """
    world = World(spec or WorldSpec(), seed)
    history: list[EpisodeResult] = []
    for episode in range(episodes):
        result = run_episode(
            algorithm, world=world, seed=seed + episode, episode=episode, learn=True
        )
        history.append(result)
        if on_episode is not None:
            on_episode(episode, result)
    return history


TRAIN_SEED_BASE = 10_000
"""Training seeds start here, well clear of any realistic evaluation seed."""


def benchmark(
    algorithms: Sequence[str] | Sequence[tuple[str, Mapping]],
    spec: WorldSpec | None = None,
    seeds: Iterable[int] = (0, 1, 2, 3, 4),
    train_episodes: int = 0,
) -> list[BenchmarkRow]:
    """Run every algorithm over the same seeds and aggregate.

    Same spec, same seeds, same starting packages for everyone: the only variable
    is the controller. Returns one row per algorithm, sorted by deliveries.

    ``train_episodes`` gives each :attr:`Algorithm.trainable` controller that many
    learning episodes first. Those run on seeds from :data:`TRAIN_SEED_BASE`
    upward, deliberately disjoint from the evaluation seeds, so the row measures
    what the policy generalises to rather than what it memorised. Evaluation runs
    with learning off and there is no knob to change that, so the policy is frozen
    while measured and every seed sees the same agent — a comparison where one row
    kept learning between seeds is not a comparison.
    """
    spec = spec or WorldSpec()
    seed_list = list(seeds)
    world = World(spec, seed_list[0] if seed_list else 0)
    rows: list[BenchmarkRow] = []

    for entry in algorithms:
        key, params = entry if isinstance(entry, tuple) else (entry, {})
        agent = create(key, params)
        if train_episodes > 0 and type(agent).trainable:
            train(agent, spec=spec, episodes=train_episodes, seed=TRAIN_SEED_BASE)
        results = [
            run_episode(agent, world=world, seed=s, episode=i, learn=False)
            for i, s in enumerate(seed_list)
        ]
        rows.append(_aggregate(key, type(agent).label or key, results, spec.max_ticks))

    rows.sort(key=lambda r: (-r.delivered, r.mean_latency))
    return rows


def _aggregate(
    key: str, label: str, results: Sequence[EpisodeResult], max_ticks: int
) -> BenchmarkRow:
    """Mean every metric across episodes, and average the delivery curves."""
    delivered = [r.metrics.delivered for r in results]
    span = max_ticks + 1
    curve = [0.0] * span
    for result in results:
        for t in range(span):
            # Episodes end at different ticks; hold the final value so the mean
            # curve does not dip when a fast run stops early.
            i = min(t, len(result.timeline) - 1)
            curve[t] += result.timeline[i]
    if results:
        curve = [v / len(results) for v in curve]

    def mean(pick: Callable[[EpisodeResult], float]) -> float:
        return statistics.fmean(pick(r) for r in results) if results else 0.0

    return BenchmarkRow(
        algorithm=key,
        label=label,
        episodes=len(results),
        delivered=mean(lambda r: r.metrics.delivered),
        delivered_spread=statistics.pstdev(delivered) if len(delivered) > 1 else 0.0,
        ticks=mean(lambda r: r.metrics.ticks),
        throughput=mean(lambda r: r.metrics.throughput),
        mean_latency=mean(lambda r: r.metrics.mean_latency),
        energy_per_delivery=mean(lambda r: r.metrics.energy_per_delivery),
        conflicts=mean(lambda r: r.metrics.conflicts),
        bumps=mean(lambda r: r.metrics.bumps),
        stranded=mean(lambda r: r.metrics.stranded),
        lost=mean(lambda r: r.metrics.lost),
        idle_ratio=mean(lambda r: r.metrics.idle_ratio),
        wall_seconds=mean(lambda r: r.wall_seconds),
        timeline=curve,
    )
