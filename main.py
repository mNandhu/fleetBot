"""fleetbot command line.

    uv run python main.py serve                      start the web console
    uv run python main.py list                       show layouts and algorithms
    uv run python main.py run greedy --render        play one episode in the terminal
    uv run python main.py bench --seeds 5            compare every algorithm
    uv run python main.py train qlearning -n 300     train a learner and save it
    uv run python main.py run qlearning --load q.npz  replay trained weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from fleetbot.algorithms import Algorithm, broken, catalogue, create
from fleetbot.core.maze import LAYOUTS, render_grid
from fleetbot.core.types import Outcome, WorldSpec
from fleetbot.core.world import World
from fleetbot.runner import benchmark, run_episode, train

SPEC_FLAGS: tuple[tuple[str, type, str], ...] = (
    ("bots", int, "number of bots in the fleet"),
    ("battery-capacity", float, "full battery, in energy units"),
    ("move-cost", float, "energy burned per movement action"),
    ("carry-surcharge", float, "extra energy per move while loaded"),
    ("idle-cost", float, "energy burned by a non-movement action"),
    ("charge-rate", float, "energy restored per tick on a charging pad"),
    ("initial-packages", int, "packages waiting when the episode starts"),
    ("spawn-rate", float, "new packages per tick (0 for a fixed workload)"),
    ("max-ticks", int, "hard episode length limit"),
)


def _add_spec_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--layout", default=None, choices=sorted(LAYOUTS), help="maze to run on"
    )
    for name, caster, help_text in SPEC_FLAGS:
        parser.add_argument(f"--{name}", type=caster, default=None, help=help_text)


def _spec_from(args: argparse.Namespace) -> WorldSpec:
    """Build a spec from only the flags the user actually passed."""
    keys = ["layout"] + [name.replace("-", "_") for name, _, _ in SPEC_FLAGS]
    return WorldSpec.from_dict(
        {key: getattr(args, key) for key in keys if getattr(args, key, None) is not None}
    )


def _parse_params(pairs: Sequence[str] | None) -> dict[str, str]:
    """Turn ``--set alpha=0.2 --set gamma=0.9`` into a params dict."""
    params: dict[str, str] = {}
    for pair in pairs or ():
        if "=" not in pair:
            raise SystemExit(f"--set expects name=value, got {pair!r}")
        name, value = pair.split("=", 1)
        params[name.strip()] = value.strip()
    return params


def _load_weights(agent: Algorithm, path: str) -> None:
    """Restore saved weights and say so, or fail with a sentence a user can act on.

    Two failure modes escape ``main``'s ``except (KeyError, ValueError)`` and would
    otherwise reach the terminal as a traceback. ``Algorithm.load`` raises
    ``NotImplementedError`` for the stateless controllers, so pointing ``--load``
    at ``greedy`` -- an entirely reasonable mistake, since nothing else about the
    flag says "learners only" -- printed a bare stack. And a missing or corrupt
    file surfaces from ``numpy.load`` as an ``OSError``. Both become ``ValueError``
    so the existing handler renders them. A shape mismatch already raises
    ``ValueError`` with a good message, so it is left alone.
    """
    try:
        agent.load(path)
    except NotImplementedError as exc:
        raise ValueError(
            f"{agent.key} has no weights to load: --load only applies to trainable "
            f"algorithms ({exc})"
        ) from exc
    except OSError as exc:
        raise ValueError(f"cannot read weights from {path}: {exc}") from exc
    print(f"loaded from {path}")


def cmd_list(args: argparse.Namespace) -> int:
    print("Layouts")
    for layout in LAYOUTS.values():
        rows, cols = layout.shape
        print(
            f"  {layout.key:<12} {rows:>3}x{cols:<3} "
            f"{len(layout.pickups)}P {len(layout.dropoffs)}D {len(layout.chargers)}C "
            f"{len(layout.spawns)} spawns"
        )
        print(f"  {'':<12} {layout.description}")

    print("\nAlgorithms")
    for entry in catalogue():
        flag = " [trainable]" if entry["trainable"] else ""
        print(f"  {entry['key']:<12} {entry['label']}{flag}")
        print(f"  {'':<12} {entry['description']}")
        for param in entry["params"]:
            bounds = ""
            if param["minimum"] is not None or param["maximum"] is not None:
                bounds = f" [{param['minimum']}..{param['maximum']}]"
            print(
                f"  {'':<14} --set {param['name']}={param['default']}"
                f" ({param['kind']}{bounds}) {param['help']}"
            )

    if broken:
        print("\nSkipped modules")
        for name, exc in broken.items():
            print(f"  {name}: {type(exc).__name__}: {exc}")
    return 0


_VERDICTS: dict[Outcome, str] = {
    Outcome.CLEARED: "cleared the queue: every package that spawned was delivered",
    Outcome.STALLED: (
        "stalled: terminal but not clean, work was destroyed or nobody left can move it"
    ),
    Outcome.TIMEOUT: "hit the tick limit with work still outstanding",
}
"""Wording per terminal :class:`Outcome`, so the headline cannot contradict the
metrics printed under it."""


def cmd_run(args: argparse.Namespace) -> int:
    spec = _spec_from(args)
    agent = create(args.algorithm, _parse_params(args.set))
    world = World(spec, args.seed)
    if args.load:
        _load_weights(agent, args.load)

    # Clamped exactly as `cmd_train` clamps its report stride. `--every 0` used to
    # reach the modulo below and raise ZeroDivisionError, which `main` does not
    # translate, so a zero stride tracebacked instead of rendering every tick.
    stride = max(1, args.every)

    def show(tick: int, obs, result) -> None:
        if args.render and tick % stride == 0:
            print(
                f"\n--- tick {tick} delivered {world.metrics.delivered} "
                f"pending {world.pending} ---"
            )
            print(render_grid(world.grid()))

    result = run_episode(agent, world=world, seed=args.seed, on_step=show)
    # Read `outcome`, never `truncated`: `truncated` is the reinforcement-learning
    # time-limit flag, so it is False whenever the episode ended on its own terms --
    # including a fleet that stranded every bot and dropped the cargo it was
    # carrying. That path used to print "cleared the queue" directly above
    # `delivered 0 / lost 1 / stranded 4`. The default is unreachable while
    # `run_episode` plays to termination, and exists so a future Outcome member
    # shows up as an odd verdict rather than a KeyError.
    verdict = _VERDICTS.get(world.outcome, f"ended in state {world.outcome}")
    print(f"\n{agent.key} on {spec.layout}, seed {args.seed}: {verdict}")
    for key, value in result.metrics.as_dict().items():
        print(f"  {key:<20} {value}")
    print(f"  {'wall_seconds':<20} {result.wall_seconds:.3f}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    spec = _spec_from(args)
    keys = args.algorithms or [entry["key"] for entry in catalogue()]
    warmup = max(0, args.train_episodes)
    extra = f", {warmup} warm-up episodes for learners" if warmup else ""
    print(
        f"{len(keys)} algorithms x {args.seeds} seeds on {spec.layout} "
        f"({spec.bots} bots, {spec.initial_packages} packages, {spec.max_ticks} ticks)"
        f"{extra}\n"
    )

    # Without a warm-up a learner benchmarks from an all-zero table and can only
    # ever score 0.0 here, which read as "q-learning does not work" rather than
    # "the CLI never trained it". `benchmark` runs those episodes from
    # TRAIN_SEED_BASE, disjoint from the evaluation seeds below.
    rows = benchmark(keys, spec=spec, seeds=range(args.seeds), train_episodes=warmup)
    headers = ("algorithm", "deliv", "+/-", "ticks", "latency", "e/deliv",
               "conflict", "bump", "strand", "lost", "idle", "sec")
    widths = (14, 7, 6, 7, 9, 9, 9, 7, 8, 6, 6, 6)
    print("".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * sum(widths))
    for row in rows:
        cells = (
            row.algorithm,
            f"{row.delivered:.1f}",
            f"{row.delivered_spread:.1f}",
            f"{row.ticks:.0f}",
            f"{row.mean_latency:.1f}",
            f"{row.energy_per_delivery:.1f}",
            f"{row.conflicts:.1f}",
            f"{row.bumps:.1f}",
            f"{row.stranded:.2f}",
            f"{row.lost:.1f}",
            f"{row.idle_ratio:.2f}",
            f"{row.wall_seconds:.2f}",
        )
        print("".join(c.ljust(w) for c, w in zip(cells, widths)))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    spec = _spec_from(args)
    agent = create(args.algorithm, _parse_params(args.set))
    if args.load:
        _load_weights(agent, args.load)
    window: list[int] = []
    stride = max(1, args.report_every)

    def report(episode: int, result) -> None:
        window.append(result.metrics.delivered)
        if (episode + 1) % stride == 0:
            recent = window[-stride:]
            print(
                f"  episode {episode + 1:>4}  "
                f"delivered {sum(recent) / len(recent):.2f}  "
                f"latency {result.metrics.mean_latency:.1f}"
            )

    print(f"training {agent.key} for {args.episodes} episodes on {spec.layout}")
    train(agent, spec=spec, episodes=args.episodes, seed=args.seed, on_episode=report)

    # Held out by construction rather than by a magic offset. `train` walks
    # `args.seed .. args.seed + episodes - 1`, so one past the end is the first
    # seed the agent provably never trained on. The old `args.seed + 10_000` shared
    # its magnitude with `runner.TRAIN_SEED_BASE` and fell *inside* the training
    # range for any `-n` above 10_000, scoring memorisation as generalisation.
    held_out_seed = args.seed + max(1, args.episodes)
    held_out = run_episode(agent, spec=spec, seed=held_out_seed, learn=False)
    print(
        f"\nheld-out seed {held_out_seed}: "
        f"{held_out.metrics.delivered} delivered, "
        f"latency {held_out.metrics.mean_latency:.1f}"
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        agent.save(str(out))
        print(f"saved to {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from fleetbot.server import serve

    print(f"fleetbot console on http://{args.host}:{args.port}")
    serve(host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fleetbot",
        description="Multi-bot warehouse simulator for comparing fleet control algorithms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="show available layouts and algorithms")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="play one episode")
    p_run.add_argument("algorithm")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--render", action="store_true", help="print the grid as it runs")
    p_run.add_argument("--every", type=int, default=25,
                       help="ticks between renders (below 1 renders every tick)")
    p_run.add_argument("--set", action="append", metavar="NAME=VALUE",
                       help="algorithm parameter, repeatable")
    p_run.add_argument("--load", default=None,
                       help="weights saved by `train --out`, loaded before the episode")
    _add_spec_flags(p_run)
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench", help="compare algorithms over shared seeds")
    p_bench.add_argument("algorithms", nargs="*",
                         help="default: every registered algorithm")
    p_bench.add_argument("--seeds", type=int, default=5)
    p_bench.add_argument("--train-episodes", type=int, default=0,
                         help="warm-up episodes for trainable algorithms (0 for none)")
    _add_spec_flags(p_bench)
    p_bench.set_defaults(func=cmd_bench)

    p_train = sub.add_parser("train", help="train a learning algorithm")
    p_train.add_argument("algorithm")
    p_train.add_argument("-n", "--episodes", type=int, default=200)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--report-every", type=int, default=20)
    p_train.add_argument("--out", default=None, help="path to save learned weights")
    p_train.add_argument("--load", default=None,
                         help="weights to resume from, saved by an earlier --out")
    p_train.add_argument("--set", action="append", metavar="NAME=VALUE")
    _add_spec_flags(p_train)
    p_train.set_defaults(func=cmd_train)

    p_serve = sub.add_parser("serve", help="start the web console")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true", help="reload on source changes")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
