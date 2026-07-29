"""The simulator.

One tick is: read every bot's action, resolve movement conflicts, charge
batteries, apply pick/drop, spawn new work, then hand back a fresh
:class:`Observation`. Given the same :class:`WorldSpec` and seed the whole thing
replays exactly, which is what makes algorithm comparison meaningful.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import AbstractSet, Iterable, Mapping

import numpy as np

from .maze import Layout, get_layout
from .types import (
    DELTAS,
    MOVES,
    Action,
    Bot,
    Cell,
    Coord,
    EpisodeContext,
    Event,
    EventKind,
    Metrics,
    Observation,
    Outcome,
    Package,
    StepResult,
    WorldSpec,
)


class World:
    """Mutable simulation state for a single episode."""

    def __init__(self, spec: WorldSpec | None = None, seed: int = 0) -> None:
        self.spec = spec or WorldSpec()
        self.layout: Layout = get_layout(self.spec.layout)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.bots: list[Bot] = []
        self.packages: list[Package] = []
        self._by_id: dict[int, Package] = {}
        self.metrics = Metrics()
        self.done = False
        self.truncated = False
        self.outcome = Outcome.RUNNING
        self._next_package_id = 0
        self.reset(seed)

    # -- lifecycle ------------------------------------------------------------

    def reset(self, seed: int | None = None) -> Observation:
        """Rebuild the episode from scratch. Same seed means same episode."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.done = False
        self.truncated = False
        self.outcome = Outcome.RUNNING
        self.metrics = Metrics()
        self._next_package_id = 0
        self.packages = []
        self._by_id = {}
        self.bots = self._place_bots()
        for _ in range(self.spec.initial_packages):
            self._spawn_package()
        return self.observe()

    def _place_bots(self) -> list[Bot]:
        """Seat bots on spawn pads, spilling onto free floor when short on pads."""
        wanted = max(0, self.spec.bots)
        slots = list(self.layout.spawns)
        if len(slots) < wanted:
            taken = set(slots)
            for cell in self.layout.floor_cells():
                if len(slots) >= wanted:
                    break
                if cell in taken or self.layout.terrain[cell] != Cell.EMPTY:
                    continue
                slots.append(cell)
                taken.add(cell)
        if len(slots) < wanted:
            raise ValueError(
                f"layout {self.layout.key!r} has room for {len(slots)} bots, asked for {wanted}"
            )
        return [
            Bot(
                id=i,
                pos=slots[i],
                battery=self.spec.battery_capacity,
                capacity=self.spec.battery_capacity,
            )
            for i in range(wanted)
        ]

    def context(self, episode: int = 0) -> EpisodeContext:
        """Static description of the episode, for algorithm setup."""
        return EpisodeContext(
            spec=self.spec,
            terrain=self.layout.terrain,
            pickups=self.layout.pickups,
            dropoffs=self.layout.dropoffs,
            chargers=self.layout.chargers,
            seed=self.seed,
            episode=episode,
        )

    def observe(self) -> Observation:
        """Snapshot the world. Cheap; safe to hand to untrusted algorithm code."""
        return Observation(
            tick=self.tick,
            terrain=self.layout.terrain,
            bots=tuple(bot.view() for bot in self.bots),
            packages=tuple(p.view() for p in self.packages if not p.done),
            pickups=self.layout.pickups,
            dropoffs=self.layout.dropoffs,
            chargers=self.layout.chargers,
            spec=self.spec,
            max_ticks=self.spec.max_ticks,
        )

    def grid(self) -> np.ndarray:
        """Composited integer grid: terrain with bots written in as :attr:`Cell.BOT`."""
        composite = np.array(self.layout.terrain, dtype=np.int8)
        for bot in self.bots:
            composite[bot.pos] = Cell.BOT
        return composite

    # -- packages -------------------------------------------------------------

    def _spawn_package(self) -> Package | None:
        """Drop a new package on a random pickup station, if there is room."""
        pending = sum(1 for p in self.packages if p.waiting)
        if pending >= self.spec.max_pending or not self.layout.pickups:
            return None
        origin = tuple(self.layout.pickups[self.rng.integers(len(self.layout.pickups))])
        package = Package(
            id=self._next_package_id, origin=origin, spawn_tick=self.tick  # type: ignore[arg-type]
        )
        self._next_package_id += 1
        self.packages.append(package)
        self._by_id[package.id] = package
        self.metrics.spawned += 1
        return package

    def _waiting_at(self, cell: Coord) -> Package | None:
        """Oldest package waiting on ``cell``. FIFO keeps latency honest."""
        best: Package | None = None
        for package in self.packages:
            if package.waiting and package.origin == cell:
                if best is None or package.spawn_tick < best.spawn_tick:
                    best = package
        return best

    # -- stepping -------------------------------------------------------------

    def step(self, actions: Mapping[int, Action] | Iterable[Action]) -> StepResult:
        """Advance one tick and return what happened.

        ``actions`` may be a ``{bot_id: Action}`` mapping or a positional
        iterable. Anything missing or invalid is treated as :attr:`Action.WAIT`,
        so a half-broken algorithm still produces a comparable run instead of a
        traceback.
        """
        if self.done:
            return StepResult(self.observe(), (), 0.0, True, self.truncated)

        intents = self._normalise(actions)
        self.tick += 1
        events: list[Event] = []

        targets = self._intended_targets(intents, events)
        self._resolve_conflicts(targets, events)
        travelled = {bot.id: targets[bot.id] != bot.pos for bot in self.bots}
        self._apply_movement(intents, targets)
        delivered_before = self.metrics.delivered
        charged = self._apply_actions(intents, events)
        self._apply_energy(intents, travelled, charged, events)
        self._spawn_wave()

        self.metrics.ticks = self.tick
        self.metrics.bot_ticks += len(self.bots)
        reward = float(self.metrics.delivered - delivered_before)
        self._check_termination()
        return StepResult(
            observation=self.observe(),
            events=tuple(events),
            reward=reward,
            done=self.done,
            truncated=self.truncated,
        )

    def _normalise(self, actions) -> dict[int, Action]:
        """Coerce whatever the algorithm returned into a clean action per bot."""
        raw: dict[int, Action] = {}
        if isinstance(actions, Mapping):
            items = actions.items()
        else:
            items = enumerate(actions)
        for key, value in items:
            try:
                bot_id = int(key)
                raw[bot_id] = Action(int(value))
            except (TypeError, ValueError):
                continue
        return {
            bot.id: (Action.WAIT if bot.stranded else raw.get(bot.id, Action.WAIT))
            for bot in self.bots
        }

    def _intended_targets(
        self, intents: Mapping[int, Action], events: list[Event]
    ) -> dict[int, Coord]:
        """Where each bot wants to end up, after rejecting walls and edges."""
        rows, cols = self.layout.terrain.shape
        targets: dict[int, Coord] = {}
        for bot in self.bots:
            action = intents[bot.id]
            delta = DELTAS.get(action)
            if delta is None:
                targets[bot.id] = bot.pos
                continue
            target = (bot.pos[0] + delta[0], bot.pos[1] + delta[1])
            blocked = not (0 <= target[0] < rows and 0 <= target[1] < cols)
            if not blocked and self.layout.terrain[target] == Cell.WALL:
                blocked = True
            if blocked:
                self.metrics.bumps += 1
                events.append(
                    Event(self.tick, EventKind.BLOCKED, bot=bot.id, at=bot.pos,
                          detail="walked into a wall")
                )
                targets[bot.id] = bot.pos
            else:
                targets[bot.id] = target
        return targets

    def _resolve_conflicts(self, targets: dict[int, Coord], events: list[Event]) -> None:
        """Make the move set physically legal, deterministically and fairly.

        Two rules, applied until nothing changes:

        * **Swap** - two bots trying to trade cells both stay put. Without this
          they would tunnel through each other.
        * **Vertex** - one bot per cell. A bot already standing on the contested
          cell wins, since it is not the one moving. Otherwise the bot that has
          been blocked longest wins, and only then does the lower id break the
          tie. Losers fall back to their own cell, which can contest *that* cell,
          hence the loop.

        Priority by stall time is what keeps the arbitration starvation-free.
        Under a pure lowest-id rule a bot oscillating between two cells won every
        contest forever and its neighbour sat blocked until its battery went flat
        — the fleet lost bots to an accident of numbering rather than to anything
        the algorithm did.
        """
        positions = {bot.id: bot.pos for bot in self.bots}
        stalls = {bot.id: bot.stall for bot in self.bots}
        for _ in range(len(self.bots) + 1):
            changed = False

            for a, b in combinations(positions, 2):
                if targets[a] == positions[b] and targets[b] == positions[a]:
                    if targets[a] != positions[a] or targets[b] != positions[b]:
                        for bot_id in (a, b):
                            if targets[bot_id] != positions[bot_id]:
                                targets[bot_id] = positions[bot_id]
                                self.metrics.conflicts += 1
                                events.append(
                                    Event(self.tick, EventKind.REJECTED, bot=bot_id,
                                          at=positions[bot_id], detail="head-on swap")
                                )
                        changed = True

            claims: dict[Coord, list[int]] = defaultdict(list)
            for bot_id, target in targets.items():
                claims[target].append(bot_id)
            for cell, contenders in claims.items():
                if len(contenders) < 2:
                    continue
                standing = [i for i in contenders if positions[i] == cell]
                winner = (
                    standing[0]
                    if standing
                    else min(contenders, key=lambda i: (-stalls[i], i))
                )
                for bot_id in contenders:
                    if bot_id == winner or targets[bot_id] == positions[bot_id]:
                        continue
                    targets[bot_id] = positions[bot_id]
                    self.metrics.conflicts += 1
                    events.append(
                        Event(self.tick, EventKind.YIELDED, bot=bot_id, at=positions[bot_id],
                              detail=f"gave way at {cell[0]},{cell[1]}")
                    )
                    changed = True

            if not changed:
                return

    def _apply_movement(
        self, intents: Mapping[int, Action], targets: Mapping[int, Coord]
    ) -> None:
        """Commit resolved positions, track facing, and age the stall counters.

        ``stall`` counts consecutive ticks a bot tried to move and could not. It
        feeds the next tick's conflict priority, so whoever has been waiting
        longest gets the cell.
        """
        for bot in self.bots:
            action = intents[bot.id]
            if action in MOVES:
                bot.heading = action
            moved = targets[bot.id] != bot.pos
            if moved:
                bot.stall = 0
            elif action in MOVES:
                bot.stall += 1
            bot.pos = targets[bot.id]

    def _apply_actions(
        self,
        intents: Mapping[int, Action],
        events: list[Event],
    ) -> set[int]:
        """Run pick, drop and charge against the bot's post-move cell.

        Returns the bots that actually took on charge, which is what
        :meth:`_apply_energy` bills at zero.
        """
        charged: set[int] = set()
        for bot in self.bots:
            action = intents[bot.id]
            terrain = self.layout.terrain[bot.pos]

            if action == Action.PICK:
                if bot.carrying is not None:
                    events.append(Event(self.tick, EventKind.REJECTED, bot=bot.id, at=bot.pos,
                                        detail="already loaded"))
                elif terrain != Cell.PICKUP:
                    events.append(Event(self.tick, EventKind.REJECTED, bot=bot.id, at=bot.pos,
                                        detail="no pickup station here"))
                else:
                    package = self._waiting_at(bot.pos)
                    if package is None:
                        events.append(Event(self.tick, EventKind.REJECTED, bot=bot.id,
                                            at=bot.pos, detail="station empty"))
                    else:
                        package.picked_tick = self.tick
                        package.carrier = bot.id
                        bot.carrying = package.id
                        events.append(Event(self.tick, EventKind.PICKED, bot=bot.id,
                                            package=package.id, at=bot.pos))

            elif action == Action.DROP:
                if bot.carrying is None:
                    events.append(Event(self.tick, EventKind.REJECTED, bot=bot.id, at=bot.pos,
                                        detail="nothing to drop"))
                elif terrain != Cell.DROPOFF:
                    events.append(Event(self.tick, EventKind.REJECTED, bot=bot.id, at=bot.pos,
                                        detail="no dropoff bay here"))
                else:
                    package = self._by_id[bot.carrying]
                    package.delivered_tick = self.tick
                    package.dropoff = bot.pos
                    package.carrier = None
                    bot.carrying = None
                    bot.delivered += 1
                    self.metrics.delivered += 1
                    self.metrics.delivery_latency_sum += self.tick - package.spawn_tick
                    events.append(Event(self.tick, EventKind.DELIVERED, bot=bot.id,
                                        package=package.id, at=bot.pos))

            elif action == Action.CHARGE and terrain == Cell.CHARGER:
                gain = min(bot.capacity, bot.battery + self.spec.charge_rate) - bot.battery
                if gain <= 0.0:
                    # Already full, so this is not charging — it is standing
                    # still, and it is billed as standing still. Exempting every
                    # CHARGE on a pad was a hole in the energy model: a bot could
                    # sit on one issuing CHARGE forever at zero cost, which made
                    # `idle_cost` escapable and `energy_per_delivery` — the number
                    # controllers are compared on — gameable.
                    continue
                bot.battery += gain
                charged.add(bot.id)
                self.metrics.charge_ticks += 1
                # One decimal, because a topped-up bot reclaiming the `idle_cost`
                # it just spent is a real gain of a fraction of a unit, and %.0f
                # printed every one of those as "+0".
                events.append(Event(self.tick, EventKind.CHARGED, bot=bot.id, at=bot.pos,
                                    detail=f"+{gain:.1f}"))

        return charged

    def _apply_energy(
        self,
        intents: Mapping[int, Action],
        travelled: Mapping[int, bool],
        charged: AbstractSet[int],
        events: list[Event],
    ) -> None:
        """Bill every bot for the tick and strand anyone who hit empty.

        Energy tracks distance actually covered, so a move that got blocked costs
        only ``idle_cost`` — the bot braked, it did not traverse a cell. Billing
        the full ``move_cost`` for a rejected move turned any traffic jam into a
        fleet-wide death spiral, which drowned out the differences between
        controllers. A wasted move still costs the scarcer resource: the tick.

        ``charged`` is the set of bots that gained battery this tick; only those
        ride free. See :meth:`_apply_actions` for why a no-op CHARGE does not.
        """
        for bot in self.bots:
            if bot.stranded:
                continue
            action = intents[bot.id]
            if action in MOVES and travelled[bot.id]:
                cost = self.spec.move_cost
                if bot.carrying is not None:
                    cost += self.spec.carry_surcharge
            elif bot.id in charged:
                cost = 0.0
            else:
                cost = self.spec.idle_cost

            if action in (Action.WAIT, Action.CHARGE):
                self.metrics.idle_ticks += 1

            bot.battery -= cost
            bot.energy_used += cost
            self.metrics.energy_used += cost

            if bot.battery <= 0.0:
                bot.battery = 0.0
                bot.stranded = True
                self.metrics.stranded += 1
                events.append(Event(self.tick, EventKind.STRANDED, bot=bot.id, at=bot.pos,
                                    detail="battery flat"))
                if bot.carrying is not None:
                    package = self._by_id[bot.carrying]
                    package.lost = True
                    package.carrier = None
                    bot.carrying = None
                    self.metrics.lost += 1
                    events.append(Event(self.tick, EventKind.LOST, bot=bot.id,
                                        package=package.id, at=bot.pos,
                                        detail="dropped by stranded bot"))

    def _spawn_wave(self) -> None:
        """Trickle in new work when ``spawn_rate`` asks for it."""
        rate = self.spec.spawn_rate
        if rate <= 0.0:
            return
        count = int(rate) + (1 if self.rng.random() < (rate - int(rate)) else 0)
        for _ in range(count):
            self._spawn_package()

    def _check_termination(self) -> None:
        """An episode ends on a delivered queue, on the clock, or on a dead fleet.

        ``truncated`` follows the reinforcement-learning convention (time limit vs
        genuine terminal state). :attr:`outcome` is the one to read for a verdict,
        because a self-stranded fleet is a terminal state too and scoring it the
        same as a cleared queue would be badly wrong.

        Two orderings here are load-bearing.

        The clean win is tested *first*. Checking the clock first meant a fleet
        that delivered the last package on the final tick was reported
        :attr:`Outcome.TIMEOUT` — the run succeeded and the scoreboard called it a
        failure.

        And an empty queue is not a win by itself. :attr:`Package.done` covers a
        package a stranded bot dropped, so ``all(p.done)`` was satisfied by
        destroying the workload: a live fleet that delivered nothing and lost one
        package reported :attr:`Outcome.CLEARED`. A clean ending needs deliveries
        and no losses; an empty queue reached any other way is a stall.

        ``spawned > 0`` guards the vacuous case. With no packages at all,
        ``all()`` over an empty queue is true, so an empty workload used to report
        a clean win on tick one having delivered nothing.
        """
        outstanding = any(not p.done for p in self.packages)
        drained = self.spec.spawn_rate <= 0.0 and not outstanding
        if drained and self.metrics.spawned > 0 and self.metrics.lost == 0:
            self.done = True
            self.outcome = Outcome.CLEARED
            return
        if self.tick >= self.spec.max_ticks:
            self.done = True
            self.truncated = True
            self.outcome = Outcome.TIMEOUT
            return
        # `all()` over no bots is true, so the empty fleet lands here too, which
        # is right: nothing can move the work, which is what stalled means.
        if all(bot.stranded for bot in self.bots) or drained:
            self.done = True
            self.outcome = Outcome.STALLED

    # -- convenience ----------------------------------------------------------

    @property
    def pending(self) -> int:
        """Packages still on the floor waiting for a carrier."""
        return sum(1 for p in self.packages if p.waiting)

    @property
    def in_transit(self) -> int:
        """Packages currently on a bot."""
        return sum(1 for p in self.packages if p.carrier is not None)

    def snapshot(self, include_grid: bool = True) -> dict:
        """JSON-ready state for the transport layer.

        ``include_grid`` composites bots over terrain into one integer matrix.
        It is the whole floor every time, so a caller streaming ticks to a client
        that already holds the static terrain should leave it out.
        """
        payload = {
            "tick": self.tick,
            "done": self.done,
            "truncated": self.truncated,
            "outcome": str(self.outcome),
            "max_ticks": self.spec.max_ticks,
            "bots": [bot.view().as_dict() for bot in self.bots],
            "packages": [p.view().as_dict() for p in self.packages if not p.done],
            "pending": self.pending,
            "in_transit": self.in_transit,
            "metrics": self.metrics.as_dict(),
        }
        if include_grid:
            payload["grid"] = self.grid().tolist()
        return payload
