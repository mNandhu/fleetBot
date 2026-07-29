"""Tabular Q-learning. Proves the learning hooks work without a GPU in sight.

The whole problem here is the state space. The raw grid of a small layout is
already 10^40-ish joint states, so a table over it would never see the same cell
twice. Instead each bot is encoded independently into six small discrete
features and shares one table: the fleet learns a *per-bot reflex policy*, not a
joint plan. That is a real ceiling - the encoding cannot represent "the other bot
is already going there" - so this will not beat the auction and is not meant to.
What it demonstrates is that a learner plugged into :meth:`Algorithm.observe`
converges on something sane and stays stable.

The features deliberately hand the agent the *shape* of the problem (which way
is downhill toward its objective, how far, what it is standing on) and make it
learn the *reflexes* (descend the field, pick here, drop there, go charge). A
raw sensor encoding would need orders of magnitude more episodes to rediscover
the BFS the rule-based controllers get for free, and the point of this module is
the learning loop, not a from-scratch navigation result.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..core.nav import UNREACHABLE, flood, step_toward
from ..core.types import (
    DELTAS,
    Action,
    BotView,
    Cell,
    Coord,
    EpisodeContext,
    EventKind,
    Observation,
    StepResult,
)
from .base import Algorithm, Param, register

State = tuple[int, int, int, int, int, int]

#: loaded, battery bucket, objective direction, objective distance, cell type,
#: peer in the way -- then the action axis. 10240 entries, small enough that a
#: few dozen episodes visit the reachable slice many times over.
SHAPE: tuple[int, ...] = (2, 4, 5, 4, 4, 2, len(Action))

#: Movement action -> direction bucket. 0 means "no useful direction".
_DIRECTION: Mapping[Action, int] = {
    Action.NORTH: 1,
    Action.SOUTH: 2,
    Action.EAST: 3,
    Action.WEST: 4,
}

_REWARDS: Mapping[EventKind, float] = {
    # The only thing the score counts, so it has to dominate every other term.
    EventKind.DELIVERED: 20.0,
    # Subgoal credit: without it, delivery is too many steps away to ever be
    # discovered by chance. Smaller than a delivery so carrying a package around
    # forever never looks as good as putting it down.
    EventKind.PICKED: 5.0,
    # Walked into a wall, or a pick/drop that was not valid here: a wasted tick
    # that still burned battery.
    EventKind.BLOCKED: -1.0,
    EventKind.REJECTED: -1.0,
    # Lost a contested cell. Softer than a wall bump because the bot was at
    # least trying to go somewhere useful, but it still has to learn to spread out.
    EventKind.YIELDED: -0.5,
    # Terminal for that bot: it is gone for the rest of the episode, it becomes an
    # obstacle for everyone else, and anything it carried is lost.
    EventKind.STRANDED: -30.0,
}

#: Charged per tick to every live bot, so dithering costs something and the
#: agent prefers the shortest route to a reward rather than any route.
_TICK_COST = 0.05


@register
class QLearning(Algorithm):
    """Epsilon-greedy tabular Q-learning over a per-bot feature encoding."""

    key = "qlearning"
    label = "Q-learning (tabular)"
    description = (
        "Learns a shared per-bot reflex policy from a small discrete encoding of "
        "each bot's situation. The table persists across episodes and epsilon "
        "decays, so training curves actually move."
    )
    trainable = True
    params = (
        Param(
            name="alpha",
            label="Learning rate",
            default=0.1,
            minimum=0.001,
            maximum=1.0,
            step=0.005,
            help="How hard each transition pulls the table toward its new estimate.",
        ),
        Param(
            name="gamma",
            label="Discount",
            default=0.95,
            minimum=0.5,
            maximum=0.999,
            step=0.005,
            help="Weight on future reward. High, because a delivery is many ticks away.",
        ),
        Param(
            name="epsilon",
            label="Exploration",
            default=0.25,
            minimum=0.0,
            maximum=1.0,
            step=0.01,
            help="Starting chance of a random action per bot per tick.",
        ),
        Param(
            name="epsilon_min",
            label="Minimum exploration",
            default=0.02,
            minimum=0.0,
            maximum=0.5,
            step=0.01,
            help="Exploration floor, kept above zero so the policy never fully freezes.",
        ),
        Param(
            name="epsilon_decay",
            label="Exploration decay",
            default=0.98,
            minimum=0.8,
            maximum=1.0,
            step=0.005,
            help="Multiplier applied to exploration at the end of every episode.",
        ),
    )

    def __init__(self, **overrides) -> None:
        super().__init__(**overrides)
        # Allocated on the first reset and kept from then on: the table *is* the
        # learned artefact, and resetting it per episode would be the whole bug.
        self._q: np.ndarray | None = None
        self._epsilon = float(self.config["epsilon"])
        self._memory: dict[int, tuple[State, int]] = {}

    # -- lifecycle ------------------------------------------------------------

    def reset(self, ctx: EpisodeContext) -> None:
        super().reset(ctx)
        if self._q is None:
            self._q = np.zeros(SHAPE, dtype=np.float32)
        self._memory = {}
        self._terrain = ctx.terrain
        self._chargers = ctx.chargers
        self._dropoffs = ctx.dropoffs
        self._blocked: frozenset[Coord] = frozenset()
        self._rebuild_fields()
        self._rng = np.random.default_rng(ctx.seed)

    def end_episode(self, final: Observation, metrics: Mapping[str, object]) -> None:
        floor = float(self.config["epsilon_min"])
        self._epsilon = max(floor, self._epsilon * float(self.config["epsilon_decay"]))

    @property
    def epsilon(self) -> float:
        """Current exploration rate, so a training UI can plot the schedule."""
        return self._epsilon

    # -- distance fields ------------------------------------------------------

    def _rebuild_fields(self) -> None:
        self._charger_field = flood(self._terrain, self._chargers, self._blocked)
        self._dropoff_field = flood(self._terrain, self._dropoffs, self._blocked)

    def _refresh_static(self, obs: Observation) -> None:
        blocked = frozenset(bot.pos for bot in obs.bots if bot.stranded)
        if blocked == self._blocked:
            return
        self._blocked = blocked
        self._rebuild_fields()

    # -- encoding -------------------------------------------------------------

    def _encode(self, obs: Observation) -> dict[int, State]:
        """Index every bot into the table.

        A pure function of the observation, which matters: ``observe`` re-encodes
        the *next* observation and the update is only valid if both sides use the
        same mapping. Costs one BFS per call, which is noise next to the rest of
        the tick.
        """
        self._refresh_static(obs)
        live = {p.origin for p in obs.packages if p.waiting}
        pickup_field = flood(self._terrain, live, self._blocked) if live else None
        occupied = obs.occupied()

        states: dict[int, State] = {}
        for bot in obs.bots:
            peers = {cell: i for cell, i in occupied.items() if i != bot.id}
            loaded = 1 if bot.carrying is not None else 0
            battery = _battery_bucket(bot.charge)

            # Objective is derived, not learned: on a critical battery the bot has
            # to reach a charger, loaded it has to reach a dropoff, otherwise it
            # fetches. Keying off the battery bucket keeps the encoding stateless.
            if battery == 0:
                field = self._charger_field
            elif loaded:
                field = self._dropoff_field
            else:
                field = pickup_field if pickup_field is not None else self._charger_field

            # Traffic deliberately does not steer the direction feature: peers are
            # hard obstacles to `step_toward`, so passing them in would collapse a
            # blocked bot to "no direction" and hide which way it wanted to go. The
            # crowded flag below carries that fact as its own feature instead.
            step = step_toward(field, bot.pos, None, bot.heading)
            direction = _DIRECTION.get(step, 0)
            distance = _distance_bucket(int(field[bot.pos]))
            cell = _cell_bucket(self._terrain[bot.pos], obs, bot)

            delta = DELTAS.get(step)
            ahead = (
                (bot.pos[0] + delta[0], bot.pos[1] + delta[1])
                if delta is not None
                else None
            )
            crowded = 1 if ahead is not None and ahead in peers else 0

            states[bot.id] = (loaded, battery, direction, distance, cell, crowded)
        return states

    # -- policy ---------------------------------------------------------------

    def act(self, obs: Observation):
        assert self._q is not None, "reset() must run before act()"
        states = self._encode(obs)
        actions: dict[int, Action] = {}
        self._memory = {}

        for bot in obs.bots:
            if bot.stranded:
                # The world forces WAIT on a stranded bot, so there is nothing to
                # credit: leaving it out of memory keeps the table honest.
                actions[bot.id] = Action.WAIT
                continue

            state = states[bot.id]
            if self._rng.random() < self._epsilon:
                choice = int(self._rng.integers(len(Action)))
            else:
                row = self._q[state]
                best = np.flatnonzero(row == row.max())
                # Random tie-break, not argmax: an untouched row is all zeros and
                # argmax would return WAIT, so a fresh table would sit still and
                # never generate the reward it needs to learn from.
                choice = int(best[self._rng.integers(best.size)])

            actions[bot.id] = Action(choice)
            self._memory[bot.id] = (state, choice)

        return actions

    def observe(
        self, prev: Observation, actions: Mapping[int, Action], result: StepResult
    ) -> None:
        assert self._q is not None
        if not self._memory:
            return

        alpha = float(self.config["alpha"])
        gamma = float(self.config["gamma"])
        rewards = self._credit(result)
        next_states = self._encode(result.observation)
        # Truncation is a clock artefact, not an end state, so the bootstrap stays.
        finished = result.done and not result.truncated

        for bot_id, (state, action) in self._memory.items():
            reward = rewards.get(bot_id, 0.0) - _TICK_COST
            absorbing = finished or result.observation.bot(bot_id).stranded
            target = reward
            if not absorbing:
                target += gamma * float(self._q[next_states[bot_id]].max())
            index = state + (action,)
            self._q[index] += alpha * (target - self._q[index])

        self._memory = {}

    @staticmethod
    def _credit(result: StepResult) -> dict[int, float]:
        """Sum each event's reward onto the bot named in it.

        Attribution matters more than the numbers: a shared reward would teach
        every bot that someone else's delivery justified whatever it did.
        """
        rewards: dict[int, float] = {}
        for event in result.events:
            if event.bot is None:
                continue
            value = _REWARDS.get(event.kind)
            if value is None:
                continue
            rewards[event.bot] = rewards.get(event.bot, 0.0) + value
        return rewards

    # -- persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        """Write the table and the exploration rate, so training can resume."""
        if self._q is None:
            raise RuntimeError("nothing to save: reset() has never run")
        np.savez_compressed(path, q=self._q, epsilon=self._epsilon)

    def load(self, path: str) -> None:
        with np.load(path) as data:
            table = data["q"]
            epsilon = float(data["epsilon"])
        if table.shape != SHAPE:
            raise ValueError(
                f"Q table in {path!r} has shape {table.shape}, but this encoding "
                f"needs {SHAPE}; it was saved by a different feature set"
            )
        self._q = table.astype(np.float32, copy=False)
        self._epsilon = epsilon


def _battery_bucket(charge: float) -> int:
    """critical / low / ok / full. Critical is the band where a detour strands you."""
    if charge < 0.15:
        return 0
    if charge < 0.40:
        return 1
    if charge < 0.85:
        return 2
    return 3


def _distance_bucket(steps: int) -> int:
    """on it / near / mid / far. Unreachable reads as far: same policy either way."""
    if steps == 0:
        return 0
    if steps < 0:
        return 3
    if steps <= 3:
        return 1
    if steps <= 9:
        return 2
    return 3


def _cell_bucket(terrain: int, obs: Observation, bot: BotView) -> int:
    """What the bot is standing on, as far as its options go.

    An empty pickup station is indistinguishable from plain floor here, because
    it is: PICK on it would just be rejected.
    """
    if terrain == Cell.PICKUP and obs.pending_at(bot.pos) > 0:
        return 1
    if terrain == Cell.DROPOFF:
        return 2
    if terrain == Cell.CHARGER:
        return 3
    return 0
