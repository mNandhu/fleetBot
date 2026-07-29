"""Uniform random controller. The floor every other algorithm has to clear.

A pure random walk delivers almost nothing, which makes it a useless floor: it
never picks a package up even when standing on one, so the deliver counter stays
at zero and the comparison says nothing. So this one keeps the reflexes and
randomises only the *navigation*: it picks and drops when it happens to be in
the right place. Whatever an algorithm gains over this number is what its
routing is actually worth.

The RNG is seeded from the episode seed, so a replay of the same seed produces
the same run. Without that the benchmark's mean and spread would be measuring
the RNG instead of the algorithm.
"""

from __future__ import annotations

import numpy as np

from ..core.types import MOVES, Action, Cell, EpisodeContext, Observation
from .base import Algorithm, Param, register


@register
class RandomWalk(Algorithm):
    """Random movement with pick/drop reflexes."""

    key = "random"
    label = "Random walk"
    description = (
        "Wanders uniformly at random, but picks up and drops off when it stumbles "
        "onto the right station. The floor every other controller has to beat."
    )
    params = (
        Param(
            name="charge_when_low",
            label="Charge when low",
            default=True,
            kind="bool",
            help="Top up when the walk happens to end on a charger below half battery.",
        ),
    )

    def reset(self, ctx: EpisodeContext) -> None:
        super().reset(ctx)
        self._terrain = ctx.terrain
        # Seeded per episode: the benchmark's spread must come from the layout,
        # not from an RNG that drifts between runs.
        self._rng = np.random.default_rng(ctx.seed)

    def act(self, obs: Observation):
        charge_when_low = bool(self.config["charge_when_low"])
        actions: dict[int, Action] = {}

        for bot in obs.bots:
            if bot.stranded:
                actions[bot.id] = Action.WAIT
                continue

            here = self._terrain[bot.pos]
            loaded = bot.carrying is not None

            if loaded and here == Cell.DROPOFF:
                actions[bot.id] = Action.DROP
            elif not loaded and here == Cell.PICKUP and obs.pending_at(bot.pos) > 0:
                actions[bot.id] = Action.PICK
            elif charge_when_low and here == Cell.CHARGER and bot.charge < 0.5:
                actions[bot.id] = Action.CHARGE
            else:
                actions[bot.id] = MOVES[int(self._rng.integers(len(MOVES)))]

        return actions
