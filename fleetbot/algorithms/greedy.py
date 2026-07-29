"""Greedy nearest-task controller. The honest baseline.

Each bot independently chases the closest useful cell. There is no negotiation
over *which* bot takes *which* package, and that is the point: on a layout where
several bots share a doorway they pile onto the same station and the conflict
counter climbs. That number is what a coordinated algorithm has to beat.

The one thing this controller is not naive about is range, because a flat battery
is unrecoverable — a stranded bot becomes a permanent obstacle and drops its
load. Charging is therefore handled with an explicit claim per pad rather than
"walk to whichever charger is nearest right now":

* Homing on the nearest *unoccupied* pad flapped. A peer landing on the target
  pad rewrote the goal mid-approach, so a bot three steps from salvation turned
  around, walked nine steps toward another pad, and died en route.
* So a bot claims one pad when it decides to charge and keeps it until topped up.
* A bot parked on a pad another bot has claimed gets out of the way, even if that
  costs it the last few percent of its own charge. Someone else's survival beats
  your top-up.

Cost model: one multi-source BFS per tick gives every bot its distance to the
nearest station that actually has work. The dropoff field and the per-pad charger
fields are static, so they are computed once and reused.
"""

from __future__ import annotations

import numpy as np

from ..core.nav import UNREACHABLE, distance_to, flood, reachable, step_to_free, step_toward
from ..core.types import Action, Cell, Coord, EpisodeContext, Observation
from .base import Algorithm, Param, register


@register
class Greedy(Algorithm):
    """Nearest-task-first with a committed charging plan."""

    key = "greedy"
    label = "Greedy nearest-task"
    description = (
        "Every bot heads for the closest station with work and claims a charging "
        "pad before its range runs out. No task coordination, so bots crowd the "
        "same aisle and fight for the same package."
    )
    params = (
        Param(
            name="reserve_steps",
            label="Battery reserve",
            default=6,
            kind="integer",
            minimum=0,
            maximum=40,
            step=1,
            help="Extra steps of charge kept in hand on top of the trip to a pad.",
        ),
        Param(
            name="top_up",
            label="Top up to",
            default=0.9,
            minimum=0.2,
            maximum=1.0,
            step=0.05,
            help="Keep charging until the battery reaches this fraction.",
        ),
        Param(
            name="park_when_idle",
            label="Park when idle",
            default=True,
            kind="bool",
            help="With no work available, wait on a pad instead of standing still.",
        ),
        Param(
            name="patience",
            label="Stall patience",
            default=2,
            kind="integer",
            minimum=0,
            maximum=15,
            step=1,
            help="Ticks stuck behind another bot before taking a detour step.",
        ),
    )

    def reset(self, ctx: EpisodeContext) -> None:
        super().reset(ctx)
        self._terrain = ctx.terrain
        self._chargers = ctx.chargers
        self._dropoffs = ctx.dropoffs
        self._blocked: frozenset[Coord] = frozenset()
        self._charger_field = self._static_field(ctx.chargers)
        self._dropoff_field = self._static_field(ctx.dropoffs)
        self._pad_fields: dict[Coord, np.ndarray] = {}
        #: bot id -> the pad it has committed to. Presence means "I am charging".
        self._claims: dict[int, Coord] = {}
        # Ticks each bot has spent not moving while it wanted to, which drives the
        # detour that breaks a standoff on a layout with no way around.
        self._stalled: dict[int, int] = {}
        self._last_pos: dict[int, Coord] = {}
        #: bot id -> the goal it is currently detouring toward, so a committed
        #: detour is not abandoned the moment the bot manages one step.
        self._detouring: dict[int, tuple] = {}

    def _static_field(self, sources) -> np.ndarray:
        return flood(self._terrain, sources, self._blocked)

    def _refresh_static(self, obs: Observation) -> None:
        """Stranded bots are permanent walls. Rebuild cached fields when one appears."""
        blocked = frozenset(bot.pos for bot in obs.bots if bot.stranded)
        if blocked == self._blocked:
            return
        self._blocked = blocked
        self._charger_field = self._static_field(self._chargers)
        self._dropoff_field = self._static_field(self._dropoffs)
        self._pad_fields.clear()

    def _pad_field(self, pad: Coord) -> np.ndarray:
        """Distance field toward one specific pad, computed once per layout."""
        field = self._pad_fields.get(pad)
        if field is None:
            field = distance_to(self._terrain, pad, self._blocked)
            self._pad_fields[pad] = field
        return field

    def _assign_pad(self, bot, taken: set[Coord]) -> Coord | None:
        """Nearest pad no other charging bot has claimed."""
        best: tuple[int, Coord] | None = None
        for pad in self._chargers:
            if pad in taken:
                continue
            steps = int(self._pad_field(pad)[bot.pos])
            if steps == UNREACHABLE:
                continue
            if best is None or steps < best[0]:
                best = (steps, pad)
        if best is not None:
            return best[1]
        # Every pad is claimed; queue for the nearest one anyway.
        reachable_pads = [
            (int(self._pad_field(pad)[bot.pos]), pad)
            for pad in self._chargers
            if int(self._pad_field(pad)[bot.pos]) != UNREACHABLE
        ]
        return min(reachable_pads)[1] if reachable_pads else None

    def _route(
        self,
        sources,
        base_field: np.ndarray,
        bot,
        peers: dict[Coord, int],
        wedged: bool,
    ) -> Action:
        """Step toward ``sources``, committing to a detour once properly stuck.

        Normally follow ``base_field``, which treats peers as obstacles and waits
        when one blocks the only improving move. That is right for a brief pass: the
        world's stall-priority arbitration guarantees a queue drains, and waiting
        costs ``idle_cost`` instead of a full move.

        After ``patience`` ticks of not moving, re-run the BFS with the peers
        themselves as walls and follow that instead — a real detour around the
        blockage rather than a guess.

        The commitment is the whole trick, and it took three tries to get right.
        Pushing into the occupied cell livelocked. A blind one-step sidestep pulled
        bots out of legitimate queues and throughput collapsed. Recomputing the
        detour but dropping it as soon as the bot moved was the subtlest failure:
        stepping aside reset the stall counter, the base field immediately pointed
        back at the blockage, and the bot flip-flopped between the two routes at a
        full move per tick until its battery died. So the detour latches per goal
        and is held until the bot arrives or the goal changes.
        """
        key = tuple(sorted(sources))
        if wedged or self._detouring.get(bot.id) == key:
            avoid = self._blocked | frozenset(peers)
            detour_field = flood(self._terrain, sources, avoid)
            if reachable(detour_field, bot.pos):
                self._detouring[bot.id] = key
                return step_toward(detour_field, bot.pos, peers, bot.heading)
        self._detouring.pop(bot.id, None)
        return step_toward(base_field, bot.pos, peers, bot.heading)

    def act(self, obs: Observation):
        self._refresh_static(obs)

        # One BFS from every station holding a waiting package.
        live_pickups = {p.origin for p in obs.packages if p.waiting}
        pickup_field = (
            flood(self._terrain, live_pickups, self._blocked) if live_pickups else None
        )

        occupied = {bot.pos: bot.id for bot in obs.bots}
        step_cost = obs.spec.move_cost
        reserve = int(self.config["reserve_steps"])
        top_up = float(self.config["top_up"])
        park = bool(self.config["park_when_idle"])
        patience = int(self.config["patience"])

        # Pass one: decide who is charging, and give each of them an exclusive pad.
        # Assignment has to settle before anyone acts, because a parked bot's move
        # depends on whether its pad has been claimed out from under it.
        for bot in obs.bots:
            if bot.stranded:
                self._claims.pop(bot.id, None)
                continue
            if bot.id in self._claims:
                if bot.charge >= top_up:
                    self._claims.pop(bot.id)
                continue
            burn = step_cost + (obs.spec.carry_surcharge if bot.carrying is not None else 0.0)
            home = int(self._charger_field[bot.pos])
            if home != UNREACHABLE and bot.battery <= (home + reserve) * burn:
                pad = self._assign_pad(bot, set(self._claims.values()))
                if pad is not None:
                    self._claims[bot.id] = pad

        claimed = set(self._claims.values())

        actions: dict[int, Action] = {}
        for bot in obs.bots:
            if bot.stranded:
                actions[bot.id] = Action.WAIT
                continue

            if self._last_pos.get(bot.id) == bot.pos:
                self._stalled[bot.id] = self._stalled.get(bot.id, 0) + 1
            else:
                self._stalled[bot.id] = 0
            self._last_pos[bot.id] = bot.pos
            wedged = self._stalled[bot.id] >= patience

            here = self._terrain[bot.pos]
            peers = {cell: i for cell, i in occupied.items() if i != bot.id}

            pad = self._claims.get(bot.id)
            if pad is not None:
                pad_field = self._pad_field(pad)
                if bot.pos == pad:
                    actions[bot.id] = Action.CHARGE
                else:
                    # Standing on our own pad's doorstep is queueing, not being
                    # stuck: the holder leaves as soon as it is topped up, so wait
                    # rather than pay a move to go around.
                    queueing = int(pad_field[bot.pos]) <= 1
                    actions[bot.id] = self._route(
                        (pad,), pad_field, bot, peers, wedged and not queueing
                    )
                continue

            if bot.carrying is not None:
                if here == Cell.DROPOFF:
                    actions[bot.id] = Action.DROP
                else:
                    actions[bot.id] = self._route(
                        self._dropoffs, self._dropoff_field, bot, peers, wedged
                    )
                continue

            if pickup_field is not None and reachable(pickup_field, bot.pos):
                if here == Cell.PICKUP and obs.pending_at(bot.pos) > 0:
                    actions[bot.id] = Action.PICK
                else:
                    actions[bot.id] = self._route(
                        live_pickups, pickup_field, bot, peers, wedged
                    )
                continue

            # Nothing to fetch. Wait on a pad so the next wave starts full, but get
            # off one somebody has claimed: they need it to survive, we do not.
            if park and self._chargers:
                if here == Cell.CHARGER:
                    if bot.pos in claimed:
                        actions[bot.id] = step_to_free(
                            self._terrain, bot.pos, peers, bot.heading
                        )
                    elif bot.charge < top_up:
                        actions[bot.id] = Action.CHARGE
                    else:
                        actions[bot.id] = Action.WAIT
                else:
                    free = self._assign_pad(bot, claimed)
                    actions[bot.id] = (
                        self._route((free,), self._pad_field(free), bot, peers, wedged)
                        if free is not None
                        else Action.WAIT
                    )
            else:
                actions[bot.id] = Action.WAIT

        self._clear_stations(obs, occupied, actions)
        return actions

    def _clear_stations(self, obs: Observation, occupied, actions) -> None:
        """Move any bot that is idling on a pickup station or dropoff bay.

        Stations are workspaces, not parking. A bot that has just delivered and has
        no onward move sits on the bay while every carrier queues for it, and on a
        layout with one drop that is a fleet-wide deadlock rather than a slowdown.
        Chargers are exempt: resting on a pad is the point, and the claim rules
        already move a bot off one somebody needs.
        """
        for bot in obs.bots:
            if bot.stranded or actions.get(bot.id) != Action.WAIT:
                continue
            if self._terrain[bot.pos] not in (Cell.PICKUP, Cell.DROPOFF):
                continue
            peers = {cell: i for cell, i in occupied.items() if i != bot.id}
            actions[bot.id] = step_to_free(self._terrain, bot.pos, peers, bot.heading)
