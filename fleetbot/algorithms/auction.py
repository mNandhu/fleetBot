"""Cost-auction controller. One task per bot, chosen globally, moved cooperatively.

Greedy's failure mode is duplication: every bot independently picks the nearest
station with work, so bots that start near each other chase the same package down
the same aisle and the fleet spends its energy giving way. This controller runs a
single global assignment per tick instead, so two bots are never sent to the same
target. Chargers go through the same auction as packages, which matters more than
it sounds: a layout with two pads and two flat bots kills one of them if both
head for the same pad.

Assignment alone is not enough. An independently routed bot that finds a peer on
its next cell either shoves it (and loses the tick to the world's conflict
resolver) or stops dead, and in a one-wide corridor a head-on pair does that
forever. So movement is planned too: bots claim cells in priority order, in one
pass, and never claim a cell that is taken or that nobody has agreed to vacate.
A bot may follow a peer out of the cell it is leaving, so a queue drains in a
single tick rather than one bot per tick. That is why this controller reports
near-zero conflicts while covering more ground than greedy.

Cost model: distance fields are computed *from the tasks*, not from the bots. A
layout has a handful of pickup, dropoff and charger cells and they never move, so
one BFS per station answers every bot's cost with an array lookup and the whole
set caches for the episode. It is rebuilt only when a bot strands, because a
stranded bot is a permanent obstacle.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..core.nav import UNREACHABLE, flood, reachable
from ..core.types import (
    DELTAS,
    Action,
    BotView,
    Cell,
    Coord,
    EpisodeContext,
    Observation,
)
from .base import Algorithm, Param, register

#: Priority classes for the movement planner. A bot about to strand loses its
#: whole remaining contribution plus its cargo, a loaded bot is one trip from
#: scoring, and an idle bot can afford to stand aside.
_P_CHARGE, _P_DELIVER, _P_FETCH, _P_IDLE = 0, 1, 2, 3

#: Ticks a bot may sit blocked before it is allowed a non-improving step. Two
#: bots that want to swap cells cannot both make progress, so one has to accept a
#: worse cell; waiting a couple of ticks first means the common case (the peer was
#: just passing through) never pays for the detour.
_PATIENCE = 2

#: A mover: priority key, bot, field to descend, and whether it may detour.
_Mover = tuple[tuple[int, int, int], BotView, np.ndarray, bool]


@register
class Auction(Algorithm):
    """Global min-cost task assignment with incumbency hysteresis and cell reservations."""

    key = "auction"
    label = "Cost auction"
    description = (
        "Every tick the fleet re-auctions the open packages and charger pads and "
        "takes the cheapest assignment, so no two bots chase the same target, then "
        "reserves cells in priority order so nobody wastes a tick shoving a peer."
    )
    params = (
        Param(
            name="reserve_steps",
            label="Battery reserve",
            default=8,
            kind="integer",
            minimum=0,
            maximum=40,
            step=1,
            help="Extra steps of charge kept in hand on top of the trip to a charger.",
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
            name="switch_margin",
            label="Switch margin",
            default=3,
            kind="integer",
            minimum=0,
            maximum=20,
            step=1,
            help="Steps a rival must beat the incumbent by before a task changes hands.",
        ),
    )

    def reset(self, ctx: EpisodeContext) -> None:
        super().reset(ctx)
        self._terrain = ctx.terrain
        self._pickups = ctx.pickups
        self._dropoffs = ctx.dropoffs
        self._chargers = ctx.chargers
        self._blocked: frozenset[Coord] = frozenset()
        self._charging: set[int] = set()
        self._claimed: dict[int, Coord] = {}
        self._pad_claim: dict[int, Coord] = {}
        self._stalls: dict[int, int] = {}
        self._degree = {cell: self._openings(cell) for cell in self._pickups}
        self._rebuild_fields()

    def _openings(self, cell: Coord) -> int:
        """Neighbouring cells that are not walls. One means a dead end."""
        rows, cols = self._terrain.shape
        return sum(
            1
            for dr, dc in DELTAS.values()
            if 0 <= cell[0] + dr < rows
            and 0 <= cell[1] + dc < cols
            and self._terrain[cell[0] + dr, cell[1] + dc] != Cell.WALL
        )

    # -- distance fields ------------------------------------------------------

    def _rebuild_fields(self) -> None:
        """One BFS per station. Stations are static, so this survives the episode."""
        self._charger_field = self._field(self._chargers)
        self._dropoff_field = self._field(self._dropoffs)
        # Per-station rather than one merged field: the auction needs each bot's
        # cost to each candidate target separately, which a merged field cannot give.
        self._pickup_fields = {cell: self._field((cell,)) for cell in self._pickups}
        self._pad_fields = {cell: self._field((cell,)) for cell in self._chargers}
        # Descending this walks a bot *away* from every station, which is where an
        # idle bot belongs: stations are the cells the working fleet has to reach.
        stations = self._field(self._pickups + self._dropoffs + self._chargers)
        self._exit_field = np.where(
            stations == UNREACHABLE, UNREACHABLE, int(stations.max()) - stations
        ).astype(np.int32)
        self._free_pads: tuple[Coord, ...] | None = None
        self._free_pad_field = self._charger_field

    def _field(self, sources: Iterable[Coord]) -> np.ndarray:
        return flood(self._terrain, sources, self._blocked)

    def _free_field(self, free_pads: tuple[Coord, ...]) -> np.ndarray:
        """Merged distance to the pads nobody is standing on, cached between ticks.

        Sizing the battery reserve against a squatted pad is how a bot dies on the
        doorstep, so the trip estimate is measured to a pad that is actually open.
        With every pad busy there is nothing better than the static field.
        """
        if not free_pads:
            return self._charger_field
        if free_pads != self._free_pads:
            self._free_pads = free_pads
            self._free_pad_field = self._field(free_pads)
        return self._free_pad_field

    def _refresh_static(self, obs: Observation) -> None:
        """A stranded bot is a wall from now on. Rebuild only when the set changes."""
        blocked = frozenset(bot.pos for bot in obs.bots if bot.stranded)
        if blocked == self._blocked:
            return
        self._blocked = blocked
        self._rebuild_fields()

    # -- policy ---------------------------------------------------------------

    def act(self, obs: Observation):
        self._refresh_static(obs)
        reserve = int(self.config["reserve_steps"])
        top_up = float(self.config["top_up"])
        margin = int(self.config["switch_margin"])
        # Pads a bot could actually pull into this tick, and the merged field over
        # them. Both the commit decision and the routing use free pads, so a bot
        # never sets off on a reserve sized for a pad it cannot have.
        free_pads = tuple(
            pad for pad in self._chargers if pad not in {b.pos for b in obs.bots}
        )
        home_field = self._free_field(free_pads)
        # Pads a peer was already walking to as of last tick. A bot sitting on one
        # has to give it up; a bot sitting on any other pad may as well keep sipping.
        wanted = set(self._pad_claim.values())

        actions: dict[int, Action] = {}
        movers: list[_Mover] = []
        bidders: list[BotView] = []
        flat: list[BotView] = []
        thirsty: list[BotView] = []

        # Roles first: only a bot that is free to choose a package enters the auction.
        for bot in obs.bots:
            if bot.stranded:
                actions[bot.id] = Action.WAIT
                self._claimed.pop(bot.id, None)
                continue

            if self._must_charge(bot, obs, home_field, reserve, top_up):
                self._claimed.pop(bot.id, None)
                if self._terrain[bot.pos] == Cell.CHARGER:
                    actions[bot.id] = Action.CHARGE  # holds this pad
                else:
                    flat.append(bot)
                continue

            if bot.carrying is not None:
                # A loaded bot has no choice of task: its target is the nearest
                # reachable dropoff, which is what the merged dropoff field gives.
                self._claimed.pop(bot.id, None)
                if self._terrain[bot.pos] == Cell.DROPOFF:
                    actions[bot.id] = Action.DROP
                else:
                    movers.append(
                        self._mover(_P_DELIVER, bot, self._dropoff_field, True)
                    )
                continue

            bidders.append(bot)

        packages = self._assign(
            bidders,
            self._station_capacity(obs),
            self._pickup_fields,
            self._claimed,
            margin,
        )
        for bot in bidders:
            target = packages.get(bot.id)
            if target is None:
                self._park(bot, obs, wanted, top_up, actions, thirsty, movers)
            elif bot.pos == target:
                actions[bot.id] = Action.PICK
            else:
                movers.append(
                    self._mover(_P_FETCH, bot, self._pickup_fields[target], True)
                )

        self._route_to_pads(free_pads, flat, thirsty, margin, actions, movers)
        self._claimed = packages
        self._plan(obs, movers, actions)
        return actions

    @staticmethod
    def _mover(
        priority: int, bot: BotView, field: np.ndarray, detour: bool
    ) -> _Mover:
        """Order movers by urgency, then by who is closest to finishing."""
        return ((priority, int(field[bot.pos]), bot.id), bot, field, detour)

    def _station_capacity(self, obs: Observation) -> dict[Coord, int]:
        """How many bots a pickup can absorb: its waiting packages, capped by width.

        The cap is the station's number of open neighbours, and it is what keeps the
        comb layout alive. A station at the end of a one-wide tooth has exactly one
        open neighbour: send two bots and the one that arrives first cannot get out
        past the one queued behind it, and both sit there until their batteries die.
        With two ways in, two bots can work it without trapping each other.
        """
        capacity: dict[Coord, int] = {}
        for package in obs.packages:
            if package.waiting:
                capacity[package.origin] = capacity.get(package.origin, 0) + 1
        return {
            cell: min(count, self._degree[cell]) for cell, count in capacity.items()
        }

    def _assign(
        self,
        bidders: Sequence[BotView],
        capacity: Mapping[Coord, int],
        fields: Mapping[Coord, np.ndarray],
        claims: Mapping[int, Coord],
        margin: int,
    ) -> dict[int, Coord]:
        """Assign at most one target per bot by repeatedly taking the cheapest pair.

        Sorting the whole cost matrix and sweeping it is an O(n*m*log(n*m))
        approximation of the optimal assignment (Hungarian, O(n^3)). With a handful
        of bots the approximation error costs less than the extra code, and the
        hysteresis below buys far more throughput than optimality does.

        ``capacity`` is how many bots a target can absorb: one per waiting package
        at a station, one per charger pad. Sending two bots to a station holding two
        packages looks like a collision but is not - the planner queues the second
        bot one cell back and it picks the tick after. Capping stations at one bot
        instead leaves a big fleet with idle bots and no assignable work, which
        costs far more throughput than the queueing does.
        """
        if not bidders or not capacity:
            return {}

        pairs: list[tuple[int, int, Coord]] = []
        for bot in bidders:
            for cell in capacity:
                cost = int(fields[cell][bot.pos])
                if cost == UNREACHABLE:
                    continue
                # Incumbency discount: a bot only loses its target to a rival that
                # beats it by more than the margin. On near-ties without this, bots
                # trade targets every tick and neither one ever arrives.
                if claims.get(bot.id) == cell:
                    cost -= margin
                pairs.append((cost, bot.id, cell))

        pairs.sort()  # bot id then cell break ties, so the sweep is deterministic
        assignment: dict[int, Coord] = {}
        used: Counter[Coord] = Counter()
        for _, bot_id, cell in pairs:
            if bot_id in assignment or used[cell] >= capacity[cell]:
                continue
            assignment[bot_id] = cell
            used[cell] += 1
        return assignment

    def _route_to_pads(
        self,
        free_pads: tuple[Coord, ...],
        flat: Sequence[BotView],
        thirsty: Sequence[BotView],
        margin: int,
        actions: dict[int, Action],
        movers: list[_Mover],
    ) -> None:
        """Auction the free pads, urgent bots first, and send everyone to their own.

        Two sweeps rather than one: an idle bot topping up must never outbid a bot
        on its reserve for the last pad, however much closer it happens to be.

        Only genuinely free pads are on offer, but a bot that wins none still walks
        to its nearest one and queues: holding position instead sounds safer and is
        not, because a bot that never approaches never charges, and on a two-pad
        layout most of the fleet then dies waiting politely. Registering the claim is
        what tells an idle squatter to clear off the pad.
        """
        if not flat and not thirsty:
            self._pad_claim = {}
            return

        offer = dict.fromkeys(free_pads, 1)  # one bot per pad, always
        urgent = self._assign(flat, offer, self._pad_fields, self._pad_claim, margin)
        spare = [pad for pad in free_pads if pad not in set(urgent.values())]
        casual = self._assign(
            thirsty, dict.fromkeys(spare, 1), self._pad_fields, self._pad_claim, margin
        )

        claims: dict[int, Coord] = dict(casual)
        for bot in flat:
            pad = urgent.get(bot.id) or self._nearest_pad(bot)
            if pad is None:
                actions[bot.id] = Action.WAIT  # no pad reachable at all
                continue
            claims[bot.id] = pad
            # No detour on the reserve: a sidestep costs a whole move and gets the
            # bot no closer, so waiting out a blockage is strictly cheaper.
            movers.append(self._mover(_P_CHARGE, bot, self._pad_fields[pad], False))
        for bot in thirsty:
            pad = casual.get(bot.id)
            if pad is None:
                # Nothing free worth walking to. An explicit WAIT matters: the
                # planner reserves cells for bots it can see in ``actions``, and a
                # bot with no entry at all is a cell nobody knows is taken.
                actions[bot.id] = Action.WAIT
                continue
            movers.append(self._mover(_P_IDLE, bot, self._pad_fields[pad], False))
        self._pad_claim = claims

    def _nearest_pad(self, bot: BotView) -> Coord | None:
        """Closest reachable pad, whoever is on it. Used to register intent only."""
        best: tuple[int, Coord] | None = None
        for pad, field in self._pad_fields.items():
            steps = int(field[bot.pos])
            if steps == UNREACHABLE:
                continue
            if best is None or steps < best[0]:
                best = (steps, pad)
        return best[1] if best is not None else None

    def _must_charge(
        self,
        bot: BotView,
        obs: Observation,
        home_field: np.ndarray,
        reserve: int,
        top_up: float,
    ) -> bool:
        """True while the battery only just covers the trip home plus the reserve.

        The estimate is measured to the nearest *open* pad, not the nearest pad:
        committing on a trip length that a peer has already taken is how a bot ends
        up flat one cell short. Hysteresis, same as greedy: once committed the bot
        stays committed until it is topped up, otherwise it leaves the pad at the
        exact level that sends it straight back.
        """
        if bot.id in self._charging:
            if bot.charge < top_up:
                return True
            self._charging.discard(bot.id)

        home = int(home_field[bot.pos])
        if home == UNREACHABLE:
            return False
        burn = obs.spec.move_cost + (
            obs.spec.carry_surcharge if bot.carrying is not None else 0.0
        )
        if bot.battery <= (home + reserve) * burn:
            self._charging.add(bot.id)
            return True
        return False

    def _park(
        self,
        bot: BotView,
        obs: Observation,
        wanted: set[Coord],
        top_up: float,
        actions: dict[int, Action],
        thirsty: list[BotView],
        movers: list[_Mover],
    ) -> None:
        """No task. Two rules: never squat a station, and top up while it is free.

        Squatting is expensive out of all proportion to the bot doing it. A single
        crossdock dropoff behind a pillar is the whole fleet's bottleneck, and an
        idle bot resting on it stalls every loaded bot on the floor - measured at 60
        dead ticks in a 140-tick episode. Stepping aside costs one move.
        """
        here = self._terrain[bot.pos]
        if here == Cell.CHARGER:
            if bot.charge < top_up and bot.pos not in wanted:
                actions[bot.id] = Action.CHARGE
            else:
                # Topped up, or a peer on its reserve claimed this pad. Charging past
                # top_up buys nothing, and a pad is often the only way through a
                # corridor: a full bot resting on one can strand the bot that needs it
                # while pointing it at a pad on the far side of the map.
                movers.append(self._mover(_P_IDLE, bot, self._exit_field, False))
            return
        # A dropoff is wanted while any package is still in play; a pickup only
        # while it still holds work this bot was not given.
        crowded = (here == Cell.DROPOFF and bool(obs.packages)) or (
            here == Cell.PICKUP and obs.pending_at(bot.pos) > 0
        )
        if crowded:
            movers.append(self._mover(_P_IDLE, bot, self._exit_field, False))
            return
        if bot.charge < top_up and reachable(self._charger_field, bot.pos):
            thirsty.append(bot)
            return
        actions[bot.id] = Action.WAIT

    # -- movement -------------------------------------------------------------

    def _plan(
        self, obs: Observation, movers: list[_Mover], actions: dict[int, Action]
    ) -> None:
        """Hand out one cell per bot, highest priority first.

        The candidate order is :func:`nav.step_toward`'s rule - descend the field,
        break ties toward the current heading - plus a reservation table. A bot may
        enter a cell only if no one has claimed it and either nobody is standing
        there or its occupant has already committed to leave.

        The stall counter only clears on a *descending* step, so a bot that has
        detoured stays in detour mode until it actually makes progress. Resetting
        it on any move instead makes a blocked bot oscillate: sidestep, snap back,
        sidestep again, paying a move every tick.

        An idle bot in the way is shoved aside rather than routed around. Idle bots
        have no gradient of their own to follow, so politeness has to be explicit;
        every jam this planner used to lose ticks to was some bot with nothing to do
        resting in the one aisle a loaded bot needed.
        """
        occupied = obs.occupied()
        # Everything already in ``actions`` stays put this tick, so its cell is
        # unavailable: planning into it would be a rejected move by construction.
        dest: dict[Coord, int] = {
            bot.pos: bot.id for bot in obs.bots if bot.id in actions
        }
        vacating: set[Coord] = set()
        # Bots holding a cell for no productive reason. A pick, drop or charge is
        # work in progress and is never interrupted; a bare WAIT is not.
        loafers = {
            bot.pos: bot.id
            for bot in obs.bots
            if actions.get(bot.id) == Action.WAIT and not bot.stranded
        }
        rows, cols = self._terrain.shape
        movers.sort(key=lambda mover: mover[0])

        for _, bot, field, detour in movers:
            here = int(field[bot.pos])
            # Sealed off from its own objective, or blocked long enough to warrant
            # backing off: consider every neighbour, best first, not just descents.
            stuck = self._stalls.get(bot.id, 0) >= _PATIENCE
            widen = here == UNREACHABLE or (detour and stuck)

            options: list[tuple[int, int, Action, Coord]] = []
            for action, (dr, dc) in DELTAS.items():
                nxt = (bot.pos[0] + dr, bot.pos[1] + dc)
                if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
                    continue
                value = int(field[nxt])
                if value == UNREACHABLE:  # wall, stranded peer, or sealed off
                    continue
                if not widen and value >= here:
                    continue
                tie = 0 if action == bot.heading else 1
                options.append((value, tie, action, nxt))
            options.sort()

            for value, _, action, nxt in options:
                holder = dest.get(nxt)
                if holder is not None:
                    # Claimed. The one claim worth challenging is an idle bot
                    # holding nothing but the cell it happens to be standing on.
                    if loafers.get(nxt) != holder or not self._give_way(
                        obs, holder, bot.pos, dest, vacating, occupied, actions
                    ):
                        continue
                    del loafers[nxt]
                elif nxt in occupied and nxt not in vacating:
                    continue
                dest[nxt] = bot.id
                vacating.add(bot.pos)
                actions[bot.id] = action
                if here == UNREACHABLE or value < here:
                    self._stalls[bot.id] = 0
                break
            else:
                actions[bot.id] = Action.WAIT
                dest[bot.pos] = bot.id
                self._stalls[bot.id] = self._stalls.get(bot.id, 0) + 1

    def _give_way(
        self,
        obs: Observation,
        loafer: int,
        avoid: Coord,
        dest: dict[Coord, int],
        vacating: set[Coord],
        occupied: Mapping[Coord, int],
        actions: dict[int, Action],
    ) -> bool:
        """Move an idle bot off a cell a working bot needs. False if it is boxed in.

        It steps to whichever free neighbour sits furthest from any station, since
        that is where an idle bot is least likely to be in the way again. ``avoid``
        is the caller's own cell: stepping there would be a head-on swap, which the
        world rejects.
        """
        pos = obs.bot(loafer).pos
        rows, cols = self._terrain.shape
        best: tuple[int, Action, Coord] | None = None
        for action, (dr, dc) in DELTAS.items():
            nxt = (pos[0] + dr, pos[1] + dc)
            if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
                continue
            if nxt == avoid or nxt in dest:
                continue
            if nxt in occupied and nxt not in vacating:
                continue
            shelter = int(self._exit_field[nxt])
            if shelter == UNREACHABLE:  # wall or sealed off
                continue
            if best is None or shelter < best[0]:
                best = (shelter, action, nxt)
        if best is None:
            return False
        _, action, nxt = best
        dest.pop(pos, None)  # it no longer holds the cell it was reserving
        dest[nxt] = loafer
        vacating.add(pos)
        actions[loafer] = action
        return True
