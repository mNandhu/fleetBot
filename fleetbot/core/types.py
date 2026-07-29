"""Core value types shared by the simulator, algorithms and transport layer.

Everything an algorithm is allowed to see lives here. The rule is simple: the
:class:`World` owns mutable state, and an algorithm only ever receives frozen
snapshots (:class:`Observation`). That keeps a misbehaving algorithm from
corrupting the run it is being measured on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from math import isfinite
from typing import Mapping

import numpy as np

Coord = tuple[int, int]
"""A ``(row, col)`` grid position."""


class Cell(IntEnum):
    """Grid cell encoding.

    ``EMPTY``..``CHARGER`` describe static terrain. ``BOT`` never appears in
    terrain: it is an overlay written by :meth:`Observation.grid` so consumers
    that want one flat integer matrix get one.
    """

    EMPTY = 0
    WALL = 1
    BOT = 2
    PICKUP = 3
    DROPOFF = 4
    CHARGER = 5


class Action(IntEnum):
    """The full action space. Every bot picks exactly one per tick."""

    WAIT = 0
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4
    PICK = 5
    DROP = 6
    CHARGE = 7


DELTAS: Mapping[Action, Coord] = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.EAST: (0, 1),
    Action.WEST: (0, -1),
}
"""Row/col offset for the four movement actions. Row 0 is the top of the grid."""

MOVES: tuple[Action, ...] = (Action.NORTH, Action.SOUTH, Action.EAST, Action.WEST)


class Outcome(StrEnum):
    """How an episode ended.

    ``truncated`` alone cannot say this. A fleet that strands itself stops the
    episode without hitting the tick limit, which is indistinguishable from
    clearing the queue if you only look at that flag — one is a total failure and
    the other a clean win.

    Nor is "the queue is empty" enough on its own. A package a stranded bot
    dropped is :attr:`Package.done` exactly like a delivered one, so a fleet that
    destroyed its whole workload used to empty the queue and report
    :attr:`CLEARED` with zero deliveries. Only deliveries earn a clean ending.
    """

    RUNNING = "running"
    #: Every package that spawned was delivered and none were lost. The only
    #: good ending, and the only one that implies the fleet did its job.
    CLEARED = "cleared"
    #: Terminal but not clean: work was destroyed, or nothing is left that can
    #: move what remains — a dead fleet, or no fleet at all.
    STALLED = "stalled"
    #: Hit ``max_ticks`` with work outstanding.
    TIMEOUT = "timeout"


class EventKind(StrEnum):
    """What happened during a tick, for logs and score keeping."""

    SPAWNED = "spawned"
    PICKED = "picked"
    DELIVERED = "delivered"
    CHARGED = "charged"
    BLOCKED = "blocked"
    YIELDED = "yielded"
    REJECTED = "rejected"
    STRANDED = "stranded"
    LOST = "lost"


@dataclass(frozen=True, slots=True)
class Event:
    """A single thing that happened, addressed to a bot and/or a package."""

    tick: int
    kind: EventKind
    bot: int | None = None
    package: int | None = None
    at: Coord | None = None
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "tick": self.tick,
            "kind": str(self.kind),
            "bot": self.bot,
            "package": self.package,
            "at": list(self.at) if self.at is not None else None,
            "detail": self.detail,
        }


@dataclass(slots=True)
class Bot:
    """Mutable bot state, owned by the world."""

    id: int
    pos: Coord
    battery: float
    capacity: float
    carrying: int | None = None
    stranded: bool = False
    heading: Action = Action.NORTH
    energy_used: float = 0.0
    delivered: int = 0
    #: Consecutive ticks this bot tried to move and could not. Drives fair
    #: priority in the world's conflict arbitration.
    stall: int = 0

    @property
    def charge(self) -> float:
        """Battery as a 0..1 fraction."""
        return 0.0 if self.capacity <= 0 else self.battery / self.capacity

    def view(self) -> "BotView":
        return BotView(
            id=self.id,
            pos=self.pos,
            battery=self.battery,
            capacity=self.capacity,
            carrying=self.carrying,
            stranded=self.stranded,
            heading=self.heading,
        )


@dataclass(frozen=True, slots=True)
class BotView:
    """Read-only bot snapshot handed to algorithms."""

    id: int
    pos: Coord
    battery: float
    capacity: float
    carrying: int | None
    stranded: bool
    heading: Action

    @property
    def charge(self) -> float:
        return 0.0 if self.capacity <= 0 else self.battery / self.capacity

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "pos": list(self.pos),
            "battery": round(self.battery, 3),
            "capacity": self.capacity,
            "charge": round(self.charge, 4),
            "carrying": self.carrying,
            "stranded": self.stranded,
            "heading": int(self.heading),
        }


@dataclass(slots=True)
class Package:
    """A unit of work: sitting at ``origin`` until picked, then carried."""

    id: int
    origin: Coord
    spawn_tick: int
    picked_tick: int | None = None
    delivered_tick: int | None = None
    dropoff: Coord | None = None
    carrier: int | None = None
    lost: bool = False

    @property
    def waiting(self) -> bool:
        """On the floor, available to be picked up."""
        return self.picked_tick is None and not self.lost

    @property
    def done(self) -> bool:
        return self.delivered_tick is not None or self.lost

    def view(self) -> "PackageView":
        return PackageView(
            id=self.id,
            origin=self.origin,
            spawn_tick=self.spawn_tick,
            picked_tick=self.picked_tick,
            delivered_tick=self.delivered_tick,
            carrier=self.carrier,
            lost=self.lost,
        )


@dataclass(frozen=True, slots=True)
class PackageView:
    """Read-only package snapshot."""

    id: int
    origin: Coord
    spawn_tick: int
    picked_tick: int | None
    delivered_tick: int | None
    carrier: int | None
    lost: bool

    @property
    def waiting(self) -> bool:
        return self.picked_tick is None and not self.lost

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "origin": list(self.origin),
            "spawn_tick": self.spawn_tick,
            "picked_tick": self.picked_tick,
            "delivered_tick": self.delivered_tick,
            "carrier": self.carrier,
            "lost": self.lost,
        }


@dataclass(frozen=True, slots=True)
class WorldSpec:
    """Everything needed to build a reproducible episode.

    Energy accounting: a move that actually covers a cell burns ``move_cost``
    (plus ``carry_surcharge`` when loaded). Everything else — waiting, picking,
    dropping, and a move that got blocked — burns ``idle_cost``. Blocked moves
    cost time rather than fuel; see :meth:`World._apply_energy`.
    """

    layout: str = "warehouse"
    bots: int = 4
    battery_capacity: float = 120.0
    move_cost: float = 1.0
    carry_surcharge: float = 0.35
    idle_cost: float = 0.15
    charge_rate: float = 14.0
    initial_packages: int = 12
    spawn_rate: float = 0.0
    max_pending: int = 24
    max_ticks: int = 600

    def as_dict(self) -> dict:
        return {
            "layout": self.layout,
            "bots": self.bots,
            "battery_capacity": self.battery_capacity,
            "move_cost": self.move_cost,
            "carry_surcharge": self.carry_surcharge,
            "idle_cost": self.idle_cost,
            "charge_rate": self.charge_rate,
            "initial_packages": self.initial_packages,
            "spawn_rate": self.spawn_rate,
            "max_pending": self.max_pending,
            "max_ticks": self.max_ticks,
        }

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "WorldSpec":
        """Build a spec from partial, untrusted input (HTTP body, CLI flags).

        This is the only gate between a JSON body and the simulator, so it
        validates rather than casts. Left open it accepted a negative
        ``move_cost`` — which makes moving *charge* the battery — a ``NaN``
        ``battery_capacity``, which no bot can ever run below, and a ``max_ticks``
        of a billion, which turns one benchmark request into an unbounded job.

        An unknown key raises instead of being dropped. Silently ignoring a
        typo'd ``max_tick`` made a setting that never took effect look exactly
        like a setting that did.
        """
        if not data:
            return cls()
        fields = cls.__dataclass_fields__
        kwargs: dict[str, object] = {}
        for key, value in data.items():
            if key not in fields:
                options = ", ".join(sorted(fields))
                raise ValueError(f"unknown world setting {key!r}; available: {options}")
            if value is None:
                continue
            kwargs[key] = str(value) if key == "layout" else _bounded(key, value)
        return cls(**kwargs)


_BOUNDS: Mapping[str, tuple[float, float]] = {
    "bots": (1, 64),
    "battery_capacity": (1.0, 100_000.0),
    "move_cost": (0.0, 10_000.0),
    "carry_surcharge": (0.0, 10_000.0),
    "idle_cost": (0.0, 10_000.0),
    "charge_rate": (0.0, 100_000.0),
    "initial_packages": (0, 512),
    "spawn_rate": (0.0, 64.0),
    "max_pending": (1, 512),
    "max_ticks": (1, 20_000),
}
"""``field -> (minimum, maximum)``. An ``int`` minimum marks an integer field.

``bots`` starts at one because a fleet of none has no legal episode to run, and
``max_ticks`` is capped low enough that the synchronous benchmark endpoint can
bound its own work; see ``server.MAX_WORK_TICKS``."""


def _bounded(key: str, value: object) -> int | float:
    """Cast ``value`` for ``key`` and pull it inside :data:`_BOUNDS`.

    Clamping rather than rejecting matches how algorithm parameters behave
    (:meth:`Param.coerce`): a console sending a knob past its limit should get
    the limit, not an error. A value that is not a finite number at all is a
    different thing and does raise, because there is no sane clamp for ``NaN``.
    """
    low, high = _BOUNDS[key]
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {value!r}") from None
    if not isfinite(number):
        raise ValueError(f"{key} must be finite, got {value!r}")
    number = min(max(number, low), high)
    return int(number) if isinstance(low, int) else number


@dataclass(frozen=True)
class Observation:
    """The world as an algorithm sees it at the start of a tick.

    ``terrain`` is a read-only ``int8`` array of :class:`Cell` values with no
    bots in it. Call :meth:`grid` for the composited view where occupied cells
    read as :attr:`Cell.BOT`.
    """

    tick: int
    terrain: np.ndarray
    bots: tuple[BotView, ...]
    """One entry per bot, indexed by :attr:`BotView.id`.

    ``bots[i].id == i`` for the whole episode: the world seats every bot at reset
    and never adds or removes one, so a stranded bot stays in place as an
    obstacle rather than leaving a hole. :meth:`bot` is the sanctioned lookup."""
    packages: tuple[PackageView, ...]
    pickups: tuple[Coord, ...]
    dropoffs: tuple[Coord, ...]
    chargers: tuple[Coord, ...]
    spec: WorldSpec
    max_ticks: int

    @property
    def shape(self) -> Coord:
        return self.terrain.shape  # type: ignore[return-value]

    def grid(self) -> np.ndarray:
        """Terrain with bots overlaid as :attr:`Cell.BOT`. Fresh array, safe to edit."""
        composite = self.terrain.copy()
        for bot in self.bots:
            composite[bot.pos] = Cell.BOT
        return composite

    def bot(self, bot_id: int) -> BotView:
        """One bot by id, O(1). Relies on the index invariant on :attr:`bots`."""
        return self.bots[bot_id]

    def occupied(self) -> dict[Coord, int]:
        """Map of cell -> bot id for every bot on the floor."""
        return {bot.pos: bot.id for bot in self.bots}

    def passable(self, cell: Coord) -> bool:
        """True when ``cell`` is inside the grid and not a wall."""
        rows, cols = self.terrain.shape
        r, c = cell
        return 0 <= r < rows and 0 <= c < cols and self.terrain[r, c] != Cell.WALL

    def pending_at(self, cell: Coord) -> int:
        """How many unclaimed packages sit on ``cell``."""
        return sum(1 for p in self.packages if p.waiting and p.origin == cell)


@dataclass(frozen=True, slots=True)
class StepResult:
    """Outcome of one :meth:`World.step`."""

    observation: Observation
    events: tuple[Event, ...]
    reward: float
    done: bool
    truncated: bool


@dataclass(slots=True)
class Metrics:
    """Running score for an episode. Comparable across algorithms."""

    ticks: int = 0
    delivered: int = 0
    lost: int = 0
    spawned: int = 0
    energy_used: float = 0.0
    bumps: int = 0
    conflicts: int = 0
    stranded: int = 0
    idle_ticks: int = 0
    bot_ticks: int = 0
    delivery_latency_sum: int = 0
    charge_ticks: int = 0

    @property
    def throughput(self) -> float:
        """Deliveries per tick."""
        return self.delivered / self.ticks if self.ticks else 0.0

    @property
    def mean_latency(self) -> float:
        """Mean ticks from package spawn to delivery."""
        return self.delivery_latency_sum / self.delivered if self.delivered else 0.0

    @property
    def energy_per_delivery(self) -> float:
        return self.energy_used / self.delivered if self.delivered else 0.0

    @property
    def idle_ratio(self) -> float:
        return self.idle_ticks / self.bot_ticks if self.bot_ticks else 0.0

    def as_dict(self) -> dict:
        return {
            "ticks": self.ticks,
            "delivered": self.delivered,
            "lost": self.lost,
            "spawned": self.spawned,
            "energy_used": round(self.energy_used, 2),
            "bumps": self.bumps,
            "conflicts": self.conflicts,
            "stranded": self.stranded,
            "idle_ticks": self.idle_ticks,
            "charge_ticks": self.charge_ticks,
            "throughput": round(self.throughput, 5),
            "mean_latency": round(self.mean_latency, 2),
            "energy_per_delivery": round(self.energy_per_delivery, 2),
            "idle_ratio": round(self.idle_ratio, 4),
        }


@dataclass(frozen=True, slots=True)
class EpisodeContext:
    """Handed to :meth:`Algorithm.reset` so an algorithm can size its state."""

    spec: WorldSpec
    terrain: np.ndarray
    pickups: tuple[Coord, ...]
    dropoffs: tuple[Coord, ...]
    chargers: tuple[Coord, ...]
    seed: int
    episode: int = 0
