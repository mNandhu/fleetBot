"""Static maze layouts and the ASCII parser that turns them into terrain.

Layouts are written as ASCII art because that is the format a human can edit
without a level editor. Add a layout by adding an entry to :data:`LAYOUTS`; it
shows up in the CLI and the web console automatically.

Legend
    ``#`` wall          ``.`` floor        ``P`` pickup station
    ``D`` dropoff bay   ``C`` charging pad ``B`` bot spawn (floor underneath)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Cell, Coord

CHAR_TO_CELL: dict[str, Cell] = {
    "#": Cell.WALL,
    ".": Cell.EMPTY,
    " ": Cell.EMPTY,
    "P": Cell.PICKUP,
    "D": Cell.DROPOFF,
    "C": Cell.CHARGER,
    "B": Cell.EMPTY,
}

CELL_TO_CHAR: dict[int, str] = {
    Cell.WALL: "#",
    Cell.EMPTY: ".",
    Cell.PICKUP: "P",
    Cell.DROPOFF: "D",
    Cell.CHARGER: "C",
}

SPAWN_CHAR = "B"


@dataclass(frozen=True, slots=True)
class Layout:
    """A parsed maze: terrain plus the interesting coordinates cached."""

    key: str
    name: str
    description: str
    terrain: np.ndarray
    spawns: tuple[Coord, ...]
    pickups: tuple[Coord, ...]
    dropoffs: tuple[Coord, ...]
    chargers: tuple[Coord, ...]

    @property
    def shape(self) -> Coord:
        return self.terrain.shape  # type: ignore[return-value]

    def floor_cells(self) -> tuple[Coord, ...]:
        """Every non-wall cell, row-major."""
        rows, cols = self.terrain.shape
        return tuple(
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if self.terrain[r, c] != Cell.WALL
        )

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "rows": int(self.terrain.shape[0]),
            "cols": int(self.terrain.shape[1]),
            "terrain": self.terrain.tolist(),
            "spawns": [list(s) for s in self.spawns],
            "pickups": [list(p) for p in self.pickups],
            "dropoffs": [list(d) for d in self.dropoffs],
            "chargers": [list(c) for c in self.chargers],
        }


def _require_connected(
    key: str,
    terrain: np.ndarray,
    spawns: list[Coord],
    pickups: list[Coord],
    dropoffs: list[Coord],
    chargers: list[Coord],
) -> None:
    """Reject a layout whose stations a bot could never reach.

    A pickup walled off from the spawns silently caps every algorithm's score,
    which looks exactly like a bad algorithm. Cheaper to fail at import than to
    debug that later. Decorative dead-end pockets are fine; only the cells that
    carry meaning have to be mutually reachable.
    """
    from collections import deque

    rows, cols = terrain.shape
    start = spawns[0]
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen:
                if terrain[nr, nc] != Cell.WALL:
                    seen.add((nr, nc))
                    queue.append((nr, nc))

    stranded = {
        f"{label} {cell}"
        for label, cells in (
            ("spawn", spawns),
            ("pickup", pickups),
            ("dropoff", dropoffs),
            ("charger", chargers),
        )
        for cell in cells
        if cell not in seen
    }
    if stranded:
        raise ValueError(
            f"layout {key!r} is not connected; unreachable from spawn {start}: "
            + ", ".join(sorted(stranded))
        )


def parse_layout(key: str, name: str, description: str, art: str) -> Layout:
    """Parse ASCII art into a :class:`Layout`.

    Rows are padded to the widest line with floor so ragged art still parses.
    Raises :class:`ValueError` on unknown characters or a layout that could
    never produce work (no pickup or no dropoff).
    """
    rows = [line for line in art.strip("\n").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"layout {key!r} is empty")
    width = max(len(r) for r in rows)

    terrain = np.full((len(rows), width), Cell.EMPTY, dtype=np.int8)
    spawns: list[Coord] = []
    pickups: list[Coord] = []
    dropoffs: list[Coord] = []
    chargers: list[Coord] = []

    for r, line in enumerate(rows):
        for c in range(width):
            char = line[c] if c < len(line) else "."
            if char not in CHAR_TO_CELL:
                raise ValueError(
                    f"layout {key!r} has unknown character {char!r} at row {r}, col {c}"
                )
            cell = CHAR_TO_CELL[char]
            terrain[r, c] = cell
            if char == SPAWN_CHAR:
                spawns.append((r, c))
            elif cell == Cell.PICKUP:
                pickups.append((r, c))
            elif cell == Cell.DROPOFF:
                dropoffs.append((r, c))
            elif cell == Cell.CHARGER:
                chargers.append((r, c))

    if not pickups:
        raise ValueError(f"layout {key!r} has no pickup station")
    if not dropoffs:
        raise ValueError(f"layout {key!r} has no dropoff bay")
    if not spawns:
        spawns = [cell for cell in ((r, c) for r in range(len(rows)) for c in range(width))
                  if terrain[cell] == Cell.EMPTY][:1]
        if not spawns:
            raise ValueError(f"layout {key!r} has nowhere to put a bot")

    _require_connected(key, terrain, spawns, pickups, dropoffs, chargers)

    terrain.flags.writeable = False
    return Layout(
        key=key,
        name=name,
        description=description,
        terrain=terrain,
        spawns=tuple(spawns),
        pickups=tuple(pickups),
        dropoffs=tuple(dropoffs),
        chargers=tuple(chargers),
    )


def render_grid(grid: np.ndarray) -> str:
    """Render a grid back to ASCII, for terminal debugging.

    Bots are :attr:`Cell.BOT`, which has no terrain character of its own, so they
    print as the spawn glyph — the one mark that already means "a bot lives here".
    """
    lines = []
    for row in np.asarray(grid):
        lines.append("".join(CELL_TO_CHAR.get(int(v), SPAWN_CHAR) for v in row))
    return "\n".join(lines)


# --- Layouts -----------------------------------------------------------------
# Every layout is a CYCLIC graph, which is the property that makes multi-bot
# traffic tractable: where a detour exists, two bots meeting head-on can route
# around each other. `spiral` deliberately breaks that rule to expose algorithms
# that cannot recover from a jam. Connectivity is enforced by the parser.

# Racks as solid blocks with a full perimeter ring and three cross aisles. This
# is the real warehouse AGV topology, and its dense cycle structure is why the
# layout scales to a big fleet without gridlocking.
_WAREHOUSE = """
#############################
#C...........D.............C#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#B.......P.......P.........B#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#....P...............P......#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#.###.###.###.###.###.###.#.#
#B...........D.............B#
#C.........................C#
#############################
"""

# Six pickups on the rim, one dropoff dead centre. Routing is trivial on an open
# floor; the entire difficulty is congestion at the single drop.
#
# The bay is deliberately approachable from all four sides. Walling it in to a
# north/south slot deadlocked the whole fleet: a bot that had just delivered
# stood on the bay with carriers queued on both approaches and nowhere to step,
# so nothing ever moved again. A chokepoint should slow a fleet down, not be
# unsurvivable.
_CROSSDOCK = """
#####################
#C...P.......P.....C#
#B.................B#
#..###.........###..#
#..###.........###..#
#P.................P#
#.........D.........#
#...................#
#..###.........###..#
#..###.........###..#
#B.................B#
#C...P.......P.....C#
#####################
"""

# Five long runs joined by rails at both ends and one in the middle. Pickups on
# the left, dropoffs on the right, a single charger pair, so a round trip nearly
# drains a battery and any controller that ignores range strands the fleet.
#
# The centre rail is what keeps this a range test rather than a deadlock test:
# without it the runs were seventeen cells of one-wide aisle with no passing
# place, so two bots meeting head-on simply died there and the battery question
# never got asked. `comb` is where deadlock is the point.
_CORRIDOR = """
#####################
#C.................D#
#.########.########.#
#P.................D#
#.########.########.#
#B.................B#
#.########.########.#
#P.................C#
#.########.########.#
#P.................D#
#####################
"""

# Dead-end teeth hanging off one spine: a tree, not a cycle. A bot down a tooth
# blocks it completely, and two bots meeting in one cannot pass. This is the
# layout that separates controllers which notice a jam from ones that sit in it.
_COMB = """
#####################
#B.................B#
#.#.#.#.#.#.#.#.#.#.#
#.#.#.#.#.#.#.#.#.#.#
#P#D#P#C#P#D#P#C#P#D#
#####################
"""

_LAYOUT_SOURCES: tuple[tuple[str, str, str, str], ...] = (
    (
        "warehouse",
        "Warehouse",
        "Rack aisles on a full grid. Dense cycles, so a big fleet still flows.",
        _WAREHOUSE,
    ),
    (
        "crossdock",
        "Cross-dock",
        "Six pickups feed one central dropoff. Everyone wants the same doorway.",
        _CROSSDOCK,
    ),
    (
        "corridor",
        "Long haul",
        "Long runs, one charger pair. Punishes any controller that ignores range.",
        _CORRIDOR,
    ),
    (
        "comb",
        "Comb",
        "Dead-end teeth off one spine. No detours, so bots have to take turns.",
        _COMB,
    ),
)

LAYOUTS: dict[str, Layout] = {
    key: parse_layout(key, name, description, art)
    for key, name, description, art in _LAYOUT_SOURCES
}


def get_layout(key: str) -> Layout:
    """Look up a layout by key, with a helpful error listing the options."""
    try:
        return LAYOUTS[key]
    except KeyError:
        options = ", ".join(sorted(LAYOUTS))
        raise KeyError(f"unknown layout {key!r}; available: {options}") from None


def layout_keys() -> tuple[str, ...]:
    return tuple(LAYOUTS)
