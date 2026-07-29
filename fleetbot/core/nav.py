"""Grid navigation shared by the planning algorithms.

Every rule-based controller needs the same two answers: *how far is everything
from here* and *which way do I step first*. A single BFS over the free cells
answers both, so it lives here instead of being reinvented per algorithm.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Mapping

import numpy as np

from .types import DELTAS, Action, Cell, Coord

UNREACHABLE = -1


def flood(
    terrain: np.ndarray,
    sources: Iterable[Coord],
    blocked: Iterable[Coord] = (),
) -> np.ndarray:
    """Breadth-first distance from ``sources`` to every reachable cell.

    Returns an ``int32`` array of step counts, :data:`UNREACHABLE` where no path
    exists. Cells in ``blocked`` are treated as walls, which is how callers route
    around stranded bots. Sources are always seeded even if blocked, so a bot
    standing in a jam still gets a usable field.
    """
    rows, cols = terrain.shape
    dist = np.full((rows, cols), UNREACHABLE, dtype=np.int32)
    obstacles = set(blocked)
    queue: deque[Coord] = deque()

    for source in sources:
        r, c = source
        if not (0 <= r < rows and 0 <= c < cols) or terrain[r, c] == Cell.WALL:
            continue
        if dist[r, c] != UNREACHABLE:
            continue
        dist[r, c] = 0
        queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        step = dist[r, c] + 1
        for dr, dc in DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if terrain[nr, nc] == Cell.WALL or dist[nr, nc] != UNREACHABLE:
                continue
            if (nr, nc) in obstacles:
                continue
            dist[nr, nc] = step
            queue.append((nr, nc))

    return dist


def distance_to(
    terrain: np.ndarray,
    target: Coord,
    blocked: Iterable[Coord] = (),
) -> np.ndarray:
    """Distance field toward a single ``target``. Symmetric, so it doubles as *from*."""
    return flood(terrain, (target,), blocked)


def step_toward(
    field: np.ndarray,
    origin: Coord,
    occupied: Mapping[Coord, int] | None = None,
    prefer: Action | None = None,
) -> Action:
    """First move that descends ``field`` from ``origin``.

    ``field`` is a distance field produced by :func:`flood` toward the goal.
    Cells in ``occupied`` are hard obstacles: this never walks into a peer. An
    earlier version pushed in and let the world's conflict resolution arbitrate,
    which livelocked — two bots meeting head-on both got rejected every tick
    while still paying to try. Blocking and waiting is strictly cheaper, and the
    world's stall-priority arbitration guarantees a queue eventually drains.

    Returns :attr:`Action.WAIT` when nothing improves, which the caller should
    treat as "blocked", not "arrived". Breaking a genuine deadlock is the
    caller's job and needs commitment across ticks: both shipped planners do it
    by re-running :func:`flood` with the peers as walls and *staying* on that
    detour. A one-shot non-descending sidestep looks like the obvious fix here
    and is not — it pulls bots out of legitimate queues and oscillates.

    ``prefer`` breaks ties toward the current heading so paths read as
    intentional rather than jittery.
    """
    rows, cols = field.shape
    here = int(field[origin])
    if here == UNREACHABLE:
        return Action.WAIT

    best: tuple[int, int, Action] | None = None
    for action, (dr, dc) in DELTAS.items():
        nr, nc = origin[0] + dr, origin[1] + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        value = int(field[nr, nc])
        if value == UNREACHABLE or value >= here:
            continue
        if occupied and (nr, nc) in occupied:
            continue
        candidate = (value, 0 if action == prefer else 1, action)
        if best is None or candidate[:2] < best[:2]:
            best = candidate

    return best[2] if best else Action.WAIT


def step_to_free(
    terrain: np.ndarray,
    origin: Coord,
    occupied: Mapping[Coord, int] | None = None,
    prefer: Action | None = None,
) -> Action:
    """Any move onto a free neighbouring cell, or :attr:`Action.WAIT`.

    For vacating a cell someone else needs — a topped-up bot squatting the only
    charger, say. Direction does not matter, only that it stops blocking.
    """
    rows, cols = terrain.shape
    best: tuple[int, Action] | None = None
    for action, (dr, dc) in DELTAS.items():
        nr, nc = origin[0] + dr, origin[1] + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        if terrain[nr, nc] == Cell.WALL:
            continue
        if occupied and (nr, nc) in occupied:
            continue
        tie = 0 if prefer is not None and action == prefer else 1
        if best is None or tie < best[0]:
            best = (tie, action)
    return best[1] if best else Action.WAIT


def reachable(field: np.ndarray, origin: Coord) -> bool:
    """True when ``origin`` can reach the field's sources at all."""
    return int(field[origin]) != UNREACHABLE
