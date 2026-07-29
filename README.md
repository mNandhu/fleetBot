# fleetbot

A multi-bot warehouse simulator for building and comparing fleet-control algorithms.

Bots move on a 2D grid, pick packages up from stations, carry them to dropoff bays and
recharge before they run flat. The point is not the simulator — it is the socket you plug
a controller into, and the numbers that come back out.

```
uv sync
uv run python main.py serve      # console at http://127.0.0.1:8000
```

## What is being simulated

| Value | Cell | Behaviour |
|---|---|---|
| `0` | floor | drivable |
| `1` | wall | blocks movement |
| `2` | bot | overlay only, never terrain |
| `3` | pickup station | stand on it and `PICK` |
| `4` | dropoff bay | stand on it while loaded and `DROP` |
| `5` | charging pad | stand on it and `CHARGE` |

Actions are `WAIT NORTH SOUTH EAST WEST PICK DROP CHARGE`. Every bot picks one per tick
and the world resolves them together.

Three rules generate all the difficulty:

- **One bot per cell.** Contested cells go to whoever has been blocked longest, then to
  the lower id. Head-on swaps are rejected so bots cannot tunnel through each other.
- **Movement costs battery**, and only when the bot actually covers a cell — a blocked
  move costs a tick, not fuel. Charging is free, but only while it charges: a topped-up
  bot squatting a pad pays to idle like anyone else.
- **A flat battery is permanent.** The bot becomes an obstacle and its cargo is lost, so
  range planning is not optional.

Episodes end in one of three states, and only one of them is a win:

| Outcome | Meaning |
|---|---|
| `cleared` | every package that spawned was delivered, and none were lost |
| `stalled` | terminal but not clean — work was destroyed, or nobody left can move it |
| `timeout` | hit the tick limit with work outstanding |

An empty queue is *not* enough for `cleared`. A package dropped by a stranded bot is
finished in the same sense a delivered one is, so a fleet that destroys its whole
workload empties the queue on a total failure. Deliveries are what earn the win.

Same spec and seed always replay exactly, which is what makes the comparison mean
anything.

## Layouts

Each one isolates a different failure mode. They are ASCII art in
`fleetbot/core/maze.py` — edit them or add your own, and the parser refuses at import to
build a maze whose stations are not mutually reachable.

| Key | What it tests |
|---|---|
| `warehouse` | rack aisles on a dense grid of cycles; scales to a big fleet |
| `crossdock` | six pickups feeding one dropoff; pure congestion |
| `corridor` | long runs and one charger pair; punishes ignoring range |
| `comb` | dead-end teeth off one spine, no cycles at all; jams naive controllers |

Legend: `#` wall, `.` floor, `P` pickup, `D` dropoff, `C` charger, `B` bot spawn.

## Writing a controller

One method. Take an `Observation`, return an `Action` per bot:

```python
# fleetbot/algorithms/hoarder.py
from ..core.types import Action
from .base import Algorithm, Param, register


@register
class Hoarder(Algorithm):
    key = "hoarder"
    label = "Hoarder"
    description = "Drives east and hopes."
    params = (
        Param("boldness", "Boldness", default=0.5, minimum=0.0, maximum=1.0),
    )

    def act(self, obs):
        return {bot.id: Action.EAST for bot in obs.bots}
```

Dropping that file in `fleetbot/algorithms/` is the entire installation step. The registry
discovers every module in the package at import, so `hoarder` immediately appears in
`main.py list`, in the console's controller picker, and in the comparison — with a slider
for `boldness` rendered from the `Param` declaration. A module that fails to import is
reported in `fleetbot.algorithms.broken` and skipped rather than taking the registry down.

The observation is a frozen snapshot: `obs.bots`, `obs.packages`, `obs.terrain`,
`obs.pickups`/`dropoffs`/`chargers`, plus `obs.grid()` for one flat integer matrix with
bots composited in. The world keeps its mutable state to itself, so a misbehaving
controller cannot corrupt the run it is being measured on. A missing or nonsense action
degrades to `WAIT` instead of a traceback.

Optional hooks: `reset(ctx)` before every episode, `observe(prev, actions, result)` per
tick for learners, and `end_episode(...)` — all called for you by the runner whether or
not you override them. `save`/`load` are yours to call, and the CLI does: `train --out`
writes weights, `run --load` plays them back.

Routing helpers live in `fleetbot/core/nav.py`: `flood()` is a multi-source BFS producing
a distance field, `step_toward()` descends one, `step_to_free()` gets out of the way.

## Shipped controllers

| Key | Approach |
|---|---|
| `random` | uniform actions, but picks and drops when it happens to be standing right. The floor. |
| `greedy` | each bot independently chases the nearest station with work, claims a charging pad before its range runs out. No task coordination. |
| `auction` | one global min-cost assignment per tick so no two bots chase the same target, plus cell reservations so nobody wastes a tick shoving a peer. |
| `qlearning` | tabular Q-learning over a compact per-bot feature encoding. Trainable; starts useless. |

## Comparing them

```
uv run python main.py bench --seeds 5 --layout crossdock
```

Every controller runs the same seeds on the same spec, so only the controller varies:

```
algorithm     deliv  +/-   ticks  latency  e/deliv  conflict bump   strand
auction       12.0   0.0   68     40.5     23.8     0.0      0.0    0.00
greedy        12.0   0.0   73     41.4     24.2     3.2      0.0    0.00
random        0.2    0.4   209    13.4     119.0    3.6      111.2  4.00
qlearning     0.0    0.0   318    0.0      0.0      6.2      92.6   4.00
```

`auction` never conflicts, and it clears every layout faster than `greedy` while burning
less energy per delivery — on `warehouse`, 80 ticks against 110. The gap widens exactly
where the layout stops offering detours: on `comb`, `auction` delivers 11.2 ± 0.4 in 114
ticks while `greedy` manages 9.2 ± 1.5 and hits the 600-tick limit every time, because a
bot that cannot notice a jam sits in it. Coordination is not free — it is just cheaper
than giving way, and `greedy`'s conflict counter is what it costs.

`qlearning` scores zero until it has been trained — press **Train** in the console, or give
the comparison a warm-up budget with `bench --train-episodes N`. 100 episodes on
`crossdock` takes it from 3.9 to 11.7 deliveries per episode, at which point it clears a
held-out seed's full 12 packages in 93 ticks. It still cannot beat the planners: the
encoding is per-bot, so it has no way to represent "the other bot is already going there".

## Command line

```
uv run python main.py list                        layouts, controllers, every knob
uv run python main.py run greedy --render         one episode, printed as ASCII
uv run python main.py bench --seeds 5             compare everything
uv run python main.py bench --train-episodes 40   ...giving learners a warm-up first
uv run python main.py train qlearning -n 300 --out models/q.npz
uv run python main.py run qlearning --load models/q.npz
uv run python main.py serve --port 8000
```

Any world setting is a flag: `--bots 8 --battery-capacity 90 --spawn-rate 0.3
--max-ticks 800 --layout comb`. Values are clamped to a sane range rather than rejected,
and an unrecognised setting is an error instead of a silent default. Controller knobs go
through `--set name=value`.

Set `--spawn-rate` above zero for a continuous workload instead of a fixed batch; the
episode then always runs to the tick limit and throughput is the number to read.

## Console

`uv run python main.py serve` draws the floor as an engineering sheet: live telemetry,
per-bot battery and load, a dispatch log of every pick, delivery, give-way and flat
battery, the controller's own knobs, and a comparison that charts how fast each
controller clears the queue. Space plays and pauses, right arrow steps once, `r` resets.

The HTTP API behind it is small enough to drive yourself — `GET /api/meta`,
`POST /api/session`, `POST /api/session/{id}/step`, `POST /api/benchmark`. Interactive
docs at `/api/docs`.

## Tests

```
uv run pytest
```

The engine tests assert the physical invariants against *every* registered controller,
because the world has to hold regardless of how badly one behaves: one bot per cell, one
cell per tick, never inside a wall, packages conserved, runs reproducible.
