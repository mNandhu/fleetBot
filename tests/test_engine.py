"""Engine contracts.

Every assertion here corresponds to something that actually broke while the
simulator was being built, so these are regression guards rather than coverage
padding. The physical invariants are checked against every registered algorithm,
because the world has to hold regardless of how badly a controller behaves.
"""

from __future__ import annotations

import numpy as np
import pytest

from fleetbot.algorithms import broken, catalogue, create
from fleetbot.core.maze import LAYOUTS
from fleetbot.core.nav import UNREACHABLE, flood
from fleetbot.core.types import Action, Cell, EventKind, Outcome, WorldSpec
from fleetbot.core.world import World

ALGORITHMS = sorted(entry["key"] for entry in catalogue())
LAYOUT_KEYS = sorted(LAYOUTS)


def play(algorithm: str, layout: str = "warehouse", seed: int = 0, **overrides):
    """Run one episode to termination and hand back the world plus a tick log."""
    spec = WorldSpec(layout=layout, bots=4, initial_packages=8, max_ticks=250, **overrides)
    world = World(spec, seed)
    agent = create(algorithm)
    agent.reset(world.context())
    frames = []
    while not world.done:
        obs = world.observe()
        actions = dict(agent.act(obs))
        world.step(actions)
        frames.append((actions, [bot.pos for bot in world.bots]))
    # Guard against a vacuous pass: every caller below loops over these frames,
    # so an episode that somehow ran zero ticks would satisfy all of them.
    assert len(frames) > 5, f"{algorithm} on {layout} produced only {len(frames)} ticks"
    assert world.metrics.spawned > 0
    return world, frames


def test_every_algorithm_module_imports():
    """A controller that fails to import is skipped, not silently missing."""
    assert not broken, f"algorithm modules failed to import: {broken}"
    assert ALGORITHMS, "no algorithms registered"


@pytest.mark.parametrize("key", LAYOUT_KEYS)
def test_layout_stations_are_mutually_reachable(key):
    """A walled-off station caps every score and reads as a bad algorithm."""
    layout = LAYOUTS[key]
    field = flood(layout.terrain, layout.spawns)
    for label, cells in (
        ("pickup", layout.pickups),
        ("dropoff", layout.dropoffs),
        ("charger", layout.chargers),
    ):
        for cell in cells:
            assert field[cell] != UNREACHABLE, f"{key}: {label} {cell} unreachable from spawn"


@pytest.mark.parametrize("key", LAYOUT_KEYS)
def test_layout_border_is_sealed(key):
    """Ragged ASCII rows used to pad out to open floor and leak the border."""
    terrain = LAYOUTS[key].terrain
    assert (terrain[0, :] == Cell.WALL).all()
    assert (terrain[-1, :] == Cell.WALL).all()
    assert (terrain[:, 0] == Cell.WALL).all()
    assert (terrain[:, -1] == Cell.WALL).all()


@pytest.mark.parametrize("key", ALGORITHMS)
def test_physical_invariants_hold(key):
    """One bot per cell, one cell per tick, never inside a wall.

    The world owns these, so no controller can violate them however it misbehaves.
    """
    world, frames = play(key, layout="crossdock", seed=1)
    previous = None
    for _, positions in frames:
        assert len(set(positions)) == len(positions), "two bots occupied one cell"
        for pos in positions:
            assert world.layout.terrain[pos] != Cell.WALL, "bot inside a wall"
        if previous is not None:
            for before, after in zip(previous, positions):
                steps = abs(before[0] - after[0]) + abs(before[1] - after[1])
                assert steps <= 1, f"bot teleported {before} -> {after}"
        previous = positions


@pytest.mark.parametrize("key", ALGORITHMS)
def test_every_bot_gets_an_action(key):
    """A missing action silently becomes WAIT and hides a planner bug."""
    world, frames = play(key, layout="warehouse", seed=2)
    ids = {bot.id for bot in world.bots}
    for actions, _ in frames:
        assert set(actions) >= ids, f"{key} returned no action for {ids - set(actions)}"
        for value in actions.values():
            assert Action(value) in Action


@pytest.mark.parametrize("key", ALGORITHMS)
def test_runs_are_reproducible(key):
    """Same spec and seed must replay exactly, or benchmarks mean nothing."""
    first, _ = play(key, layout="corridor", seed=7)
    second, _ = play(key, layout="corridor", seed=7)
    assert first.metrics.as_dict() == second.metrics.as_dict()
    assert [b.pos for b in first.bots] == [b.pos for b in second.bots]


@pytest.mark.parametrize("key", ALGORITHMS)
def test_packages_are_conserved(key):
    """Every package spawned is delivered, lost, waiting or riding a bot."""
    world, _ = play(key, layout="crossdock", seed=3)
    delivered = sum(1 for p in world.packages if p.delivered_tick is not None)
    lost = sum(1 for p in world.packages if p.lost)
    assert delivered == world.metrics.delivered
    assert lost == world.metrics.lost
    assert delivered + lost + world.pending + world.in_transit == world.metrics.spawned


def test_blocked_move_costs_idle_not_move():
    """Billing full fuel for a rejected move turned every jam into a death spiral."""
    spec = WorldSpec(layout="corridor", bots=1, initial_packages=0, move_cost=5.0,
                     idle_cost=0.1, max_ticks=50)
    world = World(spec, 0)
    bot = world.bots[0]
    # Face the bot at a wall so the move is guaranteed to be rejected.
    walls = [
        action
        for action, (dr, dc) in ((Action.NORTH, (-1, 0)), (Action.SOUTH, (1, 0)),
                                 (Action.EAST, (0, 1)), (Action.WEST, (0, -1)))
        if world.layout.terrain[bot.pos[0] + dr, bot.pos[1] + dc] == Cell.WALL
    ]
    assert walls, "expected a wall beside the spawn"
    before = bot.battery
    world.step({bot.id: walls[0]})
    assert world.metrics.bumps == 1
    assert before - world.bots[0].battery == pytest.approx(spec.idle_cost)


def test_successful_move_costs_move_cost():
    spec = WorldSpec(layout="crossdock", bots=1, initial_packages=0, move_cost=3.0,
                     idle_cost=0.1, max_ticks=50)
    world = World(spec, 0)
    bot = world.bots[0]
    open_moves = [
        action
        for action, (dr, dc) in ((Action.NORTH, (-1, 0)), (Action.SOUTH, (1, 0)),
                                 (Action.EAST, (0, 1)), (Action.WEST, (0, -1)))
        if world.layout.terrain[bot.pos[0] + dr, bot.pos[1] + dc] != Cell.WALL
    ]
    before = bot.battery
    world.step({bot.id: open_moves[0]})
    assert before - world.bots[0].battery == pytest.approx(spec.move_cost)


def test_conflict_priority_favours_the_longest_blocked_bot():
    """Lowest-id-always-wins let an oscillating bot starve its neighbour to death."""
    spec = WorldSpec(layout="corridor", bots=2, initial_packages=0, max_ticks=50)
    world = World(spec, 0)
    low, high = world.bots
    # Put them side by side in a corridor row, both reaching for the same cell.
    low.pos, high.pos = (1, 3), (1, 5)
    high.stall = 9
    world.step({low.id: Action.EAST, high.id: Action.WEST})
    assert world.bots[1].pos == (1, 4), "the longest-blocked bot should win the cell"
    assert world.bots[0].pos == (1, 3)


def test_head_on_swap_is_rejected():
    """Without this rule two bots tunnel straight through each other."""
    spec = WorldSpec(layout="corridor", bots=2, initial_packages=0, max_ticks=50)
    world = World(spec, 0)
    a, b = world.bots
    a.pos, b.pos = (1, 3), (1, 4)
    world.step({a.id: Action.EAST, b.id: Action.WEST})
    assert (world.bots[0].pos, world.bots[1].pos) == ((1, 3), (1, 4))


def test_flat_battery_strands_the_bot_and_loses_its_cargo():
    spec = WorldSpec(layout="crossdock", bots=1, initial_packages=1,
                     battery_capacity=1.0, move_cost=1.0, max_ticks=50)
    world = World(spec, 0)
    bot = world.bots[0]
    package = world.packages[0]
    bot.pos = package.origin
    world.step({bot.id: Action.PICK})
    assert world.bots[0].carrying == package.id
    world.step({bot.id: Action.NORTH})
    assert world.bots[0].stranded
    assert world.metrics.lost == 1
    assert world.packages[0].lost


def test_outcome_distinguishes_a_cleared_queue_from_a_dead_fleet():
    """``truncated`` alone scored a self-stranded fleet as a clean win."""
    cleared, _ = play("greedy", layout="crossdock", seed=1)
    assert cleared.done and cleared.outcome == Outcome.CLEARED
    assert cleared.pending == 0 and cleared.in_transit == 0

    spec = WorldSpec(layout="crossdock", bots=2, initial_packages=6,
                     battery_capacity=2.0, max_ticks=200)
    dead = World(spec, 0)
    while not dead.done:
        dead.step({bot.id: Action.NORTH for bot in dead.bots})
    assert dead.outcome == Outcome.STALLED
    assert not dead.truncated, "a dead fleet is terminal, not a time limit"

    idle = World(WorldSpec(layout="crossdock", bots=2, initial_packages=6, max_ticks=12), 0)
    while not idle.done:
        idle.step({})
    assert idle.outcome == Outcome.TIMEOUT and idle.truncated


def test_grid_overlays_bots_without_losing_terrain():
    """The documented cell mapping: bots read as 2 over untouched terrain."""
    world = World(WorldSpec(layout="warehouse", bots=4), 0)
    grid = world.grid()
    terrain = np.asarray(world.layout.terrain)
    assert all(grid[bot.pos] == Cell.BOT for bot in world.bots)
    assert (grid == Cell.WALL).sum() == (terrain == Cell.WALL).sum()
    assert set(np.unique(grid)) <= {int(cell) for cell in Cell}
    # Terrain itself must be immutable: algorithms receive it directly.
    with pytest.raises(ValueError):
        world.layout.terrain[0, 0] = Cell.EMPTY


def test_observation_hides_world_state_from_algorithms():
    world = World(WorldSpec(layout="crossdock", bots=2), 0)
    obs = world.observe()
    obs.bots[0].pos  # frozen view, mutation must fail
    with pytest.raises(Exception):
        obs.bots[0].pos = (0, 0)  # type: ignore[misc]


def test_world_tolerates_a_broken_controller():
    """Garbage in an action mapping degrades to WAIT instead of a traceback."""
    world = World(WorldSpec(layout="crossdock", bots=2, initial_packages=2), 0)
    result = world.step({0: 999, 1: "nonsense", 7: Action.NORTH})  # type: ignore[dict-item]
    assert not result.done
    assert world.tick == 1


def test_spawn_rate_keeps_feeding_work():
    spec = WorldSpec(layout="warehouse", bots=3, initial_packages=2,
                     spawn_rate=0.5, max_ticks=80)
    world = World(spec, 0)
    agent = create("greedy")
    agent.reset(world.context())
    while not world.done:
        world.step(agent.act(world.observe()))
    assert world.metrics.spawned > spec.initial_packages
    assert world.outcome == Outcome.TIMEOUT


def test_bots_beyond_spawn_pads_still_fit():
    """Asking for more bots than pads spills onto free floor rather than raising."""
    layout = LAYOUTS["corridor"]
    world = World(WorldSpec(layout="corridor", bots=len(layout.spawns) + 3), 0)
    assert len({bot.pos for bot in world.bots}) == len(world.bots)


def test_fleet_larger_than_the_grid_is_rejected():
    with pytest.raises(ValueError, match="room for"):
        World(WorldSpec(layout="comb", bots=500), 0)


def test_cleared_requires_deliveries_not_just_an_empty_queue():
    """A dropped package is ``done`` too, so destroying the workload emptied the
    queue and the episode reported a clean win with nothing delivered."""
    spec = WorldSpec(layout="crossdock", bots=2, initial_packages=1,
                     battery_capacity=50.0, move_cost=1.0, max_ticks=200)
    world = World(spec, 0)
    doomed, alive = world.bots
    doomed.pos = world.packages[0].origin
    world.step({doomed.id: Action.PICK})
    doomed.battery = 0.5  # one move from flat, with the only package aboard
    world.step({doomed.id: Action.NORTH})

    assert world.done and world.metrics.lost == 1 and world.metrics.delivered == 0
    assert not world.bots[alive.id].stranded, "the rest of the fleet is still alive"
    assert world.outcome == Outcome.STALLED


def test_a_queue_cleared_on_the_final_tick_is_not_a_timeout():
    """The clock used to be tested first, so a run that succeeded on its last
    tick was scored a failure."""
    world = World(WorldSpec(layout="crossdock", bots=1, initial_packages=1, max_ticks=2), 0)
    bot = world.bots[0]
    bot.pos = world.packages[0].origin
    world.step({bot.id: Action.PICK})
    bot.pos = world.layout.dropoffs[0]
    world.step({bot.id: Action.DROP})

    assert world.tick == world.spec.max_ticks
    assert world.metrics.delivered == 1 and world.pending == 0
    assert world.outcome == Outcome.CLEARED
    assert not world.truncated


def test_an_empty_workload_is_not_a_clean_win():
    """``all()`` over no packages is true, so having nothing to do read as a win."""
    world = World(WorldSpec(layout="crossdock", bots=2, initial_packages=0, max_ticks=20), 0)
    while not world.done:
        world.step({})
    assert world.metrics.spawned == 0 and world.metrics.delivered == 0
    assert world.outcome == Outcome.STALLED


def test_an_empty_fleet_cannot_clear_anything():
    """``all()`` over no bots is true as well; the work is simply unmovable."""
    world = World(WorldSpec(layout="crossdock", bots=0, initial_packages=4, max_ticks=20), 0)
    world.step({})
    assert world.pending == 4 and world.outcome == Outcome.STALLED


def test_charging_is_free_only_when_it_charges():
    """A topped-up bot rode free forever, which made ``idle_cost`` escapable and
    ``energy_per_delivery`` -- the number controllers are compared on -- gameable."""
    spec = WorldSpec(layout="crossdock", bots=1, initial_packages=1,
                     idle_cost=0.5, charge_rate=14.0, max_ticks=50)
    world = World(spec, 0)
    bot = world.bots[0]
    bot.pos = world.layout.chargers[0]
    assert bot.battery == bot.capacity, "already full, so CHARGE cannot do anything"

    result = world.step({bot.id: Action.CHARGE})
    assert world.metrics.energy_used == pytest.approx(spec.idle_cost)
    assert not [e for e in result.events if e.kind is EventKind.CHARGED], "no '+0' in the log"
    assert world.metrics.charge_ticks == 0

    # Drained, the same action is free and does restore charge.
    world.bots[0].battery = 10.0
    result = world.step({bot.id: Action.CHARGE})
    assert world.bots[0].battery == pytest.approx(24.0)
    assert world.metrics.energy_used == pytest.approx(spec.idle_cost), "charging bills nothing"
    charged = [e for e in result.events if e.kind is EventKind.CHARGED]
    assert [e.detail for e in charged] == ["+14.0"]


def test_spec_validation_clamps_and_rejects():
    """``from_dict`` is the only gate between a JSON body and the simulator."""
    tame = WorldSpec.from_dict({"move_cost": -5.0, "max_ticks": 10 ** 9, "bots": 0})
    assert tame.move_cost == 0.0, "a negative cost made moving charge the battery"
    assert tame.max_ticks == 20_000, "an unbounded episode is an unbounded request"
    assert tame.bots >= 1, "a fleet of none has no episode to run"

    with pytest.raises(ValueError, match="unknown world setting"):
        WorldSpec.from_dict({"max_tick": 10})  # a typo that silently did nothing
    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="finite"):
            WorldSpec.from_dict({"battery_capacity": bad})
    with pytest.raises(ValueError, match="must be a number"):
        WorldSpec.from_dict({"idle_cost": "cheap"})

    assert WorldSpec.from_dict(None) == WorldSpec()
    assert WorldSpec.from_dict({"layout": "comb"}).layout == "comb"


def test_bool_parameters_can_be_switched_off():
    """Every CLI ``--set`` value is a string and ``bool("false")`` is True, so a
    bool knob could not be turned off from the command line at all."""
    for falsey in ("false", "FALSE", "0", "no", "off", ""):
        assert create("greedy", {"park_when_idle": falsey}).config["park_when_idle"] is False
    for truthy in ("true", "1", "yes"):
        assert create("greedy", {"park_when_idle": truthy}).config["park_when_idle"] is True


def test_a_bad_parameter_value_names_the_parameter():
    with pytest.raises(ValueError, match="reserve_steps"):
        create("greedy", {"reserve_steps": "lots"})
    # Out of range still clamps rather than raising: that contract is unchanged.
    assert create("greedy", {"reserve_steps": 9999}).config["reserve_steps"] == 40
    # Integer knobs go via float, because int("6.0") is a ValueError.
    assert create("greedy", {"reserve_steps": "6.0"}).config["reserve_steps"] == 6


def test_snapshot_can_omit_the_composited_grid():
    """The grid is terrain plus bot positions, re-serialised every tick for a
    client that already holds the floor."""
    world = World(WorldSpec(layout="crossdock", bots=2), 0)
    full = world.snapshot()
    lean = world.snapshot(include_grid=False)
    assert set(full) - set(lean) == {"grid"}, "only the grid is optional"
    assert full["grid"][world.bots[0].pos[0]][world.bots[0].pos[1]] == Cell.BOT
