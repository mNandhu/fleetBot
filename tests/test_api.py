"""HTTP contract.

The web console is written against these payload shapes, so a field rename here
breaks the UI silently. FastAPI's ``TestClient`` drives the real app in-process;
no server needs to be running.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fleetbot.server import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="module")
def meta(client):
    response = client.get("/api/meta")
    assert response.status_code == 200
    return response.json()


def open_session(client, **body):
    payload = {
        "algorithm": "greedy",
        "seed": 3,
        "spec": {"layout": "crossdock", "bots": 4, "initial_packages": 8, "max_ticks": 250},
    }
    payload.update(body)
    response = client.post("/api/session", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_meta_publishes_the_documented_vocabulary(meta):
    assert meta["cells"] == {
        "empty": 0, "wall": 1, "bot": 2, "pickup": 3, "dropoff": 4, "charger": 5,
    }
    assert meta["actions"] == {
        "wait": 0, "north": 1, "south": 2, "east": 3, "west": 4,
        "pick": 5, "drop": 6, "charge": 7,
    }
    assert {"cleared", "stalled", "timeout"} <= set(meta["outcomes"])
    assert meta["layouts"] and meta["algorithms"]


def test_layout_payload_matches_its_declared_shape(meta):
    for layout in meta["layouts"]:
        terrain = layout["terrain"]
        assert len(terrain) == layout["rows"]
        assert all(len(row) == layout["cols"] for row in terrain)
        for key in ("spawns", "pickups", "dropoffs", "chargers"):
            assert layout[key], f"{layout['key']} has no {key}"
            assert all(len(cell) == 2 for cell in layout[key])


def test_algorithm_params_are_renderable(meta):
    """The console builds controls straight off this, so every field must be usable."""
    for entry in meta["algorithms"]:
        assert entry["key"] and entry["label"]
        for param in entry["params"]:
            assert param["kind"] in {"number", "integer", "bool"}
            assert param["default"] is not None
            if param["kind"] != "bool":
                assert param["minimum"] is not None and param["maximum"] is not None


def test_session_returns_layout_and_composited_grid(client):
    state = open_session(client)
    assert state["tick"] == 0 and state["done"] is False
    assert state["outcome"] == "running"
    assert "layout" in state, "the static floor ships once, on create"
    assert len(state["bots"]) == 4
    assert len(state["grid"]) == state["layout"]["rows"]
    occupied = {tuple(bot["pos"]) for bot in state["bots"]}
    for r, c in occupied:
        assert state["grid"][r][c] == 2, "bots must read as 2 in the composited grid"


def test_step_omits_the_static_layout_and_the_grid(client):
    state = open_session(client)
    sid = state["session"]
    stepped = client.post(f"/api/session/{sid}/step", json={"ticks": 40}).json()
    assert stepped["advanced"] == 40 and stepped["tick"] == 40
    assert "layout" not in stepped, "terrain is static; do not resend it every tick"
    # The grid is terrain with bots composited in. The console draws bots from
    # `bots[]` over cached terrain, so shipping it once per beat was wire weight
    # nobody read.
    assert "grid" not in stepped
    assert stepped["events"], "40 ticks of four bots should produce something"
    for event in stepped["events"]:
        assert set(event) == {"tick", "kind", "bot", "package", "at", "detail"}
        assert event["kind"] in set(client.get("/api/meta").json()["events"])


def test_episode_reaches_a_named_terminal_state(client):
    state = open_session(client)
    sid = state["session"]
    for _ in range(20):
        state = client.post(f"/api/session/{sid}/step", json={"ticks": 100}).json()
        if state["done"]:
            break
    assert state["done"], "greedy should finish crossdock well inside the tick budget"
    assert state["outcome"] in {"cleared", "stalled", "timeout"}
    assert state["outcome"] != "running"
    idle = client.post(f"/api/session/{sid}/step", json={"ticks": 5}).json()
    assert idle["advanced"] == 0, "stepping a finished episode must be a no-op"


def test_reset_rewinds_and_can_change_seed(client):
    sid = open_session(client)["session"]
    client.post(f"/api/session/{sid}/step", json={"ticks": 25})
    reset = client.post(f"/api/session/{sid}/reset", json={"seed": 11}).json()
    assert reset["tick"] == 0 and reset["seed"] == 11
    assert reset["metrics"]["delivered"] == 0
    assert "layout" in reset


def test_parameters_are_clamped_not_rejected(client):
    """The console can send an out-of-range knob; the server should tame it."""
    state = open_session(client, algorithm="greedy", params={"reserve_steps": 9999})
    assert state["params"]["reserve_steps"] <= 40


def test_bad_input_explains_itself(client):
    unknown = client.post("/api/session", json={"algorithm": "nope"})
    assert unknown.status_code == 400
    assert "unknown algorithm" in unknown.json()["detail"]
    assert '"' not in unknown.json()["detail"], "KeyError quoting leaked into the body"

    bad_layout = client.post("/api/session", json={"spec": {"layout": "nope"}})
    assert bad_layout.status_code == 400

    missing = client.get("/api/session/deadbeef")
    assert missing.status_code == 404
    assert "create a new one" in missing.json()["detail"]

    sid = open_session(client)["session"]
    assert client.post(f"/api/session/{sid}/step", json={"ticks": 0}).status_code == 422
    assert client.post(f"/api/session/{sid}/step", json={"ticks": 10_000}).status_code == 422

    unknown_setting = client.post("/api/session", json={"spec": {"max_tick": 10}})
    assert unknown_setting.status_code == 400, "a typo'd setting used to run the default"
    assert "unknown world setting" in unknown_setting.json()["detail"]


def test_session_can_be_closed(client):
    sid = open_session(client)["session"]
    assert client.delete(f"/api/session/{sid}").json() == {"closed": True}
    assert client.get(f"/api/session/{sid}").status_code == 404


def test_benchmark_compares_every_algorithm_on_equal_footing(client):
    response = client.post("/api/benchmark", json={
        "algorithms": [],
        "seeds": 2,
        "spec": {"layout": "crossdock", "bots": 4, "initial_packages": 8, "max_ticks": 200},
    })
    assert response.status_code == 200, response.text
    body = response.json()
    rows = body["rows"]
    assert len(rows) == len(client.get("/api/meta").json()["algorithms"])
    for row in rows:
        assert row["episodes"] == 2
        assert len(row["timeline"]) == body["spec"]["max_ticks"] + 1
        assert row["timeline"] == sorted(row["timeline"]), "deliveries never decrease"
    assert [r["delivered"] for r in rows] == sorted(
        (r["delivered"] for r in rows), reverse=True
    ), "rows arrive best-first"


def test_training_improves_the_session_controller(client):
    """Training must stick to the live agent, not fit a model and drop it."""
    state = open_session(client, algorithm="qlearning", params={})
    sid = state["session"]
    response = client.post(f"/api/session/{sid}/train", json={"episodes": 60})
    assert response.status_code == 200, response.text
    body = response.json()

    curve = body["training"]["curve"]
    assert len(curve) == 60
    early = sum(curve[:15]) / 15
    late = sum(curve[-15:]) / 15
    assert late > early, f"no learning: {early:.2f} -> {late:.2f}"

    # Training rewinds the episode so the trained policy can be watched.
    assert body["tick"] == 0 and body["outcome"] == "running"
    assert body["metrics"]["delivered"] == 0
    assert "layout" in body

    # And the retained policy must actually perform on the untouched live seed.
    played = body
    for _ in range(6):
        played = client.post(f"/api/session/{sid}/step", json={"ticks": 200}).json()
        if played["done"]:
            break
    assert played["metrics"]["delivered"] > 0, "trained agent delivered nothing"


def test_training_a_non_learner_is_refused(client):
    sid = open_session(client, algorithm="greedy")["session"]
    refused = client.post(f"/api/session/{sid}/train", json={"episodes": 5})
    assert refused.status_code == 400
    assert "nothing to train" in refused.json()["detail"]


def test_benchmark_can_pretrain_learners(client):
    """A learner measured untrained scores zero, which says nothing useful."""
    body = {
        "algorithms": ["qlearning"],
        "seeds": 2,
        "spec": {"layout": "crossdock", "bots": 4, "initial_packages": 8, "max_ticks": 200},
    }
    cold = client.post("/api/benchmark", json={**body, "train_episodes": 0}).json()
    warm = client.post("/api/benchmark", json={**body, "train_episodes": 120}).json()
    assert warm["rows"][0]["delivered"] > cold["rows"][0]["delivered"]


def test_console_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "fleetbot" in page.text.lower()
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/style.css").status_code == 200


def test_meta_publishes_the_synchronous_work_budget(meta):
    """The console derives its episode ceilings from this. Hardcoded client-side
    they drifted, and it offered a training run the server then rejected."""
    assert isinstance(meta["max_work_ticks"], int) and meta["max_work_ticks"] > 0


def test_reset_rejects_a_bad_seed_and_leaves_the_session_usable(client):
    """numpy's rng refuses a negative seed, which reached the client as a 500."""
    sid = open_session(client)["session"]
    bad = client.post(f"/api/session/{sid}/reset", json={"seed": -1})
    assert bad.status_code == 400, "an unhandled ValueError used to be a 500"

    survived = client.post(f"/api/session/{sid}/step", json={"ticks": 1})
    assert survived.status_code == 200 and survived.json()["advanced"] == 1
    assert client.post(f"/api/session/{sid}/reset", json={"seed": 7}).json()["seed"] == 7


def test_unbounded_synchronous_work_is_refused(client, meta):
    """Both endpoints run a whole experiment inside one request, so the cost has
    to be rejected up front: a timeout would answer the client while the run kept
    going, pinning a worker with nothing able to cancel it."""
    budget = meta["max_work_ticks"]
    sid = open_session(client, algorithm="qlearning",
                       spec={"layout": "crossdock", "max_ticks": 20_000})["session"]
    over = client.post(f"/api/session/{sid}/train", json={"episodes": 600})
    assert over.status_code == 400
    assert str(budget) in over.json()["detail"], "the message must name the budget"

    huge = client.post("/api/benchmark", json={
        "algorithms": ["greedy"],
        "seeds": 20,
        "spec": {"layout": "crossdock", "max_ticks": 20_000},
    })
    assert huge.status_code == 400
    assert str(budget) in huge.json()["detail"]

    # A request inside the budget is untouched.
    fine = client.post("/api/benchmark", json={
        "algorithms": ["greedy"], "seeds": 2,
        "spec": {"layout": "crossdock", "max_ticks": 200},
    })
    assert fine.status_code == 200 and len(fine.json()["rows"]) == 1


def test_abandoned_sessions_are_evicted(client):
    """A browser reload orphans a session with no signal the server can see, and
    each one pinned a whole World. 50 POSTs used to leave 50 worlds resident.

    Last in the module on purpose: it deliberately evicts every session above.
    """
    from fleetbot import server

    first = open_session(client)["session"]
    assert client.get(f"/api/session/{first}").status_code == 200
    for _ in range(server.MAX_SESSIONS + 2):
        open_session(client)

    assert len(server._SESSIONS) <= server.MAX_SESSIONS
    assert client.get(f"/api/session/{first}").status_code == 404
    assert "create a new one" in client.get(f"/api/session/{first}").json()["detail"]
