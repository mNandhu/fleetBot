"""HTTP surface for the web console.

Deliberately thin: sessions hold a :class:`World` plus an :class:`Algorithm`, and
every endpoint is a small translation between JSON and the core types. All the
interesting behaviour lives in :mod:`fleetbot.core` and :mod:`fleetbot.runner`,
so the simulator stays fully usable without ever starting a server.

Payload shapes are documented on each handler; the frontend depends only on
those.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .algorithms import Algorithm, catalogue, create, get
from .core.maze import LAYOUTS
from .core.types import Action, Cell, EventKind, Outcome, WorldSpec
from .core.world import World
from .runner import TRAIN_SEED_BASE, benchmark, train

WEB_ROOT = Path(__file__).parent / "web"
MAX_STEPS_PER_CALL = 200
MAX_BENCH_SEEDS = 20
MAX_TRAIN_EPISODES = 600
EVENT_LOG_LIMIT = 400

#: Live sessions are capped and aged out. A browser reload orphans its session
#: with no client-side signal: the console does issue ``DELETE`` on unload now,
#: but a closed laptop lid, a killed tab or a dropped network never will, so the
#: server cannot treat ``DELETE`` as the only exit. Each orphan pins a whole
#: :class:`World`, a 400-entry event log and -- for ``qlearning`` -- a trained
#: Q-table, which is how 50 POSTs used to leave 50 live worlds resident.
MAX_SESSIONS = 24
SESSION_TTL_SECONDS = 1800

#: Synchronous work budget, in episode-ticks, for the two endpoints that run a
#: whole experiment inside a single request. Measured cost is ~0.5-1.1ms per
#: episode-tick, so this is a minute-ish ceiling. It is counted in ticks rather
#: than enforced as a wall-clock timeout because both endpoints are synchronous:
#: a timeout would answer the client while the run kept going, leaving a
#: half-finished experiment pinning a threadpool worker with nothing able to
#: cancel it. Rejecting the request up front is the only honest bound.
MAX_WORK_TICKS = 60_000


# -- session ------------------------------------------------------------------


@dataclass(slots=True)
class Session:
    """One live simulation the browser is driving."""

    id: str
    world: World
    algorithm: Algorithm
    algorithm_key: str
    params: dict[str, Any]
    seed: int
    #: ``time.monotonic()`` of the last access, refreshed by :func:`_session`.
    touched: float = field(default_factory=time.monotonic)
    log: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self) -> None:
        """Reset the world and hand the algorithm a fresh episode context."""
        self.world.reset(self.seed)
        self.algorithm.reset(self.world.context())
        self.log.clear()

    def state(self, include_terrain: bool = False) -> dict:
        """Current world state. The static payloads ship only on demand.

        ``layout`` and ``grid`` are both gated on ``include_terrain``. The grid is
        a composite of static terrain plus current bot positions, and the console
        draws bots from ``bots[]`` over terrain it cached when the session opened,
        so on the step path -- one request per 190ms -- a full rows x cols integer
        grid is wire weight nobody ever reads.
        """
        payload = self.world.snapshot(include_grid=include_terrain)
        payload["session"] = self.id
        payload["algorithm"] = self.algorithm_key
        payload["seed"] = self.seed
        payload["params"] = self.params
        payload["spec"] = self.world.spec.as_dict()
        if include_terrain:
            payload["layout"] = self.world.layout.as_dict()
        return payload


_SESSIONS: dict[str, Session] = {}
_SESSIONS_LOCK = threading.Lock()


def _detail(exc: Exception) -> str:
    """Readable message for an error body.

    ``str()`` on a ``KeyError`` wraps the message in its own quotes, which leaked
    into responses as ``"'unknown algorithm ...'"``. Unwrap it.
    """
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def _session(session_id: str) -> Session:
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(session_id)
        if session is not None:
            # Any access counts as use, so a session being watched tick by tick
            # never ages out from underneath its own browser.
            session.touched = time.monotonic()
    if session is None:
        raise HTTPException(status_code=404, detail="session not found; create a new one")
    return session


def _evict_locked() -> None:
    """Make room for one new session. Caller must hold :data:`_SESSIONS_LOCK`.

    TTL first, then the hard cap. Expiry alone cannot bound memory, because
    thirty reloads inside half an hour are all "fresh"; the cap alone would start
    evicting while genuinely dead sessions sat resident under the limit forever.
    The victim is chosen on ``touched`` rather than creation order, so a long
    session someone is still stepping outlives a newer one nobody polls.
    """
    now = time.monotonic()
    for session_id in [
        sid for sid, session in _SESSIONS.items() if now - session.touched > SESSION_TTL_SECONDS
    ]:
        del _SESSIONS[session_id]
    while len(_SESSIONS) >= MAX_SESSIONS:
        del _SESSIONS[min(_SESSIONS, key=lambda sid: _SESSIONS[sid].touched)]


# -- request bodies -----------------------------------------------------------


class SessionRequest(BaseModel):
    algorithm: str = "greedy"
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    spec: dict[str, Any] = Field(default_factory=dict)


class StepRequest(BaseModel):
    ticks: int = Field(default=1, ge=1, le=MAX_STEPS_PER_CALL)


class ResetRequest(BaseModel):
    seed: int | None = None


class BenchmarkRequest(BaseModel):
    algorithms: list[str] = Field(default_factory=list)
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    seeds: int = Field(default=5, ge=1, le=MAX_BENCH_SEEDS)
    spec: dict[str, Any] = Field(default_factory=dict)
    #: Learning episodes granted to each trainable controller before measuring.
    train_episodes: int = Field(default=0, ge=0, le=MAX_TRAIN_EPISODES)


class SessionTrainRequest(BaseModel):
    episodes: int = Field(default=120, ge=1, le=MAX_TRAIN_EPISODES)


# -- app ----------------------------------------------------------------------


def create_app() -> FastAPI:
    app = FastAPI(title="fleetbot", version="0.1.0", docs_url="/api/docs")

    @app.get("/api/meta")
    def meta() -> dict:
        """Static vocabulary the frontend needs: cell codes, layouts, algorithms."""
        return {
            "cells": {cell.name.lower(): int(cell) for cell in Cell},
            "actions": {action.name.lower(): int(action) for action in Action},
            "events": [str(kind) for kind in EventKind],
            "outcomes": [str(outcome) for outcome in Outcome],
            "layouts": [layout.as_dict() for layout in LAYOUTS.values()],
            "algorithms": catalogue(),
            "spec": WorldSpec().as_dict(),
            # Published so the console can derive its own episode ceilings
            # instead of hardcoding them. The budget is in episode-ticks, so the
            # ceiling depends on the spec's `max_ticks` and cannot live in the
            # client: it used to offer a 300-episode training run that this
            # endpoint would then reject as over budget.
            "max_work_ticks": MAX_WORK_TICKS,
        }

    @app.post("/api/session")
    def open_session(body: SessionRequest) -> dict:
        """Create a session. Response includes ``layout`` for the static render."""
        try:
            # ``from_dict`` validates and rejects unknown keys, so it belongs inside
            # the same 400 wrapper as the rest of the construction: a typo'd spec
            # field is a client mistake, not a server fault.
            spec = WorldSpec.from_dict(body.spec)
            if spec.layout not in LAYOUTS:
                raise HTTPException(status_code=400, detail=f"unknown layout {spec.layout!r}")
            algorithm = create(body.algorithm, body.params)
            world = World(spec, body.seed)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=_detail(exc)) from exc

        session = Session(
            id=uuid.uuid4().hex[:12],
            world=world,
            algorithm=algorithm,
            algorithm_key=body.algorithm,
            params=dict(algorithm.config),
            seed=body.seed,
        )
        session.start()
        with _SESSIONS_LOCK:
            _evict_locked()
            _SESSIONS[session.id] = session
        return session.state(include_terrain=True)

    @app.get("/api/session/{session_id}")
    def read_session(session_id: str) -> dict:
        session = _session(session_id)
        with session.lock:
            return session.state(include_terrain=True)

    @app.post("/api/session/{session_id}/step")
    def step_session(session_id: str, body: StepRequest) -> dict:
        """Advance up to ``ticks`` ticks, stopping early if the episode ends.

        Returns the state after the last tick plus every event produced along the
        way, so a fast-forward never silently drops log entries.
        """
        session = _session(session_id)
        with session.lock:
            events: list[dict] = []
            advanced = 0
            for _ in range(body.ticks):
                if session.world.done:
                    break
                obs = session.world.observe()
                actions = dict(session.algorithm.act(obs))
                result = session.world.step(actions)
                session.algorithm.observe(obs, actions, result)
                events.extend(event.as_dict() for event in result.events)
                advanced += 1
            if session.world.done and advanced:
                session.algorithm.end_episode(
                    session.world.observe(), session.world.metrics.as_dict()
                )
            session.log.extend(events)
            del session.log[:-EVENT_LOG_LIMIT]
            payload = session.state()
            payload["events"] = events
            payload["advanced"] = advanced
            return payload

    @app.post("/api/session/{session_id}/reset")
    def reset_session(session_id: str, body: ResetRequest) -> dict:
        session = _session(session_id)
        with session.lock:
            previous = session.seed
            if body.seed is not None:
                session.seed = body.seed
            try:
                session.start()
            except (KeyError, ValueError) as exc:
                # Restore rather than pre-validate. A bad seed is only rejected deep
                # inside ``numpy.random.default_rng``, so re-deriving that rule here
                # would be a second copy of it that drifts; and ``World.reset``
                # assigns its ``seed`` before building the generator, so a failed
                # reset leaves *both* seeds poisoned. Replaying ``start()`` on the
                # old seed is the only thing that puts the session back on a world
                # the client can keep stepping. ``-1`` used to surface as a 500 and
                # a dead session.
                session.seed = previous
                session.start()
                raise HTTPException(status_code=400, detail=_detail(exc)) from exc
            return session.state(include_terrain=True)

    @app.post("/api/session/{session_id}/train")
    def train_session(session_id: str, body: SessionTrainRequest) -> dict:
        """Train *this session's* controller, then rewind so you can watch it.

        Training happens on its own throwaway world seeded from
        :data:`fleetbot.runner.TRAIN_SEED_BASE`, so the policy never sees the seed
        it is about to be judged on and the live episode is left alone. The trained
        state stays on the session's algorithm instance, which is the whole point:
        a train endpoint that discards the model it just fitted is theatre.
        """
        session = _session(session_id)
        with session.lock:
            if not type(session.algorithm).trainable:
                raise HTTPException(
                    status_code=400,
                    detail=f"{session.algorithm_key!r} has nothing to train",
                )
            requested = session.world.spec.max_ticks * body.episodes
            if requested > MAX_WORK_TICKS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{body.episodes} episodes at max_ticks={session.world.spec.max_ticks} "
                        f"is up to {requested} episode-ticks, over the {MAX_WORK_TICKS} budget "
                        "for one synchronous request; lower episodes, or open a session with a "
                        "smaller max_ticks"
                    ),
                )
            history = train(
                session.algorithm,
                spec=session.world.spec,
                episodes=body.episodes,
                seed=TRAIN_SEED_BASE,
            )
            session.start()
            payload = session.state(include_terrain=True)
            payload["training"] = {
                "episodes": body.episodes,
                "curve": [r.metrics.delivered for r in history],
                "latency_curve": [round(r.metrics.mean_latency, 2) for r in history],
            }
            return payload

    @app.delete("/api/session/{session_id}")
    def close_session(session_id: str) -> dict:
        with _SESSIONS_LOCK:
            existed = _SESSIONS.pop(session_id, None) is not None
        return {"closed": existed}

    @app.post("/api/benchmark")
    def run_benchmark(body: BenchmarkRequest) -> dict:
        """Run every listed algorithm over seeds ``0..n-1`` on one spec.

        Every algorithm sees identical worlds, so the rows are directly comparable.
        """
        keys = body.algorithms or [entry["key"] for entry in catalogue()]
        try:
            # See ``open_session``: spec validation failures are 400s, not 500s.
            spec = WorldSpec.from_dict(body.spec)
            entries = [(key, body.params.get(key, {})) for key in keys]
            # Budget check before any work: every measured episode runs to at most
            # ``max_ticks``, and each trainable controller additionally burns
            # ``train_episodes`` of them. ``get`` also rejects an unknown key here,
            # which the wrapper below turns into the same 400 ``benchmark`` would.
            trainable_count = sum(1 for key in keys if get(key).trainable)
            requested = spec.max_ticks * (
                len(keys) * body.seeds + body.train_episodes * trainable_count
            )
            if requested > MAX_WORK_TICKS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{len(keys)} algorithms x {body.seeds} seeds "
                        f"(+{body.train_episodes} training episodes for {trainable_count}) "
                        f"at max_ticks={spec.max_ticks} is up to {requested} episode-ticks, "
                        f"over the {MAX_WORK_TICKS} budget for one synchronous request; "
                        "lower seeds, train_episodes, max_ticks, or the algorithm list"
                    ),
                )
            rows = benchmark(
                entries,
                spec=spec,
                seeds=range(body.seeds),
                train_episodes=body.train_episodes,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=_detail(exc)) from exc
        return {
            "spec": spec.as_dict(),
            "seeds": body.seeds,
            "rows": [row.as_dict() for row in rows],
        }

    if WEB_ROOT.is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_ROOT), name="assets")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(WEB_ROOT / "index.html")

    return app


app = create_app()


def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the console. Called by ``python main.py serve``."""
    import uvicorn

    if reload:
        uvicorn.run("fleetbot.server:app", host=host, port=port, reload=True)
    else:
        uvicorn.run(app, host=host, port=port, log_level="info")
