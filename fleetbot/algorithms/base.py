"""The algorithm contract and its registry.

An algorithm is anything that turns an :class:`Observation` into one
:class:`Action` per bot. That is the whole obligation:

.. code-block:: python

    from fleetbot.algorithms import Algorithm, register
    from fleetbot.core.types import Action

    @register
    class Idle(Algorithm):
        key = "idle"
        label = "Do nothing"
        description = "Floor for every other algorithm."

        def act(self, obs):
            return {bot.id: Action.WAIT for bot in obs.bots}

Import the module once and ``idle`` is selectable in the CLI and the web console,
with any :class:`Param` you declared rendered as a control. Learning algorithms
additionally use :meth:`observe` and :meth:`end_episode`, which the runner calls
whether or not you override them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite
from typing import Any, ClassVar, Mapping, Sequence

from ..core.types import (
    Action,
    EpisodeContext,
    Observation,
    StepResult,
)


_FALSEY = frozenset({"", "0", "false", "no", "off"})
"""Strings a ``bool`` parameter reads as off. See :meth:`Param.coerce`."""


@dataclass(frozen=True, slots=True)
class Param:
    """A tunable knob, declared so the UI can render it without knowing the algorithm."""

    name: str
    label: str
    default: float | int | bool
    kind: str = "number"  # number | integer | bool
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    help: str = ""

    def coerce(self, value: Any) -> float | int | bool:
        """Clamp and cast an untrusted value into range.

        Clamping rather than rejecting is deliberate: a console sending a knob
        past its limit should get the limit. Only a value that is not a number at
        all is an error, and the message names the parameter, because
        ``invalid literal for int() with base 10`` told the operator nothing about
        which of five knobs they had fat-fingered.
        """
        if self.kind == "bool":
            # Every CLI `--set name=value` arrives as a string, and `bool("false")`
            # is True — so a bool knob could not be switched off from the command
            # line at all, silently. Only an explicit falsey word counts.
            if isinstance(value, str):
                return value.strip().lower() not in _FALSEY
            return bool(value)
        try:
            # Via float() even for integers, so "6.0" and 6.4 land on 6 rather
            # than raising: int("6.0") is a ValueError.
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{self.name} must be a number, got {value!r}") from None
        if not isfinite(number):
            raise ValueError(f"{self.name} must be finite, got {value!r}")
        if self.minimum is not None:
            number = max(self.minimum, number)
        if self.maximum is not None:
            number = min(self.maximum, number)
        return int(number) if self.kind == "integer" else float(number)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "default": self.default,
            "kind": self.kind,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "step": self.step,
            "help": self.help,
        }


class Algorithm(ABC):
    """Base class for every fleet controller.

    Subclasses set :attr:`key`, :attr:`label` and :attr:`description`, declare
    any :attr:`params`, and implement :meth:`act`.
    """

    key: ClassVar[str] = ""
    label: ClassVar[str] = ""
    description: ClassVar[str] = ""
    params: ClassVar[Sequence[Param]] = ()
    #: Set on learning algorithms so the UI can offer a training run.
    trainable: ClassVar[bool] = False

    def __init__(self, **overrides: Any) -> None:
        self.config: dict[str, Any] = {p.name: p.default for p in self.params}
        for name, value in overrides.items():
            param = next((p for p in self.params if p.name == name), None)
            if param is None:
                raise TypeError(f"{type(self).__name__} has no parameter {name!r}")
            self.config[name] = param.coerce(value)
        self.ctx: EpisodeContext | None = None

    # -- required -------------------------------------------------------------

    @abstractmethod
    def act(self, obs: Observation) -> Mapping[int, Action]:
        """Choose one action per bot. Missing bots are treated as :attr:`Action.WAIT`."""

    # -- optional hooks -------------------------------------------------------

    def reset(self, ctx: EpisodeContext) -> None:
        """Called before every episode. Size internal state from ``ctx`` here."""
        self.ctx = ctx

    def observe(
        self, prev: Observation, actions: Mapping[int, Action], result: StepResult
    ) -> None:
        """Called after every tick with the full transition. Learners update here."""

    def end_episode(self, final: Observation, metrics: Mapping[str, Any]) -> None:
        """Called once when an episode finishes."""

    # -- persistence (learners only) -----------------------------------------

    def save(self, path: str) -> None:
        raise NotImplementedError(f"{type(self).__name__} has nothing to save")

    def load(self, path: str) -> None:
        raise NotImplementedError(f"{type(self).__name__} has nothing to load")

    # -- introspection --------------------------------------------------------

    @classmethod
    def describe(cls) -> dict:
        """Metadata for the CLI listing and the web console's algorithm picker."""
        return {
            "key": cls.key,
            "label": cls.label or cls.__name__,
            "description": cls.description,
            "trainable": cls.trainable,
            "params": [p.as_dict() for p in cls.params],
        }

    def __repr__(self) -> str:
        knobs = ", ".join(f"{k}={v}" for k, v in self.config.items())
        return f"{type(self).__name__}({knobs})"


# -- registry -----------------------------------------------------------------

_REGISTRY: dict[str, type[Algorithm]] = {}


def register(cls: type[Algorithm]) -> type[Algorithm]:
    """Class decorator that makes an algorithm discoverable by :func:`create`."""
    if not cls.key:
        raise ValueError(f"{cls.__name__} must set a non-empty `key`")
    if cls.key in _REGISTRY and _REGISTRY[cls.key] is not cls:
        raise ValueError(f"algorithm key {cls.key!r} is already taken by {_REGISTRY[cls.key]}")
    _REGISTRY[cls.key] = cls
    return cls


def create(key: str, params: Mapping[str, Any] | None = None) -> Algorithm:
    """Instantiate a registered algorithm. This is the injection point."""
    try:
        cls = _REGISTRY[key]
    except KeyError:
        options = ", ".join(sorted(_REGISTRY)) or "none registered"
        raise KeyError(f"unknown algorithm {key!r}; available: {options}") from None
    clean = {}
    for param in cls.params:
        if params and param.name in params and params[param.name] is not None:
            clean[param.name] = params[param.name]
    return cls(**clean)


def get(key: str) -> type[Algorithm]:
    return _REGISTRY[key]


def registry() -> Mapping[str, type[Algorithm]]:
    """The live registry, read-only by convention."""
    return _REGISTRY


def catalogue() -> list[dict]:
    """Every registered algorithm's metadata, ordered for display."""
    return [cls.describe() for _, cls in sorted(_REGISTRY.items())]
