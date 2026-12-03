"""Hardware abstraction, following the LeRobot ``Robot`` interface."""

from __future__ import annotations

import abc
from typing import Any


class Robot(abc.ABC):
    """A physical robot exposing flat observation and action dictionaries."""

    name: str

    def __enter__(self) -> Robot:
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.disconnect()

    @property
    @abc.abstractmethod
    def observation_features(self) -> dict[str, Any]:
        """Map each observation key to a shape tuple or a Python type."""

    @property
    @abc.abstractmethod
    def action_features(self) -> dict[str, Any]:
        """Map each action key to a shape tuple or a Python type."""

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool: ...

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def get_observation(self) -> dict[str, Any]: ...

    @abc.abstractmethod
    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Send an action; return the action actually sent after clipping."""

    @abc.abstractmethod
    def disconnect(self) -> None: ...
