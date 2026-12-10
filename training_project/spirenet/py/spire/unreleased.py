"""Release boundary: practice features whose implementation is not part of the public release.

The names below are what :mod:`spire.actor` and :mod:`spire.train` reach when one of these features is switched on
(``practice.explorer.p_episode > 0``, ``practice.neighbour_prob > 0``, ``constructed.actors > 0``). Their
configuration schema is public (:mod:`spire.practice_config`); every released run configuration leaves them off.
"""
from __future__ import annotations

from typing import Any, NoReturn

MESSAGE = "not part of the public release"


class RandomCardExplorer:
    """Scout draft explorer (``practice.explorer``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(MESSAGE)


class ConstructedActor:
    """Constructed door-fight practice actor (``constructed``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(MESSAGE)


def is_neighbour_candidate(*args: Any, **kwargs: Any) -> NoReturn:
    """One-card neighbour forks (``practice.neighbour_prob``)."""
    raise NotImplementedError(MESSAGE)


def select_neighbour_alternatives(*args: Any, **kwargs: Any) -> NoReturn:
    """One-card neighbour forks (``practice.neighbour_prob``)."""
    raise NotImplementedError(MESSAGE)


def load_seed_decks_file(*args: Any, **kwargs: Any) -> NoReturn:
    """Seed decks of constructed practice (``constructed.seed_decks_file``)."""
    raise NotImplementedError(MESSAGE)
