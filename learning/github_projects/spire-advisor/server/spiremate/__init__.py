"""SpireMate multiplayer AI teammate, SillyTavern V2 persona card, battle briefing, and voice I/O modules."""
from __future__ import annotations

from .battle_brief import BattleBriefBuilder, SeatBriefSnapshot
from .llm_companion import CompanionConfig, SpireMateCompanionEngine
from .tavern_card import TavernCard, TavernCardLibrary, parse_tavern_card_file
from .voice_io import VoiceConfig, VoiceEngine

__all__ = [
    "BattleBriefBuilder",
    "CompanionConfig",
    "SeatBriefSnapshot",
    "SpireMateCompanionEngine",
    "TavernCard",
    "TavernCardLibrary",
    "VoiceConfig",
    "VoiceEngine",
    "parse_tavern_card_file",
]
