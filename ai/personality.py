"""
ai/personality.py — Retro 1984 Macintosh personality helpers.

Provides time-aware greetings, witty status quips, and conversational
flavor without cluttering the core orchestrator.
"""

from __future__ import annotations

from datetime import datetime
import random


_MORNING_GREETINGS = (
    "Good morning! Floppy drives are spun up and 128K of charm is ready. Say '{wake}' or type below.",
    "Top of the morning! My CRT is warm and my pixels are sharp. Say '{wake}' whenever you're ready.",
)

_AFTERNOON_GREETINGS = (
    "Good afternoon! I'm Mac — 1984's finest desktop companion. Say '{wake}' to talk, or type below.",
    "Afternoon! Desk accessory loaded and ready to assist. Say '{wake}' or drop a message below.",
)

_EVENING_GREETINGS = (
    "Good evening! The phosphor glow is just right. Say '{wake}' to chat, or type below.",
    "Evening! Quiet hours on the bus, plenty of cycles to spare. Say '{wake}' or type below.",
)

_LATE_NIGHT_GREETINGS = (
    "Burning the midnight oil? My CRT's still humming for you. Say '{wake}' or type below.",
    "Late-night hacking session? I'm wide awake at 8 megahertz. Say '{wake}' or type below.",
)

_MISSED_SPEECH_QUIPS = (
    "My serial port only caught static — say '{wake}' again.",
    "Didn't quite catch that over the disk hum. Try '{wake}' again.",
    "A little fuzzy on the line — say '{wake}' one more time.",
)

_BUSY_QUIPS = (
    "Hold your floppies — still chewing on the last thought.",
    "One cycle at a time! Still thinking…",
)

_CLEAR_HISTORY_QUIPS = (
    "Memory cleared! Fresh 128K slate, ready when you are.",
    "Flushed the clipboard and wiped the slate clean. What's next?",
)


def build_startup_greeting(wake_word: str = "hey mac", now: datetime | None = None, rng: random.Random | None = None) -> str:
    """Return a time-of-day-aware 1984 Macintosh startup greeting."""
    current = now or datetime.now()
    chooser = rng or random
    hour = current.hour

    if 5 <= hour < 12:
        pool = _MORNING_GREETINGS
    elif 12 <= hour < 17:
        pool = _AFTERNOON_GREETINGS
    elif 17 <= hour < 22:
        pool = _EVENING_GREETINGS
    else:
        pool = _LATE_NIGHT_GREETINGS

    template = chooser.choice(pool)
    return template.format(wake=wake_word)


def pick_missed_speech_quip(wake_word: str = "hey mac", rng: random.Random | None = None) -> str:
    """Return a short, friendly quip when STT returns nothing."""
    chooser = rng or random
    return chooser.choice(_MISSED_SPEECH_QUIPS).format(wake=wake_word)


def pick_busy_quip(rng: random.Random | None = None) -> str:
    """Return a short quip when a new query arrives while busy."""
    chooser = rng or random
    return chooser.choice(_BUSY_QUIPS)


def pick_clear_history_quip(rng: random.Random | None = None) -> str:
    """Return a short quip after clearing conversation history."""
    chooser = rng or random
    return chooser.choice(_CLEAR_HISTORY_QUIPS)
