from datetime import datetime
import random
import unittest

from ai.personality import (
    build_startup_greeting,
    pick_busy_quip,
    pick_clear_history_quip,
    pick_missed_speech_quip,
)


class TestPersonality(unittest.TestCase):
    def test_greetings_vary_by_time_of_day(self):
        rng = random.Random(42)
        morning = build_startup_greeting("hey mac", now=datetime(2026, 1, 1, 8, 0), rng=rng)
        afternoon = build_startup_greeting("hey mac", now=datetime(2026, 1, 1, 14, 0), rng=rng)
        evening = build_startup_greeting("hey mac", now=datetime(2026, 1, 1, 19, 0), rng=rng)
        night = build_startup_greeting("hey mac", now=datetime(2026, 1, 1, 23, 30), rng=rng)

        for greeting in (morning, afternoon, evening, night):
            self.assertIn("hey mac", greeting)
            self.assertGreater(len(greeting), 20)

        self.assertNotEqual(morning, night)

    def test_quips_format_wake_word_and_non_empty(self):
        rng = random.Random(7)
        missed = pick_missed_speech_quip("yo mac", rng=rng)
        self.assertIn("yo mac", missed)
        self.assertTrue(pick_busy_quip(rng=rng))
        self.assertTrue(pick_clear_history_quip(rng=rng))
