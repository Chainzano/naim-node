"""Regression cases for load-only speculative verification metrics."""
import unittest

from speculative_metrics import FIELDS, MARKER, summarize


def wave(**values):
    return MARKER + " ".join(f"{key}={values.get(key, 0)}" for key in FIELDS)


class VerificationMetricsTest(unittest.TestCase):
    def test_weighted_rates_and_replay(self):
        report = summarize([
            "other log line",
            wave(verify_steps=3, replay_steps=1, accepted_tokens=4,
                 draft_tokens=6, proposed_tokens=8, rows_cut=2),
            wave(verify_steps=1, draft_tokens=4, proposed_tokens=4, accepted_tokens=2),
        ])
        self.assertEqual(report["waves"], 2)
        self.assertEqual(report["accepted_per_checked"], 0.6)
        self.assertEqual(report["accepted_per_proposed"], 0.5)
        self.assertEqual(report["accepted_per_fresh_step"], 2)

    def test_empty_denominators(self):
        report = summarize([wave()])
        for name in ("accepted_per_checked", "accepted_per_proposed", "accepted_per_fresh_step"):
            self.assertIsNone(report[name])

    def test_missing_or_inconsistent_counters(self):
        for rows in ([], [MARKER + "draft_tokens=1"], [wave(accepted_tokens=1)],
                     [wave(draft_tokens=1)], [wave(replay_steps=1)],
                     [wave() + " verify_steps=1"], [wave()[:-1] + "invalid"]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)
