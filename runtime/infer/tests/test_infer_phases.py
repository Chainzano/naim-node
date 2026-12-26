import unittest

from infer_phases import phases, summarize


def pair(prompt, launch, queue, submit):
    gateway = dict(prefill_ms=prompt, decode_ms=5, prompt_tokens=50, proxy_us=150000, queue_us=1000)
    worker = dict(prompt_ms=prompt, predicted_ms=5, prompt_n=50, engine_http_us=149000,
                  slot_us=100, worker_prepare_us=200, naim_engine_total_ms=148, naim_engine_tail_ms=0,
                  naim_engine_queue_ms=queue, naim_engine_launch_to_prompt_ms=launch)
    if submit is not None:
        worker["naim_engine_prompt_to_decode_ms"] = submit
    return gateway, worker


class PhaseTests(unittest.TestCase):
    def test_submit_time_is_inside_prompt(self):
        rows = phases(*zip(pair(50, 20, 10, 4)))
        self.assertEqual(rows[0]["launch_to_first_submit_ms"], 24)
        self.assertEqual(rows[0]["engine_queue_to_first_submit_ms"], 34)
        self.assertEqual(rows[0]["engine_queue_to_prefill_end_ms"], 80)

    def test_quantiles_use_paired_times(self):
        rows = phases(*zip(pair(100, 1, 3, 5), pair(1, 100, 3, 0)))
        self.assertEqual(summarize(rows)["engine_queue_to_prefill_end_ms"], [104, 104, 104])

    def test_admission_is_paired_before_aggregation(self):
        a, b = pair(50, 20, 10, 4), pair(20, 10, 10, 3)
        b[0]["queue_us"] = 41000
        q = summarize(phases(*zip(a, b)))
        self.assertEqual(q["admission_plus_engine_to_prefill_end_ms"], [81, 81, 81])
        self.assertEqual(q["admission_plus_proxy_ms"], [171, 191, 191])

    def test_missing_submit_keeps_complete_end_distribution(self):
        rows = phases(*zip(pair(100, 1, 3, 5), pair(1, 100, 3, None)))
        self.assertNotIn("engine_queue_to_first_submit_ms", summarize(rows))
        self.assertEqual(summarize(rows)["count"], 2)

    def test_ambiguous_pairs_are_excluded(self):
        a = pair(1, 1, 1, 1)
        self.assertEqual(phases(*zip(a, a)), [])
