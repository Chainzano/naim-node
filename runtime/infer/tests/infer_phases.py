"""Summarize private NAIM timing logs without using request text or user IDs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def records(path, marker):
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if marker in line:
                yield json.loads(line.split(marker, 1)[1])


def summarize(rows):
    if not rows:
        raise ValueError("no complete timing records")
    result = {"count": len(rows)}
    for key in rows[0]:
        samples = sorted(row[key] for row in rows)
        result[key] = [round(statistics.median(samples), 3),
                       round(samples[math.ceil(0.95 * len(samples)) - 1], 3),
                       round(samples[-1], 3)]
    result["at_gap_p95"] = sorted(rows, key=lambda row: row["gap_ms"])[math.ceil(.95 * len(rows)) - 1]
    return result


def phases(gateway, workers):
    # The worker forwards the engine timing fields verbatim. Exclude ambiguous pairs.
    keys = [(row["prefill_ms"], row["decode_ms"], row["prompt_tokens"]) for row in gateway]
    counts = Counter(keys)
    by_key = {}
    for worker in workers:
        key = (worker["prompt_ms"], worker["predicted_ms"], worker["prompt_n"])
        by_key[key] = worker if key not in by_key else None
    joined = []
    for key, row in zip(keys, gateway):
        worker = by_key.get(key)
        if counts[key] != 1 or not worker or "naim_engine_total_ms" not in worker:
            continue
        engine_http = worker["engine_http_us"] / 1000
        slot = worker["slot_us"] / 1000
        preparation = worker["worker_prepare_us"] / 1000
        wall = row["proxy_us"] / 1000
        # prompt_ms already includes time from prompt start to the first submission.
        # Combine intervals per request before computing any quantiles.
        admission = row["queue_us"] / 1000
        queue = worker["naim_engine_queue_ms"]
        launch = worker["naim_engine_launch_to_prompt_ms"]
        joined.append(dict(
            gap_ms=round(wall - key[0] - key[1], 3),
            slot_ms=slot, prepare_ms=preparation,
            engine_queue_ms=queue, launch_to_prompt_ms=launch,
            launch_to_prefill_end_ms=round(launch + key[0], 3),
            engine_queue_to_prefill_end_ms=round(queue + launch + key[0], 3),
            tail_ms=worker["naim_engine_tail_ms"],
            engine_other_ms=round(engine_http - worker["naim_engine_total_ms"], 3),
            proxy_other_ms=round(wall - slot - preparation - engine_http, 3),
            admission_ms=admission,
            # The first sum excludes transport and preparation between queues.
            admission_plus_engine_to_prefill_end_ms=round(admission + queue + launch + key[0], 3),
            admission_plus_proxy_ms=round(admission + wall, 3),
            prefill_ms=key[0], decode_ms=key[1], proxy_ms=wall))
        submit = worker.get("naim_engine_prompt_to_decode_ms")
        if submit is not None:
            joined[-1]["launch_to_first_submit_ms"] = round(launch + submit, 3)
            joined[-1]["engine_queue_to_first_submit_ms"] = round(queue + launch + submit, 3)
    # A missing submit marker must not silently change the sample population.
    if any("launch_to_first_submit_ms" not in row for row in joined):
        for row in joined:
            row.pop("launch_to_first_submit_ms", None)
            row.pop("engine_queue_to_first_submit_ms", None)
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway", type=Path)
    parser.add_argument("workers", nargs="+", type=Path)
    args = parser.parse_args()
    gateway = list(records(args.gateway, "[naim-perf] "))
    workers = [row for path in args.workers for row in records(path, "[naim-worker-perf] ")]
    rows = phases(gateway, workers)
    print(json.dumps({"gateway_count": len(gateway), "worker_count": len(workers),
                      "quantiles": ["median", "p95", "maximum"], **summarize(rows)}))
    return 0 if len(rows) == len(gateway) == len(workers) else 1


if __name__ == "__main__":
    raise SystemExit(main())
