"""Report draft acceptance and verification work from complete b13710 idle waves."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


FIELDS = (
    "verify_steps", "replay_steps", "draft_tokens", "accepted_tokens",
    "proposed_tokens", "verify_rows", "rows_cut", "shortened_steps",
    "target_verify_batches", "draft_ms", "target_ms", "verify_ms",
)
MARKER = "NAIM spec wave: "


def summarize(lines):
    totals = Counter()
    for number, line in enumerate(lines, 1):
        if MARKER not in line:
            continue
        data = line.split(MARKER, 1)[1]
        pairs = re.findall(r"(?:^|\s)([a-z_]+)=(\d+(?:\.\d+)?)(?=\s|$)", data)
        fields = dict(pairs)
        if len(pairs) != len(fields) or not all(name in fields for name in FIELDS):
            raise ValueError(f"incomplete or duplicate fields at line {number}")
        row = {name: (float if name.endswith("_ms") else int)(fields[name]) for name in FIELDS}
        if (any(not math.isfinite(row[name]) for name in FIELDS if name.endswith("_ms")) or
                row["accepted_tokens"] > row["draft_tokens"] or
                row["replay_steps"] > row["verify_steps"] or
                row["proposed_tokens"] != row["draft_tokens"] + row["rows_cut"]):
            raise ValueError(f"inconsistent wave at line {number}")
        totals.update(row)
        totals["waves"] += 1

    def ratio(count, denominator):
        return count / denominator if denominator else None

    steps = totals["verify_steps"] - totals["replay_steps"]
    if not totals["waves"]:
        raise ValueError("no verification waves")
    return {
        **totals,
        "accepted_per_checked": ratio(totals["accepted_tokens"], totals["draft_tokens"]),
        "accepted_per_proposed": ratio(totals["accepted_tokens"], totals["proposed_tokens"]),
        "accepted_per_fresh_step": ratio(totals["accepted_tokens"], steps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    with args.worker.open(encoding="utf-8", errors="replace") as stream:
        print(json.dumps(summarize(stream), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
