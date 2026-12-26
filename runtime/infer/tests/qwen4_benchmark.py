"""Run against an isolated loopback test port. Emit JSON Lines for paired analysis."""

import argparse
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).parent
TASKS = {
    "code": "Write a Python module implementing a thread safe LRU cache with type hints, tests and usage examples. Begin with the code.",
    "ru": "Подробно объясни, как работает кэш процессора, почему важна локальность данных и как измерить эффект. Приведи три примера.",
    "json": "Return only a JSON array of 80 objects with keys id, name, city and active. Use sequential integer IDs, distinct fictional names and real cities."
}


def schema(value):
    if isinstance(value, dict):
        return dict(type="object", properties={k: schema(v) for k, v in value.items()},
                    required=list(value), additionalProperties=False)
    if isinstance(value, list):
        return dict(type="array", items=schema(value[0]))
    return dict(type="integer" if isinstance(value, int) else "string")


def matches(text, expected):
    try:
        return json.dumps(json.loads(text), sort_keys=True) == json.dumps(expected, sort_keys=True)
    except ValueError:
        return False


def run(args, key, prompt, limit, case=None, constrained=False):
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                temperature=0, repeat_penalty=1, max_tokens=limit, stream=False,
                cache_prompt=False, chat_template_kwargs=dict(enable_thinking=False))
    if constrained:
        body["response_format"] = dict(type="json_schema", json_schema={
            "name": "value", "schema": schema(case["expected"])})
    if case and args.gateway:
        body["metadata"] = {"naim_task": case["kind"]}
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    row = dict(id=key, seconds=time.monotonic() - start, usage=result["usage"],
               timings=result["timings"])
    if case:
        text = result["choices"][0]["message"]["content"] or ""
        row["strict"] = matches(text, case["expected"])
        row["unfenced"] = matches(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()),
                                  case["expected"])
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--model", default="mix")
    parser.add_argument("--gateway", action="store_true", help="Send explicit quality task hints")
    args = parser.parse_args()
    run(args, "warm", "Write the numbers from one to ten.", 16)
    for suite, limit in [("quality", 160), ("holdout", 256)]:
        cases = json.loads((ROOT / f"qwen4_{suite}.json").read_text(encoding="utf-8"))
        for index, case in enumerate(cases):
            if suite == "quality":
                run(args, f"q{index}", case["prompt"], limit, case)
            run(args, f"{suite}{index}", case["prompt"], limit, case, True)
    for index in range(10):
        for kind, prompt in TASKS.items():
            context = "Context. " * 1000 if index >= 7 else ""
            run(args, f"{kind}{index}", f"{context}{prompt} #{index}", 256)


if __name__ == "__main__":
    main()
