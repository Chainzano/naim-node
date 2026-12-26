"""Run exact two-owner checks on an isolated local Controller tunnel."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import threading
import time
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def task(index, owner, run):
    key = 4100 + 100 * owner + run
    if index == 0:
        return "Ответь только числом. Сколько будет " + str(key) + " + 17?", str(key + 17)
    if index == 1:
        return f"Return only the output of this Python code.\nprint(sum(range({key % 50 + 10})))", str(sum(range(key % 50 + 10)))
    if index == 2:
        text = "\n".join(f"Item {i} is green." for i in range(600))
        return f"{text}\nPrivate verification code {key}. Reply with only the verification code.", str(key)
    if index == 3:
        return f"Output only the integer {key} as the value field.", str(key)
    values = list(range(key, key + 80))
    return f"List all integers from {key} through {key+79} inclusive as a JSON array under the key value.", values


def run_case(args, index, owner, run, barrier):
    prompt, expected = task(index, owner, run)
    stream = index in (0, 2)
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                max_tokens=2048, temperature=0, stream=stream, web_lookup_disabled=True)
    if index >= 3:
        field = {"type": "integer"}
        if index == 4:
            field = {"type": "array", "items": field}
        schema = dict(type="object", properties={"value": field}, required=["value"],
                      additionalProperties=False)
        body["response_format"] = dict(type="json_schema",
                                       json_schema=dict(name="answer", strict=True, schema=schema))
    headers = {"Authorization": "Bearer " + args.tokens[owner], "Content-Type": "application/json"}
    request = urllib.request.Request(args.url, data=json.dumps(body).encode(), headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    barrier.wait(timeout=10)
    start = time.monotonic()
    record = dict(case=index, owner=owner, run=run, ok=False)
    try:
        with opener.open(request, timeout=180) as response:
            record["transport"] = response.headers.get_content_type()
            if record["transport"] == "text/event-stream":
                text = ""
                done = False
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    for choice in json.loads(data).get("choices", []):
                        piece = choice.get("delta", {}).get("content") or ""
                        if piece and not text:
                            record["first_content"] = round(time.monotonic() - start, 3)
                        text += piece
                if not done:
                    raise ValueError("incomplete stream")
            elif record["transport"] == "application/json":
                choice = json.load(response)["choices"][0]
                record["finish"] = choice.get("finish_reason")
                text = choice["message"]["content"]
            else:
                raise ValueError("unexpected content type")
        if index >= 3:
            value = json.loads(text)
            record["ok"] = value == {"value": expected if index == 4 else int(expected)}
        else:
            record["ok"] = text.strip() == expected
        if record.get("finish") == "length":
            record["ok"] = False
    except Exception as error:
        record["error"] = type(error).__name__
        record["status"] = getattr(error, "code", None)
    record["seconds"] = round(time.monotonic() - start, 3)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--plane", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--sessions", nargs=2, type=Path, required=True)
    parser.add_argument("--runs", type=int, choices=range(1, 21), default=2)
    args = parser.parse_args()
    args.url = (f"http://127.0.0.1:{args.port}/api/v1/planes/{args.plane}/"
                "interaction/chat/completions")
    sessions = [json.loads(path.read_text())["sessions"][0] for path in args.sessions]
    if sessions[0]["username"] == sessions[1]["username"] or any(
            row["planeName"] != args.plane for row in sessions):
        parser.error("two different test users on the requested plane are required")
    args.tokens = [row["token"] for row in sessions]
    passed = True
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for run in range(args.runs):
            for index in range(5):
                barrier = threading.Barrier(2)
                jobs = [pool.submit(run_case, args, index, owner, run, barrier) for owner in range(2)]
                for job in jobs:
                    record = job.result()
                    print(json.dumps(record), flush=True)
                    passed &= record["ok"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
