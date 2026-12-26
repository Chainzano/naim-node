"""Exercise a loopback test Controller with alternating authenticated owners."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request

from owner_quality import NoRedirect


def request_body(model, clients, run, index):
    row = 300 + 7 * run + index
    code = 20000 + row + (index % 2) * 1000
    reference = (f"Experiment A {clients}-{run}-{index}. Reference list.\n"
                 + "".join(f"row {i} is blue.\n" for i in range(row))
                 + f"last verification number is {code}.")
    question = "Read the supplied text locally. Reply with the verification number only."
    body = dict(temperature=0, max_tokens=128, stream=False, web_lookup_disabled=True)
    if index < 2:
        reference = f"Use only this private verification number {code}."
        question = "Return the verification number in the value field."
        schema = dict(type="object", properties=dict(value=dict(type="integer")),
                      required=["value"], additionalProperties=False)
        body["response_format"] = dict(type="json_schema",
                                       json_schema=dict(name="answer", strict=True, schema=schema))
    body.update(model=model, messages=[dict(role="system", content=reference),
                                      dict(role="user", content=question)])
    return code, body


def issue(args, clients, run, index, gate):
    code, body = request_body(args.model, clients, run, index)
    headers = {"Authorization": "Bearer " + args.tokens[index % 2], "Content-Type": "application/json"}
    request = urllib.request.Request(args.url, data=json.dumps(body).encode(), headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    gate.wait(timeout=10)
    start = time.monotonic()
    try:
        with opener.open(request, timeout=100) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"]["content"].strip()
        ok = json.loads(answer) == {"value": code} if index < 2 else answer == str(code)
        return [index, round(time.monotonic() - start, 3), ok and choice.get("finish_reason") != "length",
                hashlib.sha256(answer.encode()).hexdigest()[:10],
                result.get("usage", {}).get("completion_tokens")]
    except Exception as error:
        return [index, round(time.monotonic() - start, 3), False,
                type(error).__name__ + str(getattr(error, "code", ""))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--plane", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--sessions", nargs=2, type=Path, required=True)
    parser.add_argument("--clients", type=int, choices=range(2, 33), nargs="+", default=[2, 8, 12])
    parser.add_argument("--runs", type=int, choices=range(1, 21), default=3)
    args = parser.parse_args()
    args.url = (f"http://127.0.0.1:{args.port}/api/v1/planes/{args.plane}/"
                "interaction/chat/completions")
    sessions = [json.loads(path.read_text())["sessions"][0] for path in args.sessions]
    if sessions[0]["username"] == sessions[1]["username"] or any(
            row["planeName"] != args.plane for row in sessions):
        parser.error("two different test users on the requested plane are required")
    args.tokens = [row["token"] for row in sessions]
    passed = True
    for clients in args.clients:
        for run in range(args.runs):
            for repeat in range(2):
                gate = threading.Barrier(clients)
                with concurrent.futures.ThreadPoolExecutor(clients) as pool:
                    jobs = [pool.submit(issue, args, clients, run, i, gate) for i in range(clients)]
                    rows = [job.result() for job in jobs]
                print(json.dumps([clients, run, repeat, rows]), flush=True)
                passed &= all(row[2] for row in rows)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
