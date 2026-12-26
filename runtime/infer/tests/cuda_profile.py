#!/usr/bin/env python3
"""Profile an isolated llama.cpp worker on an otherwise idle CUDA device."""

import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time


def gpu_info(selector):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", selector, "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    uuid, memory_mib, utilization = (field.strip() for field in output.strip().split(","))
    return uuid, int(memory_mib), int(utilization)


def request(port, path, body=None, timeout=60):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(body),
                               headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status >= 300:
                raise RuntimeError(f"Worker returned HTTP {response.status} for {path}")
            return json.load(response)
    finally:
        connection.close()


def wait_until_ready(proc, port, timeout):
    deadline = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            if request(port, "/health", timeout=1).get("status") == "ok":
                return
        except (OSError, RuntimeError, http.client.HTTPException, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Worker did not become ready, exit status {proc.poll()}")


def measure(port, case, timeout):
    started = time.monotonic()
    report = request(port, "/v1/chat/completions", case["request"], timeout)
    elapsed = time.monotonic() - started
    choice = report["choices"][0]
    returned = choice["message"].get("content") or ""
    expected = case.get("expected")
    return {
        "case": case["name"],
        "elapsed_seconds": elapsed,
        "finish": choice["finish_reason"],
        "passed": None if expected is None else returned.strip() == expected,
        "usage": report.get("usage", {}),
        "timings": report.get("timings", {}),
    }


def stop_work(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def run(args, worker, mode, cases):
    uuid, memory, utilization = gpu_info(args.gpu)
    if memory >= 100 or utilization > 2:
        raise RuntimeError(f"CUDA device {uuid} is in use")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [*worker, "--host", "127.0.0.1", "--port", str(port)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    if mode == "graphs-off":
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    else:
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    if mode == "trace":
        command = [
            shutil.which("nsys") or "/usr/local/cuda/bin/nsys",
            "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
            "--cuda-graph-trace=graph", "--kill=sigterm",
            "--output", str(args.output / mode), *command,
        ]
    passed = True
    with (args.output / f"{mode}.server").open("w") as log:
        proc = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_until_ready(proc, port, args.timeout)
            _, memory_loaded, _ = gpu_info(uuid)
            if memory_loaded < memory + args.minimum_gpu_mib:
                raise RuntimeError("Worker is ready but its CUDA allocation is too small")
            with (args.output / f"{mode}.jsonl").open("w", buffering=1) as output:
                for index, batch in enumerate(cases):
                    started = time.monotonic()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as pool:
                        futures = [pool.submit(measure, port, case, args.timeout)
                                   for case in batch]
                        results = [future.result() for future in futures]
                    passed &= all(result["passed"] is not False for result in results)
                    row = {
                        "wave": index + 1,
                        "clients": len(batch),
                        "elapsed_seconds": time.monotonic() - started,
                        "gpu_uuid": uuid,
                        "memory_loaded_mib": memory_loaded - memory,
                        "results": results,
                    }
                    output.write(json.dumps(row) + "\n")
        finally:
            stop_work(proc)
    _, memory, _ = gpu_info(uuid)
    if memory >= 100:
        raise RuntimeError(f"CUDA device still uses {memory} MiB after worker stop")
    return passed


def load_cases(path):
    batches = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(batches, list) or not batches:
        raise ValueError("The case file must contain at least one wave")
    for batch in batches:
        if not isinstance(batch, list) or not 1 <= len(batch) <= 64:
            raise ValueError("Each wave needs one to 64 requests")
        for case in batch:
            if (not isinstance(case, dict) or not isinstance(case.get("name"), str)
                    or not isinstance(case.get("request"), dict)
                    or case["request"].get("stream", False)
                    or ("expected" in case and not isinstance(case["expected"], str))):
                raise ValueError("Each case needs a name, a JSON request without streaming "
                                 "and an optional expected answer")
    return batches


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="Idle GPU index or UUID")
    parser.add_argument("--output", required=True, type=Path, help="New results directory")
    parser.add_argument("--cases", required=True, type=Path, help="JSON array of waves")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--minimum-gpu-mib", type=int, default=128)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("worker", nargs=argparse.REMAINDER,
                        help="After --, executable and fixed arguments")
    args = parser.parse_args()
    worker = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
    if not worker or args.timeout < 1 or args.minimum_gpu_mib < 1:
        parser.error("Provide a worker command and positive timeout and memory limits")
    if any(arg == "--host" or arg.startswith("--host=") or
           arg == "--port" or arg.startswith("--port=") for arg in worker[1:]):
        parser.error("The profiler selects the loopback host and a free port")
    cases = load_cases(args.cases)
    args.output = args.output.resolve()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    modes = ["graphs-on", "graphs-off"]
    if not args.no_trace:
        modes.insert(0, "trace")
    checks = [run(args, worker, mode, cases) for mode in modes]
    if not all(checks):
        raise SystemExit("One or more answers differ from the expected answers. See the wave logs.")


if __name__ == "__main__":
    main()
