"""Exercise replica failover through a real inferctl loopback gateway."""

from collections import Counter
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time


HOST = "127.0.0.1"
CHAT_PATH = "/v1/chat/completions"
MODEL = "fixture-model"
STATUS_TIMEOUT = 15
HANG_TIMEOUT = 9


class ReplicaServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, name, ledger, port=0):
        self.name = name
        self.ledger = ledger
        self.pause_models = threading.Event()
        self.probe_arrived = threading.Event()
        self.release_probe = threading.Event()
        self.interrupted_streams = {marker: threading.Event() for marker in ("cut-a", "reset-a")}
        super().__init__((HOST, port), ReplicaHandler)
        self.thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()

    @property
    def url(self):
        return f"http://{HOST}:{self.server_port}"

    def stop(self):
        self.shutdown()
        self.server_close()
        self.release_probe.set()
        for release in self.interrupted_streams.values():
            release.set()
        self.thread.join()


class ReplicaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok"})
        elif self.path == "/v1/models":
            if self.server.pause_models.is_set():
                self.server.probe_arrived.set()
                self.server.release_probe.wait(30)
                self.close_connection = True
                return
            self.send_json({"data": [{"id": MODEL, "object": "model"}]})
        else:
            self.send_json({"error": "unknown fixture path"}, 404)

    def chunk(self, value):
        self.wfile.write(f"{len(value):x}\r\n".encode() + value + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        marker = self.headers["X-Test-Id"]
        replica = self.server.name
        self.server.ledger.append((marker, replica))
        if self.path != CHAT_PATH:
            self.send_json({"error": "unknown fixture path"}, 404)
            return
        if not data["stream"]:
            reply = {"replica": replica, "choices": [{"finish_reason": "stop"}]}
            if "json_schema" in data.get("response_format", {}):
                schema = data["response_format"]["json_schema"]["schema"]
                reply["property_order"] = list(schema["properties"])
            self.send_json(reply)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.chunk(f'data: {{"replica":"{replica}","delta":"fixture"}}\n\n'.encode())
        release = self.server.interrupted_streams.get(marker)
        if release is not None:
            release.wait(30)
            if marker == "reset-a":
                # Linux linger with a zero timeout sends a TCP RST.
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                           struct.pack("ii", 1, 0))
                self.rfile.close()
                self.connection.close()
        else:
            self.chunk(b'data: {"finish_reason":"stop"}\n\ndata: [DONE]\n\n')
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        self.close_connection = True


def reserve_ports():
    with socket.socket() as gateway, socket.socket() as api, socket.socket() as unused:
        for port in (gateway, api, unused):
            port.bind((HOST, 0))
        return tuple(port.getsockname()[1] for port in (gateway, api, unused))


def write_config(root, gateway, api, unused, urls):
    config = {
        "plane": {"name": "local-failover"},
        "control": {"root": str(root), "controller_url": f"http://{HOST}:{unused}"},
        "inference": {
            "runtime_engine": "llama.cpp", "distributed_backend": "none",
            "primary_infer_node": "fixture", "net_if": "lo", "api_port": api,
            "llama_port": unused, "models_root": str(root),
            "gguf_cache_dir": str(root), "infer_log_dir": str(root),
        },
        "gateway": {"listen_host": HOST, "listen_port": gateway, "server_name": "fixture"},
        "gpu_nodes": [],
        "worker_group": {"expected_workers": 0, "members": []},
        "replica_upstreams": urls,
    }
    for name, value in (
        ("config.json", config),
        ("profiles.json", {"profiles": {}}),
        ("active-model.json", {"model_id": MODEL, "served_model_name": MODEL}),
    ):
        (root / name).write_text(json.dumps(value), encoding="utf-8")


def wait_status(root, process, urls, available, timeout=STATUS_TIMEOUT):
    deadline = time.monotonic() + timeout
    count = sum(available)
    expected = {
        "runtime_phase": "running",
        "replica_groups_expected": len(urls),
        "replica_groups_ready": count,
        "replica_groups_degraded": len(urls) - count,
        "ready": count == len(urls),
        "launch_ready": count == len(urls),
        "replica_health_managed": True,
        "inference_ready": count > 0,
        "gateway_ready": True,
    }
    expected_upstreams = [url for url, ready in zip(urls, available) if ready]
    status = {}
    health = {}
    while time.monotonic() < deadline:
        assert process.poll() is None, f"inferctl exited with {process.returncode}"
        try:
            status = json.loads((root / "runtime-status.json").read_text(encoding="utf-8"))
            health = json.loads((root / "replica-health.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.05)
            continue
        if (all(status.get(key) == value for key, value in expected.items())
                and health.get("configured_upstreams") == list(urls)
                and health.get("ready_upstreams") == expected_upstreams
                and health.get("observed_replicas") == len(urls)
                and health.get("observed_at_unix_ms", 0) > 0):
            print(f"ready replicas {count}/{len(urls)}; confirmed {available}", flush=True)
            return
        time.sleep(0.05)
    observed = {key: status.get(key) for key in expected}
    raise AssertionError(f"status for {available}: expected {expected}, "
                         f"observed {observed}, replica health {health}")


def assert_cli_status(inferctl, root, ready):
    result = subprocess.run(
        [inferctl, "status", "--config", root / "config.json",
         "--profiles", root / "profiles.json"],
        cwd=root, check=True, capture_output=True, text=True, timeout=4)
    expected = {
        "replica_groups_expected=2",
        f"replica_groups_ready={ready}",
        f"replica_groups_degraded={2 - ready}",
        f"inference_ready={'yes' if ready else 'no'}",
        "gateway_ready=yes",
        f"launch_ready={'yes' if ready == 2 else 'no'}",
    }
    missing = expected.difference(result.stdout.splitlines())
    assert not missing, (missing, result.stdout)


def send_chat_request(connection, marker, prompt, stream):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": stream}
    connection.request("POST", CHAT_PATH, json.dumps(body),
                       {"Content-Type": "application/json", "X-Test-Id": marker})


def chat(connection, marker, prompt, stream=False):
    send_chat_request(connection, marker, prompt, stream)
    return connection.getresponse()


def assert_interrupted_stream(gateway, marker, prompt, interrupt):
    connection = http.client.HTTPConnection(HOST, gateway, timeout=4)
    try:
        send_chat_request(connection, marker, prompt, stream=True)
        # Read the wire to see any second HTTP status after the first chunk.
        with connection.sock.makefile("rb") as wire:
            status = wire.readline()
            assert status.startswith(b"HTTP/1.1 200 "), (marker, status)
            for header in wire:
                if header == b"\r\n":
                    break
            else:
                raise AssertionError(f"{marker}: incomplete response headers")

            chunk_size = int(wire.readline(), 16)
            delta = wire.read(chunk_size)
            assert delta == b'data: {"replica":"A","delta":"fixture"}\n\n', (marker, delta)
            assert wire.read(2) == b"\r\n", marker
            interrupt()
            tail = wire.read()
            assert tail == b"", (marker, tail)
    finally:
        connection.close()


def assert_health(port, expected):
    connection = http.client.HTTPConnection(HOST, port, timeout=3)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        response.read()
        assert response.status == expected, (expected, response.status)
    finally:
        connection.close()


def assert_rejected(gateway, marker):
    connection = http.client.HTTPConnection(HOST, gateway, timeout=3)
    try:
        response = chat(connection, marker, "No ready replica")
        body = response.read()
        assert response.status == 503, (marker, response.status, body)
    finally:
        connection.close()


def check_transitions(inferctl, gateway, root, process, replicas, ledger):
    a, b = replicas
    urls = (a.url, b.url)
    # Restart A with the same address. The inferctl process stays in place.
    a_port = a.server_port
    forwarded = {}

    def send(marker, prompt, expected=None, stream=False):
        connection = http.client.HTTPConnection(HOST, gateway, timeout=4)
        try:
            response = chat(connection, marker, prompt, stream)
            body = response.read()
            assert response.status == 200, (marker, response.status, body)
            if stream:
                assert f'"replica":"{expected}"'.encode() in body, body
                assert b'"finish_reason":"stop"' in body and body.count(b"[DONE]") == 1, body
                replica = expected
            else:
                result = json.loads(body)
                assert result["choices"][0]["finish_reason"] == "stop", result
                replica = result["replica"]
                if expected is not None:
                    assert replica == expected, (marker, expected, result)
            forwarded[marker] = replica
            return replica
        finally:
            connection.close()

    wait_status(root, process, urls, (True, True))
    assert_cli_status(inferctl, root, 2)
    assert_health(gateway, 200)
    prompts = {}
    for index in range(32):
        prompt = f"{index:02x} prompt fixture"
        replica = send(f"baseline-{index}", prompt)
        prompts[replica] = prompt
        if set(prompts) == {"A", "B"}:
            break
    assert set(prompts) == {"A", "B"}, prompts

    if sys.platform == "linux":
        assert_interrupted_stream(gateway, "reset-a", prompts["A"],
                                  a.interrupted_streams["reset-a"].set)
        forwarded["reset-a"] = "A"

    assert_interrupted_stream(gateway, "cut-a", prompts["A"], a.stop)
    replicas[0] = None
    forwarded["cut-a"] = "A"

    wait_status(root, process, urls, (False, True))
    assert_cli_status(inferctl, root, 1)
    assert_health(gateway, 200)
    send("only-b", prompts["A"], "B")
    send("stream-b", "Fresh stream on B", "B", stream=True)

    a = ReplicaServer("A", ledger, a_port)
    replicas[0] = a
    wait_status(root, process, urls, (True, True))
    b.pause_models.set()
    assert b.probe_arrived.wait(STATUS_TIMEOUT), "B did not receive a models probe"
    start = time.monotonic()
    wait_status(root, process, urls, (True, False), HANG_TIMEOUT)
    assert not b.release_probe.is_set(), "the hung probe was released too early"
    elapsed = time.monotonic() - start
    assert_health(gateway, 200)
    send("only-a", prompts["B"], "A")
    print(f"hung B excluded after {elapsed:.2f}s with A still routable", flush=True)

    # Keep both listeners reachable so either could record an unexpected POST.
    a.pause_models.set()
    wait_status(root, process, urls, (False, False))
    assert_cli_status(inferctl, root, 0)
    assert_health(gateway, 503)
    assert_rejected(gateway, "zero-ready-with-listeners")

    a.stop()
    replicas[0] = None
    b_port = b.server_port
    b.stop()
    replicas[1] = None
    assert_rejected(gateway, "both-absent")
    replicas[0] = ReplicaServer("A", ledger, a_port)
    replicas[1] = ReplicaServer("B", ledger, b_port)
    wait_status(root, process, urls, (True, True))
    assert_cli_status(inferctl, root, 2)
    assert_health(gateway, 200)
    restored_routes = set()
    for index in range(32):
        restored_routes.add(send(f"restored-{index}", f"{index:02x} recovered fixture"))
        if restored_routes == {"A", "B"}:
            break
    assert restored_routes == {"A", "B"}, restored_routes
    actual = Counter(ledger)
    assert actual == Counter(forwarded.items()), (actual, forwarded)
    print(f"{len(ledger)} upstream requests, no replay, both zero-ready requests rejected",
          flush=True)


def check_failover(inferctl, root):
    ledger = []
    replicas = [None, None]
    process = None
    try:
        replicas[0] = ReplicaServer("A", ledger)
        replicas[1] = ReplicaServer("B", ledger)
        gateway, api, unused = reserve_ports()
        write_config(root, gateway, api, unused, [replica.url for replica in replicas])
        with (root / "inferctl.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [inferctl, "launch-runtime", "--config", root / "config.json",
                 "--profiles", root / "profiles.json", "--backend", "llama-server"],
                cwd=root, stdout=log, stderr=subprocess.STDOUT)
        check_transitions(inferctl, gateway, root, process, replicas, ledger)
    except Exception:
        log_path = root / "inferctl.log"
        if log_path.is_file():
            print(log_path.read_text(encoding="utf-8", errors="replace")[-12000:], file=sys.stderr)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for replica in replicas:
            if replica is not None:
                replica.stop()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="naim-replica-failover-") as directory:
        check_failover(Path(sys.argv[1]).resolve(), Path(directory))
