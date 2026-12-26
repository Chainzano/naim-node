"""Check request-based draft routing through a real inferctl gateway."""

import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from replica_failover import CHAT_PATH, HOST, MODEL, ReplicaServer, reserve_ports
from replica_failover import wait_status, write_config


def assert_route(gateway, marker, expected, **options):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Fixture request"}],
        "stream": False,
        **options,
    }
    connection = http.client.HTTPConnection(HOST, gateway, timeout=4)
    try:
        connection.request("POST", CHAT_PATH, json.dumps(body), {
            "Content-Type": "application/json",
            "X-Test-Id": marker,
        })
        response = connection.getresponse()
        payload = response.read()
        assert response.status == 200, (marker, response.status, payload)
        result = json.loads(payload)
        assert result["replica"] == expected, (marker, expected, result)
        if marker == "schema":
            assert result["property_order"] == ["z", "a"], result
    finally:
        connection.close()


def check_auto_draft(inferctl, root, muse):
    fallback = "plain" if muse else "mtp"
    regular = "dflash2" if muse else "mtp"
    ledger = []
    replicas = [None, None]
    process = None
    log_path = root / "inferctl.log"
    try:
        replicas[0] = ReplicaServer("dflash2", ledger)
        replicas[1] = ReplicaServer(fallback, ledger)
        urls = tuple(replica.url for replica in replicas)
        gateway, api, unused = reserve_ports()
        write_config(root, gateway, api, unused, urls)
        config_path = root / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["inference"]["speculative_config"] = {
            "method": "auto",
            "num_speculative_tokens": 15 if muse else 7,
            **({"draft_family": "muse-glimmer"} if muse else {}),
            "draft_file": "test.gguf",
            "replica_profiles": ["rtx_pro_6000", "rtx_pro_6000"],
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [inferctl, "launch-runtime", "--config", config_path,
                 "--profiles", root / "profiles.json", "--backend", "llama-server"],
                cwd=root, stdout=log, stderr=subprocess.STDOUT)

        wait_status(root, process, urls, (True, True))
        assert_route(gateway, "code", "dflash2", metadata={"naim_task": "code"})
        assert_route(gateway, "prose", regular, metadata={"naim_task": "prose"})
        assert_route(gateway, "json", "dflash2", response_format={"type": "json_object"})
        assert_route(gateway, "schema", "dflash2", response_format={
            "type": "json_schema", "json_schema": {"name": "order", "schema": {
                "type": "object", "properties": {"z": {"type": "integer"}, "a": {"type": "string"}}
            }}})
        assert_route(gateway, "short", regular, max_tokens=160, metadata={"naim_task": "code"})
        assert_route(gateway, "unknown", regular, metadata={"naim_task": "unknown"})

        replicas[0].pause_models.set()
        wait_status(root, process, urls, (False, True))
        assert_route(gateway, "fallback", fallback, metadata={"naim_task": "code"})

        replicas[0].release_probe.set()
        replicas[0].pause_models.clear()
        replicas[1].pause_models.set()
        wait_status(root, process, urls, (True, False))
        assert_route(gateway, "fallback-dflash2", "dflash2", metadata={"naim_task": "prose"})

        assert ledger == [
            ("code", "dflash2"), ("prose", regular), ("json", "dflash2"),
            ("schema", "dflash2"), ("short", regular), ("unknown", regular),
            ("fallback", fallback), ("fallback-dflash2", "dflash2"),
        ], ledger
    except Exception:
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
    for is_muse in (False, True):
        with tempfile.TemporaryDirectory(prefix="naim-auto-draft-") as directory:
            check_auto_draft(Path(sys.argv[1]).resolve(), Path(directory), is_muse)
