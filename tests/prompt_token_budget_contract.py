"""Actual fixed-target tokenizer HTTP contract; synthetic data and zero models."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import sys
import threading


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


base = {"messages": [{"role": "user", "content": "Synthetic α"}], "model": "synthetic",
        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.35,
        "response_format": {"type": "json_object"}, "max_tokens": 100,
        "__naim_max_prompt_tokens": 1000}
input_messages = {"messages": base["messages"], "model": "synthetic",
                  "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True}
controls = 0


def control(payload, replies, expected_status=200, expected_code=None, raw=None,
            inspect=False, admitted=None):
    global controls
    captures, failures = [], []

    class Peer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
            index = len(captures)
            captures.append((self.command, self.path, body))
            if index >= len(replies):
                failures.append("unexpected tokenizer operation")
                self.send_response(500)
                self.end_headers()
                return
            method, path, expected_body, status, result = replies[index]
            if (self.command, self.path, body) != (method, path, expected_body):
                failures.append("tokenizer operation or exact body changed")
            result = result if isinstance(result, bytes) else wire(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)

        do_POST = handle_request
        do_GET = handle_request

    server = ThreadingHTTPServer(("127.0.0.1", 0), Peer)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    source = wire(payload) if raw is None else raw
    try:
        # The runtime adapter must remove /v1 for tokenizer operations.
        result = subprocess.run([sys.argv[1], f"http://127.0.0.1:{server.server_port}/v1",
                                 "prompt-inspect" if inspect else "prompt-budget"],
                                input=source, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stdout
        actual = json.loads(result.stdout)
        assert actual["status"] == expected_status, actual
        if expected_code:
            assert actual["body"]["error"]["code"] == expected_code, actual
        elif inspect:
            assert actual["body"]["schema"] == "naim.prompt-budget.v1", actual
            assert actual["body"]["admitted"] is admitted, actual
            assert actual["body"]["generation_calls"] == 0, actual
            assert actual["headers"]["x-naim-context-mode"] == "provided_only", actual
        else:
            expected = {key: value for key, value in payload.items() if key != "__naim_max_prompt_tokens"}
            expected_text = source if "__naim_max_prompt_tokens" not in payload else wire(expected)
            assert actual["body_text"] == expected_text, "forwarded payload bytes changed"
        assert len(captures) == len(replies) and not failures, (captures, failures)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        assert not worker.is_alive()
    controls += 1


def tokenize(result, status=200, value=input_messages):
    return ("POST", "/tokenize", wire(value), status, result)


without = {key: value for key, value in base.items() if key != "__naim_max_prompt_tokens"}
control(without, [], raw=json.dumps(without, ensure_ascii=False, indent=2))
control({**base, "__naim_max_prompt_tokens": 0}, [])
control(base, [tokenize({"count": 8, "max_model_len": 1024})])
control({**base, "__naim_max_prompt_tokens": 8}, [tokenize({"count": 9, "max_model_len": 1024})],
        400, "context_length_exceeded")
control(base, [tokenize({"count": 0, "max_model_len": 356})], 400, "context_length_exceeded")
control(base, [tokenize({"count": 668, "max_model_len": 1024})])
control(base, [tokenize({"count": 669, "max_model_len": 1024})], 400, "context_length_exceeded")
control(base, [tokenize({"count": 5}), ("GET", "/props", "", 200,
              {"default_generation_settings": {"n_ctx": 4096}})])
rendered = {"content": "<bos> synthetic", "add_special": True, "parse_special": True}
llama = [tokenize({"tokens": [1]}),
         ("POST", "/apply-template", wire(input_messages), 200, {"prompt": "<bos> synthetic"}),
         tokenize({"tokens": [1, 2, 3]}, value=rendered),
         ("GET", "/props", "", 200, {"default_generation_settings": {"n_ctx": 4096}})]
control(base, llama)
control(base, llama[:2] + [tokenize({"tokens": ["wrong"]}, value=rendered)],
        503, "token_count_unavailable")
control(base, [tokenize({}, status=500)], 503, "token_count_unavailable")
control(base, [tokenize({"count": 5}), ("GET", "/props", "", 200, {})],
        503, "token_count_unavailable")
# Reject invalid output reservations before sending any prompt upstream.
for invalid_output in (0, -1):
    control({**base, "max_tokens": invalid_output}, [], 503, "token_count_unavailable")
control(base, [tokenize(b"not-json")], 503, "token_count_unavailable")
control(base, [tokenize({"tokens": [1]}),
              ("POST", "/apply-template", wire(input_messages), 200, {"prompt": ""})],
        503, "token_count_unavailable")
control(base, [tokenize({"count": 8, "max_model_len": 1024})], inspect=True, admitted=True)
control(base, [tokenize({"count": 669, "max_model_len": 1024})], inspect=True, admitted=False)
control(without, [tokenize({"count": 8, "max_model_len": 1024})], inspect=True, admitted=True)
control(base, [tokenize({}, status=503)], 503, "token_count_unavailable", inspect=True)
print(json.dumps({"controls": controls, "passed": True, "models": 0}))
