"""Container side of the Ollama bridge: relays HTTP requests from stdin to the container's local Ollama.

SSH port forwarding is disabled on the GPU container, so gpu_run/ollama_bridge.py (Windows) runs this over an
`ssh ... python3 ollama_relay.py` exec channel. Stdlib only.

Protocol (both directions): one JSON header line, then header["n"] raw body bytes.
  request  {"id": 7, "method": "POST", "path": "/api/chat", "n": 1234}
  response {"id": 7, "status": 200, "ctype": "application/json", "n": 5678}
Requests run concurrently; responses are written whole under a lock, in completion order.
"""

import json
import os
import sys
import threading
import urllib.error
import urllib.request

UPSTREAM = os.environ.get("OLLAMA_UPSTREAM", "http://127.0.0.1:11434").rstrip("/")
TIMEOUT_S = float(os.environ.get("OLLAMA_RELAY_TIMEOUT", "600"))

out = sys.stdout.buffer
sys.stdout = sys.stderr  # stray prints must not corrupt the protocol
lock = threading.Lock()


def reply(rid, status, ctype, body):
    with lock:
        out.write(json.dumps({"id": rid, "status": status, "ctype": ctype, "n": len(body)}).encode() + b"\n" + body)
        out.flush()


def handle(rid, method, path, body):
    req = urllib.request.Request(UPSTREAM + path, data=body or None, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            reply(rid, r.status, r.headers.get("Content-Type", "application/json"), r.read())
    except urllib.error.HTTPError as e:
        reply(rid, e.code, e.headers.get("Content-Type", "text/plain"), e.read())
    except Exception as e:  # upstream down / timeout -> 502 so the client sees a normal HTTP error
        reply(rid, 502, "text/plain", f"ollama_relay: {type(e).__name__}: {e}".encode())


def main():
    inp = sys.stdin.buffer
    print(f"ollama_relay ready -> {UPSTREAM}", flush=True)
    while True:
        line = inp.readline()
        if not line:
            return
        h = json.loads(line)
        body = inp.read(h["n"]) if h["n"] else b""
        threading.Thread(target=handle, args=(h["id"], h["method"], h["path"], body), daemon=True).start()


if __name__ == "__main__":
    main()
