#!/usr/bin/env python3
"""
Demo server for PS4 LLM Studio (runs on your PC, no compiler needed).

It serves the exact same web UI and API as the PS4 app, but answers with a
fake streaming model so you can test the chat page on your phone right now:

    python scripts/mock_server.py
    -> open http://<your-pc-ip>:1234

The real PS4 app (src/*.c) exposes the same endpoints with llama.cpp behind it.
"""
import json
import os
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
PORT = int(os.environ.get("PS4LLM_PORT", "1234"))

MODELS = [
    {
        "id": "demo-qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "name": "demo-qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "file": "demo-qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "arch": "qwen2",
        "quant": "Q4_K_M",
        "size": 491000000,
        "loaded": True,
    }
]

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}


def demo_answer(messages):
    last = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last = m.get("content", "")
            break
    return (
        "سلام! 👋 این پاسخ **آزمایشی** از سرور دموی PS4 LLM Studio است.\n\n"
        "روی PS4 واقعی، همین صفحه با مدل GGUF داخل کنسول (llama.cpp) جواب می‌دهد.\n\n"
        f"شما نوشتید: «{last[:200]}»\n\n"
        "برای تست: یک `curl` هم به `/v1/chat/completions` بزنید."
    )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("  %s - %s\n" % (self.address_string(), fmt % args))

    # ------------------------------------------------------------ helpers
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, code, msg):
        self.send_json(code, {"error": {"message": msg, "type": "server_error", "code": code}})

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    # ------------------------------------------------------------ GET
    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in STATIC:
            fname, ctype = STATIC[path]
            with open(os.path.join(WEB, fname), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.cors()
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/health":
            self.send_json(200, {"status": "ok", "backend": "python-demo (not PS4)", "model": MODELS[0]["name"]})
            return

        if path in ("/api/info", "/api/ps4"):
            self.send_json(200, {
                "app": "PS4 LLM Studio (demo)", "version": "1.0.0",
                "backend": "python-demo", "ip": local_ip(), "port": PORT,
                "threads": 4, "ctx": 2048, "models": len(MODELS), "api": "/v1",
            })
            return

        if path == "/api/models":
            self.send_json(200, {"models": MODELS, "dir": "demo"})
            return

        if path == "/v1/models":
            self.send_json(200, {
                "object": "list",
                "data": [{"id": m["id"], "object": "model", "created": int(time.time()), "owned_by": "ps4"} for m in MODELS],
            })
            return

        self.send_error_json(404, "not found")

    # ------------------------------------------------------------ POST
    def do_POST(self):
        path = self.path.split("?", 1)[0]

        if path == "/api/upload":
            n = int(self.headers.get("Content-Length") or 0)
            left = n
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                left -= len(chunk)
            self.send_json(200 if left == 0 else 400, {"ok": left == 0, "size": n - left})
            return

        if path == "/api/load":
            self.read_body()
            self.send_json(200, {"ok": True, "model": MODELS[0]["name"]})
            return

        if path == "/api/unload":
            self.read_body()
            self.send_json(200, {"ok": True})
            return

        if path in ("/v1/chat/completions", "/v1/completions", "/api/chat"):
            self.handle_generate(path)
            return

        self.send_error_json(404, "unknown endpoint")

    # ------------------------------------------------------------ generation
    def handle_generate(self, path):
        try:
            req = json.loads(self.read_body() or b"{}")
        except Exception:
            self.send_error_json(400, "invalid JSON")
            return

        ollama = path == "/api/chat"
        legacy = path == "/v1/completions"
        stream = bool(req.get("stream", True if ollama else False))
        messages = req.get("messages")
        if not messages and legacy and req.get("prompt"):
            messages = [{"role": "user", "content": str(req["prompt"])}]
        if not messages:
            self.send_error_json(400, "messages[] is required")
            return

        model = req.get("model") or MODELS[0]["id"]
        text = demo_answer(messages)
        pieces = []
        buf = ""
        for ch in text:
            buf += ch
            if len(buf) >= 3 or ch in " \n":
                pieces.append(buf)
                buf = ""
        if buf:
            pieces.append(buf)
        ptok = sum(len(m.get("content", "")) for m in messages) // 3
        ctok = len(text) // 3
        created = int(time.time())

        if not stream:
            if ollama:
                self.send_json(200, {"model": model, "created_at": str(created),
                                     "message": {"role": "assistant", "content": text},
                                     "done": True, "prompt_eval_count": ptok, "eval_count": ctok})
            elif legacy:
                self.send_json(200, {"id": "cmpl-demo", "object": "text_completion", "created": created, "model": model,
                                     "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}})
            else:
                self.send_json(200, {"id": "chatcmpl-demo", "object": "chat.completion", "created": created, "model": model,
                                     "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}})
            return

        # streaming
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson" if ollama else "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.cors()
        self.end_headers()
        self.close_connection = True

        def write(s):
            try:
                self.wfile.write(s.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return False
            return True

        if ollama:
            for p in pieces:
                chunk = {"model": model, "created_at": str(created),
                         "message": {"role": "assistant", "content": p}, "done": False}
                if not write(json.dumps(chunk, ensure_ascii=False) + "\n"):
                    return
                time.sleep(0.03)
            write(json.dumps({"model": model, "created_at": str(created), "message": {"role": "assistant", "content": ""},
                              "done": True, "prompt_eval_count": ptok, "eval_count": ctok}) + "\n")
            return

        if not legacy:
            first = {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
            write("data: " + json.dumps(first, ensure_ascii=False) + "\n\n")

        for p in pieces:
            if legacy:
                obj = {"id": "cmpl-demo", "object": "text_completion", "created": created, "model": model,
                       "choices": [{"index": 0, "text": p, "finish_reason": None}]}
            else:
                obj = {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
            if not write("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"):
                return
            time.sleep(0.03)

        final = {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, ("text" if legacy else "delta"): ("" if legacy else {}), "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}}
        write("data: " + json.dumps(final, ensure_ascii=False) + "\n\ndata: [DONE]\n\n")


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 53))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    ip = local_ip()
    print("")
    print("  PS4 LLM Studio - DEMO server (not the PS4 app, fake replies)")
    print("  ----------------------------------------------------------")
    print(f"  On this PC       : http://localhost:{PORT}")
    print(f"  On your phone    : http://{ip}:{PORT}   (same Wi-Fi)")
    print(f"  OpenAI API base  : http://{ip}:{PORT}/v1")
    print("  Ctrl+C to stop")
    print("")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
