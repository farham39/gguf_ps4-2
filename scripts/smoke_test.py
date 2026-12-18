#!/usr/bin/env python3
"""Smoke test for PS4 LLM Studio API. Works against the mock server and the real app:
    python scripts/smoke_test.py [base_url]
"""
import json
import sys
import urllib.request
import urllib.error

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:1234").rstrip("/")
fails = 0


def check(name, cond, extra=""):
    global fails
    print(("  PASS  " if cond else "  FAIL  ") + name + (("  -- " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        fails += 1


def http(method, path, body=None, raw=False):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            payload = res.read()
            return res.status, (payload if raw else payload.decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main():
    print("Testing", BASE)

    code, txt = http("GET", "/")
    check("GET / serves the web UI", code == 200 and "PS4 LLM Studio" in txt, code)

    code, txt = http("GET", "/health")
    j = json.loads(txt) if code == 200 else {}
    check("GET /health", code == 200 and j.get("status") == "ok", (code, txt[:120]))
    print("        backend:", j.get("backend"), "| loaded model:", repr(j.get("model")))

    code, txt = http("GET", "/v1/models")
    j = json.loads(txt) if code == 200 else {}
    data = j.get("data") or []
    check("GET /v1/models", code == 200 and j.get("object") == "list" and len(data) > 0, (code, txt[:160]))
    model = data[0]["id"] if data else "demo"

    body = {"model": model, "messages": [{"role": "user", "content": "سلام"}], "max_tokens": 64, "stream": False}
    code, txt = http("POST", "/v1/chat/completions", body)
    j = json.loads(txt) if code == 200 else {}
    content = ""
    try:
        content = j["choices"][0]["message"]["content"]
    except Exception:
        pass
    check("POST /v1/chat/completions (non-stream)", code == 200 and len(content) > 0, (code, txt[:200]))
    print("        usage:", j.get("usage"))

    body["stream"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    got, done, usage, chunks = "", False, None, 0
    with urllib.request.urlopen(req, timeout=300) as res:
        ctype = res.headers.get("Content-Type", "")
        for raw in res:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                continue
            obj = json.loads(payload)
            chunks += 1
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                got += delta["content"]
            if obj.get("usage"):
                usage = obj["usage"]
    check("POST /v1/chat/completions (stream)", "text/event-stream" in ctype and done and len(got) > 0,
          (ctype, done, len(got)))
    print("        chunks:", chunks, "| chars:", len(got), "| usage:", usage)

    code, txt = http("POST", "/api/chat", {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False})
    ok = False
    if code == 200:
        try:
            ok = bool(json.loads(txt)["message"]["content"])
        except Exception:
            ok = False
    check("POST /api/chat (ollama compat)", ok, (code, txt[:160]))

    code, txt = http("POST", "/v1/chat/completions", {"messages": []})
    check("empty messages rejected with 400", code == 400, code)

    print("")
    print("RESULT:", "ALL PASSED" if fails == 0 else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
