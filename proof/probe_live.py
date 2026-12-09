"""Live probe: tool-call ids for Ollama tool calls, direct and through the LiteLLM proxy.

Usage: python probe_live.py <proxy_base> <ollama_base> <proxy_model> <ollama_model>
Prints one line per case: endpoint, stream or not, tool, the id(s) the client received, and whether a follow-up turn
that sends the tool result back with that id succeeds.
"""
import json
import sys

import requests

PROXY, OLLAMA, PMODEL, OMODEL = sys.argv[1:5]
KEY = {"Authorization": "Bearer proof-local-key"}

TOOLS = {
    "no_args": {"name": "get_server_time", "description": "Returns the server's current time. Takes no arguments.",
                "parameters": {"type": "object", "properties": {}}},
    "with_args": {"name": "get_weather", "description": "Returns the weather for a city.",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
}
PROMPTS = {"no_args": "What time is it on the server? Use the tool.", "with_args": "What's the weather in Pune? Use the tool."}


def sse_events(resp):
    for raw in resp.iter_lines(decode_unicode=True):
        if raw and raw.startswith("data:"):
            data = raw[5:].strip()
            if data and data != "[DONE]":
                yield json.loads(data)


def report(endpoint, stream, tool, ids, extra="", follow=None):
    ok = all(isinstance(i, str) and i for i in ids) and len(ids) > 0
    print(f"{endpoint:22} stream={str(stream):5} tool={tool:9} ids={ids} {'OK ' if ok else 'MISSING_ID'} {extra}"
          + (f" | follow-up turn: {follow}" if follow else ""), flush=True)


def direct_ollama(tool, stream):
    body = {"model": OMODEL, "stream": stream, "options": {"temperature": 0},
            "messages": [{"role": "user", "content": PROMPTS[tool]}],
            "tools": [{"type": "function", "function": TOOLS[tool]}]}
    r = requests.post(f"{OLLAMA}/api/chat", json=body, stream=stream, timeout=600)
    calls = []
    lines = r.iter_lines(decode_unicode=True) if stream else [r.text]
    for line in lines:
        if line:
            calls += json.loads(line).get("message", {}).get("tool_calls") or []
    print(f"{'ollama /api/chat':22} stream={str(stream):5} tool={tool:9} raw tool_calls={json.dumps(calls)}", flush=True)


def chat(tool, stream):
    msgs = [{"role": "user", "content": PROMPTS[tool]}]
    body = {"model": PMODEL, "messages": msgs, "stream": stream, "temperature": 0,
            "tools": [{"type": "function", "function": TOOLS[tool]}]}
    r = requests.post(f"{PROXY}/v1/chat/completions", json=body, headers=KEY, stream=stream, timeout=600)
    r.raise_for_status()
    if stream:
        calls = {}
        for ev in sse_events(r):
            for d in (ev.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") or []:
                c = calls.setdefault(d.get("index", 0), {"id": None, "name": "", "arguments": ""})
                c["id"] = c["id"] or d.get("id")
                fn = d.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
        calls = [calls[k] for k in sorted(calls)]
    else:
        tc = r.json()["choices"][0]["message"].get("tool_calls") or []
        calls = [{"id": c.get("id"), "name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in tc]
    ids = [c["id"] for c in calls]
    follow = None
    if calls:
        msgs2 = msgs + [{"role": "assistant", "content": None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
            for c in calls]}] + [{"role": "tool", "tool_call_id": c["id"], "content": "12:00 UTC" if tool == "no_args" else "sunny, 24 C"} for c in calls]
        r2 = requests.post(f"{PROXY}/v1/chat/completions", json={"model": PMODEL, "messages": msgs2, "temperature": 0},
                           headers=KEY, timeout=600)
        follow = f"HTTP {r2.status_code}" + ("" if r2.ok else f" {r2.text[:160]}")
    report("/v1/chat/completions", stream, tool, ids, f"calls={json.dumps(calls)}", follow)


def messages(tool, stream):
    t = TOOLS[tool]
    msgs = [{"role": "user", "content": PROMPTS[tool]}]
    body = {"model": PMODEL, "max_tokens": 256, "stream": stream, "messages": msgs,
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}]}
    r = requests.post(f"{PROXY}/v1/messages", json=body, headers=KEY, stream=stream, timeout=600)
    r.raise_for_status()
    if stream:
        blocks = [ev["content_block"] for ev in sse_events(r)
                  if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "tool_use"]
    else:
        blocks = [b for b in r.json().get("content", []) if b.get("type") == "tool_use"]
    ids = [b.get("id") for b in blocks]
    follow = None
    if blocks:
        msgs2 = msgs + [{"role": "assistant", "content": [{"type": "tool_use", "id": b.get("id"), "name": b["name"], "input": b.get("input") or {}} for b in blocks]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": b.get("id"), "content": "ok"} for b in blocks]}]
        r2 = requests.post(f"{PROXY}/v1/messages", json={"model": PMODEL, "max_tokens": 128, "messages": msgs2}, headers=KEY, timeout=600)
        follow = f"HTTP {r2.status_code}" + ("" if r2.ok else f" {r2.text[:160]}")
    report("/v1/messages", stream, tool, ids, f"blocks={json.dumps(blocks)}", follow)


def responses(tool, stream):
    t = TOOLS[tool]
    body = {"model": PMODEL, "input": PROMPTS[tool], "stream": stream,
            "tools": [{"type": "function", "name": t["name"], "description": t["description"], "parameters": t["parameters"]}]}
    r = requests.post(f"{PROXY}/v1/responses", json=body, headers=KEY, stream=stream, timeout=600)
    r.raise_for_status()
    if stream:
        items = [ev["item"] for ev in sse_events(r) if ev.get("type") == "response.output_item.done" and ev["item"].get("type") == "function_call"]
    else:
        items = [o for o in r.json().get("output", []) if o.get("type") == "function_call"]
    ids = [i.get("call_id") for i in items]
    follow = None
    if items:
        inp = [{"role": "user", "content": PROMPTS[tool]}] + [
            {"type": "function_call", "call_id": i.get("call_id"), "name": i["name"], "arguments": i.get("arguments") or "{}"} for i in items] + [
            {"type": "function_call_output", "call_id": i.get("call_id"), "output": "ok"} for i in items]
        r2 = requests.post(f"{PROXY}/v1/responses", json={"model": PMODEL, "input": inp}, headers=KEY, timeout=600)
        follow = f"HTTP {r2.status_code}" + ("" if r2.ok else f" {r2.text[:160]}")
    report("/v1/responses", stream, tool, ids, f"items={json.dumps([{k: i.get(k) for k in ('call_id', 'name', 'arguments')} for i in items])}", follow)


for tool in ("no_args", "with_args"):
    for stream in (False, True):
        direct_ollama(tool, stream)
for fn in (chat, messages, responses):
    for tool in ("no_args", "with_args"):
        for stream in (False, True):
            try:
                fn(tool, stream)
            except Exception as e:  # report and keep going: one broken case must not hide the others
                print(f"{fn.__name__:22} stream={str(stream):5} tool={tool:9} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
