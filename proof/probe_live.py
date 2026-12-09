"""Live probe: does a tool call survive the trip through the LiteLLM proxy unchanged?

Usage: python probe_live.py <proxy_base> <ollama_base> <proxy_model> <ollama_model>

For each scenario it asks Ollama directly (the yardstick), then each proxy endpoint, streamed and not, and checks:
  - every call has a non-empty id, and ids within a turn are distinct;
  - the calls (names and parsed arguments, with their JSON types) equal what Ollama itself returned for the same prompt;
  - a follow-up turn that sends the tool results back with those ids returns HTTP 200.
Lines starting with "DIFF" or "FAIL" are findings; everything else is context.
"""
import json
import sys

import requests

PROXY, OLLAMA, PMODEL, OMODEL = sys.argv[1:5]
KEY = {"Authorization": "Bearer proof-local-key"}
T = 600

TOOLS = {
    "get_server_time": {"description": "Returns the server's current time. Takes no arguments.",
                        "parameters": {"type": "object", "properties": {}}},
    "get_weather": {"description": "Returns the weather for one city.",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    "create_refund": {"description": "Refunds part of a payment. amount is an integer number of paise.",
                      "parameters": {"type": "object", "properties": {
                          "payment_id": {"type": "string"}, "amount": {"type": "integer"},
                          "meta": {"type": "object", "properties": {"reason": {"type": "string"}, "notify": {"type": "boolean"}}}},
                          "required": ["payment_id", "amount", "meta"]}},
}
SCENARIOS = [
    ("no_args", ["get_server_time"], "What time is it on the server? Use the tool."),
    ("parallel", ["get_weather"], "Get the weather in Pune and in Delhi. Call the tool once for each city, both now."),
    ("non_ascii", ["get_weather"], "Use the tool to get the weather for the city written exactly as: मुंबई"),
    ("typed_nested", ["create_refund"],
     "Refund 45000 paise on payment pay_9Xk2 with meta reason 'duplicate ₹450 charge' and notify true. Use the tool."),
]


def tool_defs(names, style):
    out = []
    for n in names:
        t = TOOLS[n]
        if style == "openai":
            out.append({"type": "function", "function": {"name": n, **t}})
        elif style == "anthropic":
            out.append({"name": n, "description": t["description"], "input_schema": t["parameters"]})
        else:
            out.append({"type": "function", "name": n, **t})
    return out


def sse(resp):
    for raw in resp.iter_lines(decode_unicode=True):
        if raw and raw.startswith("data:"):
            d = raw[5:].strip()
            if d and d != "[DONE]":
                yield json.loads(d)


def parse_args(a):
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a) if a else {}
    except ValueError:
        return {"<unparseable>": a}


def norm(calls):
    return sorted((c["name"], json.dumps(c["args"], sort_keys=True, ensure_ascii=False)) for c in calls)


def direct(names, prompt, stream):
    body = {"model": OMODEL, "stream": stream, "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt}], "tools": tool_defs(names, "openai")}
    r = requests.post(f"{OLLAMA}/api/chat", json=body, stream=stream, timeout=T)
    r.encoding = "utf-8"
    calls = []
    for line in (r.iter_lines(decode_unicode=True) if stream else [r.text]):
        if line:
            for c in json.loads(line).get("message", {}).get("tool_calls") or []:
                calls.append({"id": c.get("id"), "name": c["function"]["name"], "args": parse_args(c["function"].get("arguments"))})
    return calls


def via_chat(names, prompt, stream):
    msgs = [{"role": "user", "content": prompt}]
    r = requests.post(f"{PROXY}/v1/chat/completions", headers=KEY, stream=stream, timeout=T,
                      json={"model": PMODEL, "messages": msgs, "stream": stream, "temperature": 0, "tools": tool_defs(names, "openai")})
    r.raise_for_status(); r.encoding = "utf-8"
    if stream:
        acc = {}
        for ev in sse(r):
            for d in (ev.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") or []:
                c = acc.setdefault(d.get("index", 0), {"id": None, "name": "", "raw": ""})
                c["id"] = c["id"] or d.get("id")
                fn = d.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["raw"] += fn.get("arguments") or ""
        calls = [{"id": c["id"], "name": c["name"], "args": parse_args(c["raw"])} for _, c in sorted(acc.items())]
    else:
        calls = [{"id": c.get("id"), "name": c["function"]["name"], "args": parse_args(c["function"]["arguments"])}
                 for c in r.json()["choices"][0]["message"].get("tool_calls") or []]
    follow = None
    if calls:
        m2 = msgs + [{"role": "assistant", "content": None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}} for c in calls]}]
        m2 += [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in calls]
        f = requests.post(f"{PROXY}/v1/chat/completions", headers=KEY, timeout=T, json={"model": PMODEL, "messages": m2, "temperature": 0})
        follow = f.status_code if f.ok else f"{f.status_code} {f.text[:160]}"
    return calls, follow


def via_messages(names, prompt, stream):
    msgs = [{"role": "user", "content": prompt}]
    r = requests.post(f"{PROXY}/v1/messages", headers=KEY, stream=stream, timeout=T,
                      json={"model": PMODEL, "max_tokens": 512, "stream": stream, "messages": msgs, "tools": tool_defs(names, "anthropic")})
    r.raise_for_status(); r.encoding = "utf-8"
    if stream:
        blocks = {}
        for ev in sse(r):
            if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                b = ev["content_block"]
                blocks[ev["index"]] = {"id": b.get("id"), "name": b["name"], "start_input": b.get("input"), "raw": ""}
            elif ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "input_json_delta" and ev["index"] in blocks:
                blocks[ev["index"]]["raw"] += ev["delta"].get("partial_json") or ""
        calls = [{"id": b["id"], "name": b["name"], "args": parse_args(b["raw"]) if b["raw"] else (b["start_input"] or {})}
                 for _, b in sorted(blocks.items())]
    else:
        calls = [{"id": b.get("id"), "name": b["name"], "args": b.get("input") or {}} for b in r.json().get("content", []) if b.get("type") == "tool_use"]
    follow = None
    if calls:
        m2 = msgs + [{"role": "assistant", "content": [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in calls]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": "ok"} for c in calls]}]
        f = requests.post(f"{PROXY}/v1/messages", headers=KEY, timeout=T, json={"model": PMODEL, "max_tokens": 256, "messages": m2})
        follow = f.status_code if f.ok else f"{f.status_code} {f.text[:160]}"
    return calls, follow


def via_responses(names, prompt, stream):
    r = requests.post(f"{PROXY}/v1/responses", headers=KEY, stream=stream, timeout=T,
                      json={"model": PMODEL, "input": prompt, "stream": stream, "tools": tool_defs(names, "responses")})
    r.raise_for_status(); r.encoding = "utf-8"
    items = ([ev["item"] for ev in sse(r) if ev.get("type") == "response.output_item.done" and ev["item"].get("type") == "function_call"]
             if stream else [o for o in r.json().get("output", []) if o.get("type") == "function_call"])
    calls = [{"id": i.get("call_id"), "name": i["name"], "args": parse_args(i.get("arguments"))} for i in items]
    follow = None
    if calls:
        inp = [{"role": "user", "content": prompt}]
        inp += [{"type": "function_call", "call_id": c["id"], "name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)} for c in calls]
        inp += [{"type": "function_call_output", "call_id": c["id"], "output": "ok"} for c in calls]
        f = requests.post(f"{PROXY}/v1/responses", headers=KEY, timeout=T, json={"model": PMODEL, "input": inp})
        follow = f.status_code if f.ok else f"{f.status_code} {f.text[:160]}"
    return calls, follow


def show(calls):
    return json.dumps([{"name": c["name"], "args": c["args"]} for c in calls], ensure_ascii=False)


findings = 0
for key, names, prompt in SCENARIOS:
    ref = direct(names, prompt, False)
    ref_s = direct(names, prompt, True)
    print(f"\n## {key}\nollama direct          stream=False {show(ref)}\nollama direct          stream=True  {show(ref_s)}", flush=True)
    for label, fn in (("/v1/chat/completions", via_chat), ("/v1/messages", via_messages), ("/v1/responses", via_responses)):
        for stream in (False, True):
            try:
                calls, follow = fn(names, prompt, stream)
            except Exception as e:
                findings += 1
                print(f"FAIL {label:20} stream={str(stream):5} {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            ids = [c["id"] for c in calls]
            problems = []
            if not calls:
                problems.append("no tool call")
            if any(not isinstance(i, str) or not i for i in ids):
                problems.append(f"missing id {ids}")
            if len(set(ids)) != len(ids):
                problems.append(f"duplicate ids {ids}")
            if calls and follow != 200:
                problems.append(f"follow-up turn failed: {follow}")
            if norm(calls) != norm(ref):
                problems.append(f"calls differ from Ollama's own: {show(calls)}")
            tag = "DIFF" if problems else "ok  "
            findings += bool(problems)
            print(f"{tag} {label:20} stream={str(stream):5} n={len(calls)} " + ("; ".join(problems) if problems else show(calls)), flush=True)
print(f"\nfindings: {findings}")
