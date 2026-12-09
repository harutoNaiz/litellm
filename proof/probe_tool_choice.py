"""Live probe: does the LiteLLM proxy honour tool_choice for Ollama models?

Usage: python probe_tool_choice.py <proxy_base> <proxy_model>

Same prompt ("What time is it on the server? Use the tool.") with tools available, on every endpoint, streamed and not:
  auto      control: the model calls the tool
  none      the caller forbids tool calls: expect a text answer and no tool call
  required  informational (Ollama has no way to force a call)
  named     informational: tool_choice names get_weather while the prompt asks for the time
A line starting with "VIOLATION" means the response broke the caller's tool_choice.
"""
import json
import sys

import requests

PROXY, PMODEL = sys.argv[1:3]
KEY = {"Authorization": "Bearer proof-local-key"}
PROMPT = "What time is it on the server? Use the tool."
TOOLS = {
    "get_server_time": ("Returns the server's current time. Takes no arguments.", {"type": "object", "properties": {}}),
    "get_weather": ("Returns the weather for one city.",
                    {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
}
CHOICES = {
    "chat": {"auto": "auto", "none": "none", "required": "required",
             "named": {"type": "function", "function": {"name": "get_weather"}}},
    "messages": {"auto": {"type": "auto"}, "none": {"type": "none"}, "required": {"type": "any"},
                 "named": {"type": "tool", "name": "get_weather"}},
    "responses": {"auto": "auto", "none": "none", "required": "required", "named": {"type": "function", "name": "get_weather"}},
}


def sse(resp):
    for raw in resp.iter_lines(decode_unicode=True):
        if raw and raw.startswith("data:"):
            d = raw[5:].strip()
            if d and d != "[DONE]":
                yield json.loads(d)


def chat(choice, stream):
    body = {"model": PMODEL, "stream": stream, "temperature": 0, "messages": [{"role": "user", "content": PROMPT}],
            "tools": [{"type": "function", "function": {"name": n, "description": d, "parameters": p}} for n, (d, p) in TOOLS.items()],
            "tool_choice": choice}
    r = requests.post(f"{PROXY}/v1/chat/completions", json=body, headers=KEY, stream=stream, timeout=600)
    r.encoding = "utf-8"
    if not r.ok:
        return None, None, f"HTTP {r.status_code} {r.text[:200]}"
    if stream:
        names, text = {}, ""
        for ev in sse(r):
            d = (ev.get("choices") or [{}])[0].get("delta", {})
            text += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                names[tc.get("index", 0)] = names.get(tc.get("index", 0), "") + ((tc.get("function") or {}).get("name") or "")
        return list(names.values()), text, None
    m = r.json()["choices"][0]["message"]
    return [t["function"]["name"] for t in m.get("tool_calls") or []], m.get("content") or "", None


def messages(choice, stream):
    body = {"model": PMODEL, "max_tokens": 256, "stream": stream, "messages": [{"role": "user", "content": PROMPT}],
            "tools": [{"name": n, "description": d, "input_schema": p} for n, (d, p) in TOOLS.items()], "tool_choice": choice}
    r = requests.post(f"{PROXY}/v1/messages", json=body, headers=KEY, stream=stream, timeout=600)
    r.encoding = "utf-8"
    if not r.ok:
        return None, None, f"HTTP {r.status_code} {r.text[:200]}"
    if stream:
        names, text = [], ""
        for ev in sse(r):
            if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                names.append(ev["content_block"]["name"])
            if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                text += ev["delta"].get("text") or ""
        return names, text, None
    content = r.json().get("content", [])
    return ([b["name"] for b in content if b.get("type") == "tool_use"],
            "".join(b.get("text", "") for b in content if b.get("type") == "text"), None)


def responses(choice, stream):
    body = {"model": PMODEL, "input": PROMPT, "stream": stream, "tool_choice": choice,
            "tools": [{"type": "function", "name": n, "description": d, "parameters": p} for n, (d, p) in TOOLS.items()]}
    r = requests.post(f"{PROXY}/v1/responses", json=body, headers=KEY, stream=stream, timeout=600)
    r.encoding = "utf-8"
    if not r.ok:
        return None, None, f"HTTP {r.status_code} {r.text[:200]}"
    if stream:
        out = [ev["item"] for ev in sse(r) if ev.get("type") == "response.output_item.done"]
    else:
        out = r.json().get("output", [])
    names = [o["name"] for o in out if o.get("type") == "function_call"]
    text = "".join(c.get("text", "") for o in out if o.get("type") == "message" for c in o.get("content", []))
    return names, text, None


violations = 0
for label, fn, key in (("/v1/chat/completions", chat, "chat"), ("/v1/messages", messages, "messages"), ("/v1/responses", responses, "responses")):
    for kind in ("auto", "none", "required", "named"):
        for stream in (False, True):
            try:
                names, text, err = fn(CHOICES[key][kind], stream)
            except Exception as e:
                names, text, err = None, None, f"{type(e).__name__}: {str(e)[:200]}"
            if err:
                print(f"ERROR     {label:20} tool_choice={kind:8} stream={str(stream):5} {err}", flush=True)
                continue
            bad = kind == "none" and bool(names)
            violations += bad
            tag = "VIOLATION" if bad else ("info     " if kind in ("required", "named") else "ok       ")
            print(f"{tag} {label:20} tool_choice={kind:8} stream={str(stream):5} tool_calls={names} text={json.dumps((text or '')[:80], ensure_ascii=False)}", flush=True)
print(f"\nviolations of tool_choice=none: {violations}")
