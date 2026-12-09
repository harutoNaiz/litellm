"""Discovery probe: a thinking model that calls tools, direct and through every LiteLLM proxy endpoint.

Usage: python probe_thinking.py <proxy_base> <ollama_base> <proxy_model> <ollama_model>

For each prompt, Ollama is asked directly with think=true (the yardstick), then each endpoint, streamed and not,
with and without reasoning_effort. Checks:
  - the tool calls (names + parsed arguments) equal Ollama's own;
  - no reasoning text leaks into the answer text, and no "<think>" tags reach the client;
  - when Ollama returned thinking, the client gets reasoning (reported, not required: endpoints differ).
"DIFF" lines are findings.
"""
import json
import sys

import requests

PROXY, OLLAMA, PMODEL, OMODEL = sys.argv[1:5]
KEY = {"Authorization": "Bearer proof-local-key"}
T = 900
TOOL = {"name": "get_weather", "description": "Returns the weather for one city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
PROMPTS = {
    "one_call": "What's the weather in Pune? Use the tool.",
    "two_calls": "Get the weather in Pune and in Delhi. Call the tool once for each city.",
}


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


def direct(prompt):
    body = {"model": OMODEL, "stream": False, "think": True, "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt}], "tools": [{"type": "function", "function": TOOL}]}
    m = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=T).json()["message"]
    calls = [{"name": c["function"]["name"], "args": parse_args(c["function"].get("arguments"))} for c in m.get("tool_calls") or []]
    return calls, m.get("thinking") or "", m.get("content") or ""


def chat(prompt, stream, effort):
    body = {"model": PMODEL, "messages": [{"role": "user", "content": prompt}], "stream": stream, "temperature": 0,
            "tools": [{"type": "function", "function": TOOL}]}
    if effort:
        body["reasoning_effort"] = effort
    r = requests.post(f"{PROXY}/v1/chat/completions", json=body, headers=KEY, stream=stream, timeout=T)
    r.raise_for_status(); r.encoding = "utf-8"
    if stream:
        acc, text, reasoning = {}, "", ""
        for ev in sse(r):
            d = (ev.get("choices") or [{}])[0].get("delta", {})
            text += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                c = acc.setdefault(tc.get("index", 0), {"name": "", "raw": ""})
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["raw"] += fn.get("arguments") or ""
        calls = [{"name": c["name"], "args": parse_args(c["raw"])} for _, c in sorted(acc.items())]
        return calls, reasoning, text
    m = r.json()["choices"][0]["message"]
    calls = [{"name": c["function"]["name"], "args": parse_args(c["function"]["arguments"])} for c in m.get("tool_calls") or []]
    return calls, m.get("reasoning_content") or "", m.get("content") or ""


def messages(prompt, stream, effort):
    body = {"model": PMODEL, "max_tokens": 2048, "stream": stream, "messages": [{"role": "user", "content": prompt}],
            "tools": [{"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["parameters"]}]}
    if effort:
        body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
    r = requests.post(f"{PROXY}/v1/messages", json=body, headers=KEY, stream=stream, timeout=T)
    r.raise_for_status(); r.encoding = "utf-8"
    if stream:
        blocks, text, reasoning = {}, "", ""
        for ev in sse(r):
            if ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                blocks[ev["index"]] = {"name": ev["content_block"]["name"], "raw": ""}
            elif ev.get("type") == "content_block_delta":
                d = ev["delta"]
                if d.get("type") == "input_json_delta" and ev["index"] in blocks:
                    blocks[ev["index"]]["raw"] += d.get("partial_json") or ""
                elif d.get("type") == "text_delta":
                    text += d.get("text") or ""
                elif d.get("type") == "thinking_delta":
                    reasoning += d.get("thinking") or ""
        return [{"name": b["name"], "args": parse_args(b["raw"])} for _, b in sorted(blocks.items())], reasoning, text
    content = r.json().get("content", [])
    calls = [{"name": b["name"], "args": b.get("input") or {}} for b in content if b.get("type") == "tool_use"]
    return (calls, "".join(b.get("thinking", "") for b in content if b.get("type") == "thinking"),
            "".join(b.get("text", "") for b in content if b.get("type") == "text"))


def responses(prompt, stream, effort):
    body = {"model": PMODEL, "input": prompt, "stream": stream,
            "tools": [{"type": "function", "name": TOOL["name"], "description": TOOL["description"], "parameters": TOOL["parameters"]}]}
    if effort:
        body["reasoning"] = {"effort": effort}
    r = requests.post(f"{PROXY}/v1/responses", json=body, headers=KEY, stream=stream, timeout=T)
    r.raise_for_status(); r.encoding = "utf-8"
    out = [ev["item"] for ev in sse(r) if ev.get("type") == "response.output_item.done"] if stream else r.json().get("output", [])
    calls = [{"name": o["name"], "args": parse_args(o.get("arguments"))} for o in out if o.get("type") == "function_call"]
    text = "".join(c.get("text", "") for o in out if o.get("type") == "message" for c in o.get("content", []))
    reasoning = "".join(s.get("text", "") for o in out if o.get("type") == "reasoning" for s in (o.get("summary") or []) + (o.get("content") or []))
    return calls, reasoning, text


findings = 0
for key, prompt in PROMPTS.items():
    ref_calls, ref_thinking, ref_text = direct(prompt)
    print(f"\n## {key}\nollama direct think=true: calls={json.dumps(ref_calls, ensure_ascii=False)} thinking={len(ref_thinking)} chars content={json.dumps(ref_text[:60], ensure_ascii=False)}", flush=True)
    for label, fn in (("/v1/chat/completions", chat), ("/v1/messages", messages), ("/v1/responses", responses)):
        for effort in (None, "low"):
            for stream in (False, True):
                tag = f"{label:20} stream={str(stream):5} reasoning={str(effort):4}"
                try:
                    calls, reasoning, text = fn(prompt, stream, effort)
                except Exception as e:
                    findings += 1
                    print(f"FAIL {tag} {type(e).__name__}: {str(e)[:220]}", flush=True)
                    continue
                problems = []
                if norm(calls) != norm(ref_calls):
                    problems.append(f"calls differ from Ollama's own: {json.dumps(calls, ensure_ascii=False)}")
                if "<think>" in text or "</think>" in text:
                    problems.append("think tags in the answer text")
                if ref_thinking and len(text) > 40 and ref_thinking[:40] in text:
                    problems.append("reasoning text leaked into the answer")
                findings += bool(problems)
                info = f"reasoning={len(reasoning)} chars text={json.dumps(text[:50], ensure_ascii=False)}"
                print(f"{'DIFF' if problems else 'ok  '} {tag} n={len(calls)} {info}" + (" | " + "; ".join(problems) if problems else ""), flush=True)
print(f"\nfindings: {findings}")
