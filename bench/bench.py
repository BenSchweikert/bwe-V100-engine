#!/usr/bin/env python3
"""Minimal OpenAI-compatible streaming bench for llama-server.

Measures TTFT and decode tok/s from SSE chunk timestamps, with N concurrent
requests. Stdlib only.
"""
import argparse, json, queue, threading, time, urllib.request

PROMPTS = [
    "Write a Python function that returns the nth Fibonacci number iteratively, with a docstring.",
    "Explain in 5 sentences why a V100 cannot use FlashAttention-3 kernels.",
    "Write a bash one-liner that finds the 10 largest files under /var.",
    "Summarise the CAP theorem for a database engineer, 6 sentences.",
    "Write a SQL query that finds duplicate emails in a users table.",
    "Implement a Rust function that reverses a linked list, with comments.",
    "Explain speculative decoding to a C++ developer, 6 sentences.",
    "Write a regex that validates an ISO-8601 date and explain each part.",
]


def one_request(base, model, prompt, max_tokens, temp, idx, out):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                j = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                d = ch.get("delta", {})
                piece = d.get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    text.append(piece)
    total = time.perf_counter() - t0
    ntok = (usage or {}).get("completion_tokens") or chunks
    out[idx] = {
        "ttft": ttft,
        "total": total,
        "tokens": ntok,
        "decode_tps": (ntok / (total - ttft)) if ttft and total > ttft else None,
        "text": "".join(text),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    results = [None] * a.requests
    wall0 = time.perf_counter()
    q = queue.Queue()
    for i in range(a.requests):
        q.put(i)

    def worker():
        while True:
            try:
                i = q.get_nowait()
            except queue.Empty:
                return
            one_request(a.base, a.model, PROMPTS[i % len(PROMPTS)], a.max_tokens,
                        a.temp, i, results)
            q.task_done()

    ts = [threading.Thread(target=worker) for _ in range(a.conc)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - wall0

    ok = [r for r in results if r]
    ttfts = sorted(r["ttft"] for r in ok if r["ttft"])
    dec = sorted(r["decode_tps"] for r in ok if r["decode_tps"])
    toks = sum(r["tokens"] for r in ok)
    med = lambda xs: xs[len(xs) // 2] if xs else None
    summary = {
        "label": a.label,
        "conc": a.conc,
        "requests": len(ok),
        "temp": a.temp,
        "ttft_p50": round(med(ttfts), 3) if ttfts else None,
        "ttft_max": round(ttfts[-1], 3) if ttfts else None,
        "decode_tps_median": round(med(dec), 1) if dec else None,
        "aggregate_tps": round(toks / wall, 1),
        "wall_s": round(wall, 2),
        "tokens": toks,
    }
    print(json.dumps(summary))
    with open(f"/tmp/bench_{a.label}_{a.conc}.json", "w") as f:
        json.dump({"summary": summary, "raw": results}, f, indent=1)


if __name__ == "__main__":
    main()
