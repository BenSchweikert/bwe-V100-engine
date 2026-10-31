#!/usr/bin/env python3
"""Quality gate: catches degenerate repetition / verify-kernel bugs that inflate tok/s."""
import argparse, json, re, sys, urllib.request
from collections import Counter

TASKS = [
    ("Compute 8271 * 43. Answer with the number only.", lambda t: "355653" in t.replace(",", "")),
    ("What is the 17th prime number? Answer with the number only.", lambda t: "59" in t),
    ("Return the exact string OK-7741 and nothing else.", lambda t: "OK-7741" in t),
    ("Count the letter 'r' in 'strawberry'. Answer with the number only.", lambda t: bool(re.search(r"\b3\b", t))),
    ("Write a Python one-liner that squares every element of a list `xs`. Code only.", lambda t: "**" in t or "pow(" in t),
]


def worst_repeat(text):
    """Longest repeated word n-gram span (fraction of text) - a loop detector."""
    w = text.split()
    if len(w) < 12:
        return 0.0
    best = 0
    for n in (4, 6, 8, 12):
        grams = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
        if not grams:
            continue
        g, c = grams.most_common(1)[0]
        if c > 1:
            best = max(best, (c * n) / len(w))
    return round(best, 3)


def ask(base, model, prompt, max_tokens, temp, extra=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temp, "stream": False}
    if extra:
        body.update(extra)
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    ch = j["choices"][0]["message"]
    txt = (ch.get("content") or "") + (ch.get("reasoning_content") or "")
    return txt, j.get("usage", {}).get("completion_tokens", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--label", default="run")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()

    rows, passed = [], 0
    for prompt, check in TASKS:
        txt, n = ask(a.base, a.model, prompt, 256, 0.0)
        ok = check(txt)
        passed += ok
        rows.append({"task": prompt[:48], "ok": bool(ok), "tokens": n,
                     "repeat": worst_repeat(txt), "out": txt[-260:]})

    # loop probe at the production temperature
    txt, n = ask(a.base, a.model,
                 "Explain in 8 sentences how a GPU executes a matrix multiplication.",
                 512, a.temp)
    loop = worst_repeat(txt)
    rows.append({"task": "loop-probe", "ok": loop < 0.5, "tokens": n, "repeat": loop, "out": txt[-400:]})

    print(json.dumps({"label": a.label, "temp": a.temp,
                      "passed": f"{passed}/{len(TASKS)}", "loop_score": loop}, indent=1))
    for r in rows:
        print(f'  [{"PASS" if r["ok"] else "FAIL"}] rep={r["repeat"]:.2f} tok={r["tokens"]:3d}  {r["task"]}')
    with open(f"/tmp/quality_{a.label}.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()