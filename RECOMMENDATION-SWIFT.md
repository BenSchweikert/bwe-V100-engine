# Recommendation: Swift 1.5 as the primary checkpoint

**Decision proposed: serve [`ukisai/Swift-1.5-Qwen3.8-27B`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF)
(`Q4_K_M`) as the default checkpoint of this engine, and keep `Qwen3.8-27B-UD-Q4_K_XL` as the reference to fall
back to.** `bwe_run.sh` follows this: Swift is the default, `BWE_TARGET=...` selects another checkpoint.

"Primary checkpoint" here means the `.gguf` the launcher loads by default — not a git checkpoint and not one of
the engine's KV checkpoints (`--ctx-checkpoints`).

## Why

**1. Thinking tokens are what a single V100 actually bills.** The engine runs four slots on a 262,144-token
unified q8_0 cache on one 32 GB card, and the card sits at ~31.9 GiB of 32.8 GiB, so there is no second card to
spend. Every reasoning token is decode time at ~95–133 tok/s. Swift 1.5 is post-trained to spend fewer of them,
which is the one lever this hardware setup has left.

From the model card (matched protocols, five seeds):

| | Qwen3.8-27B | Swift 1.5 | |
|---|---|---|---|
| GPQA-Diamond | 88.28% | **88.59%** | thinking tokens ↓ 41.9% mean, ↓ 58.5% median |
| C-Eval | 90.00% | **90.92%** | ↓ 45.1% mean |
| LiveCodeBench v6 | 76.76% | **81.71%** | ↓ 24.5% mean |
| Terminal-Bench 2.1 | 69.21% | **72.13%** | ↓ 16.3% mean |
| IFBench | **73.53%** | 72.07% | ↓ 38.5% mean |
| ERQA | **67.45%** | 65.40% | ↓ 53.9% mean |
| AIME 2026 | **98.67%** | 96.00% | ↓ 40.0% mean |
| HMMT Nov 2025 | **99.33%** | 97.33% | ↓ 32.1% mean |

**2. The two things this machine is used for are the two where Swift wins.** Coding (+4.95 pp) and agentic
terminal work (+2.92 pp) are exactly the four-slot, long-context workload this fork was built for. The
regressions are on long-form competition maths (−2.7 pp AIME, −2.0 pp HMMT) and on instruction following
(−1.5 pp IFBench) — check those against your own prompts if you use the engine for maths.

**3. It costs the engine nothing.** Swift 1.5 is a derivative of the same Qwen3.8-27B: same architecture, same
tokenizer, same 262,144 context. The DFlash2 draft, the MTP head file the DFlash2 head reads its
98,304 draft-vocabulary rows from, the chat template and the four-slot scheduler all stay as they are. This was
not assumed — the engine has been running Swift on port 8084 with the `bwe_run.sh` flags below:
draft acceptance 1.00 / 0.62 / 0.65 over three requests, decode 93.6 / 95.6 / 133.2 tok/s on 20 / 30 / 62
completions, 31,956 MiB of the card in use. (Slot timing lines from that run, not a controlled A/B.)

**4. Its sampling protocol is already the engine's default, minus two base-model workarounds.** UkisAI serves
Swift at temperature 1.0, top_p 0.95, top_k 20, repetition_penalty 1. The base launcher carried
`--repeat-penalty 1.15 --repeat-last-n 512` and `--reasoning-budget 32768`, which exist to rein in the base
model's overthinking. For Swift they work against the point of the model, so `bwe_run.sh` drops them when the
target is Swift and keeps them for anything else.

**5. The quantization tier is the right one for the context.** `Q4_K_M` is 16.2 GiB; the base `UD-Q4_K_XL` is
16.4 GiB and peaks at ~32.3 GB with four slots at 262,144. A larger tier (`Q4_K_L`, `Q6_K`) does not fit at this
context, so `Q4_K_M` is the tier, not a compromise within it. Note that Unsloth's dynamic `UD-` quants are
usually a little better at equal size; if the engine is ever moved to a shorter context, try Swift at `Q4_K_L`
before assuming `Q4_K_M` is the ceiling.

## How to run it

Already the default:

```
./bwe_run.sh
```

The difference to the base checkpoint, in full:

```
# Swift 1.5 (default)
-m models/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf
-md models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-ubatch 512
-c 262144 --parallel 4 --kv-unified -fa on -ngl 99
-ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 -t 12 -b 2048 -ub 2048
--cache-ram 8192 --ctx-checkpoints 16 --jinja --metrics
--temp 1.0 --top-p 0.95 --top-k 20
--host 0.0.0.0 --port 8084
```

The base checkpoint, unchanged, for comparison:

```
BWE_TARGET=models/Qwen3.8-27B-UD-Q4_K_XL.gguf ./bwe_run.sh
```

Keep the base checkpoint on disk. It is the reference for A/B and the fallback if a prompt class turns out to
need the extra maths reasoning.

## Before you make it the default everywhere

Two things are worth measuring on your own traffic, because the model card's numbers are vLLM at BF16 with a
different parser, not this engine at `Q4_K_M` behind a PCIe Gen3 x4 link:

1. **Quality gate.** `bench/quality.py` at temperature 1.0 — fixed answers plus the repetition probe. Run it
   against both checkpoints; the pass count should be identical and the loop score low for both.
2. **Throughput.** `bench/bench.py` at `--conc 1` and `--conc 4` against both. Because the draft is unchanged
   and acceptance follows the target's own distribution, expect comparable acceptance and a wall-clock win that
   scales with how much the prompt would have made the base model think — largest on agentic prompts with a
   high reasoning effort, near zero on short factual ones.

If a client needs bounded thinking anyway, `--reasoning-budget` still exists and can be set per request through
the server's sampling parameters; it is a cap now, not the default.

## Alternative, if Swift's maths regression matters

Run Swift for the agent slots and keep the base model as a second server on another port for maths-heavy work.
Both fit in the schedule: two engines cannot share one 32 GB card, so this only pays off if there is a second
card or if the maths traffic is rare enough to swap the checkpoint between runs.
