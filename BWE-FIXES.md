# Local fixes on top of the BWE fork

Sections 1–3 describe three files that differ from
[`inscora/llama-superfast-v100-BWE-q8-dflash2`](https://github.com/inscora/llama-superfast-v100-BWE-q8-dflash2)
at `25262fa`: two are a correctness fix in the DFlash2 draft, one is log noise. The vectorized FP32→FP16
conversion and the Muse-Glimmer-1.5-30B additions are documented below as well.

```
$ git diff --stat
 common/speculative.cpp          | 30 ++++++++++++++++++++++++++
 src/llama-context.cpp           |  2 +-
 tools/server/server-context.cpp | 48 ++++++++++++++++++++---------------------
 3 files changed, 55 insertions(+), 25 deletions(-)
```

## 1. A draft cache without gaps (`common/speculative.cpp`)

**Symptom.** A sequence whose draft cache already holds part of the prompt failed, or drafted from the wrong
base, whenever the draft had to continue somewhere other than exactly one row past its own end. In practice this
is every request that resumes a cached prompt, and every request whose target rolled back tokens the draft had
already been fed.

**Cause.** `llama_decode` requires the positions of a sequence to be consecutive (`Y = X + 1`). The DFlash2
draft planner, as shipped, only injected the window rows in front of each checkpoint mark; everything else was
left to be covered by whatever the draft already held. That holds for a fresh sequence, where the draft is empty
and the plan starts at the prompt's first row, but not for a resumed one:

* the draft still ends at the prompt's prefix, and
* the first injected row can be far past that end → a jump in positions, and
* after a target rollback the draft still holds rows the target no longer has.

**Fix.** The plan now records where the injection has to resume, and the draft is kept one consecutive run.

* `plan_start` per sequence: in `set_plan`, whatever the target rollback removed is dropped from the draft
  (`llama_memory_seq_rm(mem_dft, seq_id, pos_tgt + 1, -1)`), and if a prefix remains, `plan_start` is set to
  `pos_tgt + 1`; with an empty draft it stays `-1` and the original sparse window applies unchanged.
* `plan_wants(p)` returns true for every row from `plan_start` on, so a resumed prompt is injected densely
  instead of only inside the window before each mark.
* the injection loop checks the seam: if the draft cache ends at `pos_dft` and the next injected row is not at
  `pos_dft + 1`, the sequence is restarted in the draft (`llama_memory_seq_rm(..., -1, -1)`) and logged once at
  warning level, because the earlier rows are stale anyway.

The fresh-prompt path is byte-for-byte the old behaviour: an empty draft means `plan_start = -1`, and the window
predicate is untouched. Rollback by replay, the checkpoints and the token budget are not affected.

## 2. One less warning at every job end (`src/llama-context.cpp`)

`llama_context::job_end()` printed its two-user scheduler summary with `LLAMA_LOG_WARN`. It is a periodic
summary, not a warning, and it landed on stderr for every job under load. It is now `LLAMA_LOG_INFO`.

## 3. Scheduler diagnostics behind the verbosity flag (`tools/server/server-context.cpp`)

24 per-request and per-step diagnostic lines in the server's scheduler were `LOG_WRN`; they are `LOG_TRC` now.
At default verbosity the server log carries only what a user needs; `-v` (`--verbose`, verbosity set to
infinity) brings all 24 back unchanged.

| Line | Occ. | Line | Occ. |
|---|---|---|---|
| `kv_evict_idle` | 3 | `prompt_done` | 1 |
| `task_deferred` | 2 | `prompt_cache` | 1 |
| `slot_select` | 2 | `pre_decode_summary` | 1 |
| `cache_restore_room` | 1 | `pre_decode_skip_reader` | 1 |
| `task_launch` | 1 | `pre_decode_prompt` | 1 |
| `task_finish` | 1 | `kv_pack` | 1 |
| `task_declined_yielding` | 1 | `kv_evict_wait` | 1 |
| `task_admitted_after_yield` | 1 | `kv_compact_prefix` | 1 |
| `startup` | 1 | `kv_admit_refused` | 1 |
| `tu_order` | 1 | `TU job` | 1 |

Something to keep in mind: `grep WRN` is no longer a way to find these. Use `-v` and grep the labels.

## 4. Muse-Glimmer-1.5-30B support (`common/jinja/*`, `mmvq-qpn.cu`, `llama-kv-cache.cpp`, `server-context.cpp`)

Added for `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`UD-Q4_K_XL`, and `UD-Q5_K_XL` via `--quality` /
`bwe_run_muse_quality.sh`) with the DFlash2 `Q4_K_M` drafter; see
[`README.md`](README.md#muse-glimmer-15-30b-dflash2-volta-qpn) and [`install_muse_glimmer.sh`](install_muse_glimmer.sh).

* **`ggml/src/ggml-cuda/mmvq-qpn.cu`**: routes for all Muse shapes (target and draft), swept QPN splits at
  1–4 / 5–8 / 9–16 tokens, and `LLAMA_QPN_SHAPE_CFG` override. Example at 8 rows: q/gate
  `4096×6656` 42.3 → 28.3 µs, k/v `256×6656` 33.8 → 14.3 µs, ffn down `6656×19968` 132.8 → 105.5 µs,
  draft k/v `1024×6656` 37.3 → 16.4 µs. The target routes cover Q4_K, Q5_K, Q6_K and Q8_0 (the
  `UD-Q5_K_XL` mix) with the same splits; `UD-Q4_K_XL` draft routes stay Q4_K. Switches:
  `LLAMA_QPN_MUSE=0`, `LLAMA_QPN_MUSE_KV=0`, `LLAMA_QPN_MUSE_HEAD=0`, `LLAMA_MMVQ_QPN=<bitmask>`.
* **`src/llama-kv-cache.cpp`**: the unified-KV per-batch window and cell placement also cover
  `LLM_ARCH_MUSE_GLIMMER` (not only the qwen35 line).
* **`common/jinja/{parser,value}.cpp`**: test arguments (`is sameas false`), `unique(case_sensitive=...)`,
  object `iterable` and unary precedence for the Muse-Glimmer 1.5 chat template (chat, reasoning effort
  and ATEM tool calls).
* **`tools/server/server-context.cpp`**: trim the target cache tail before `common_speculative_prefill_plan`,
  so a fresh prompt on a reused slot is not mistaken for a resumed prefix (Muse DFlash2 injected 18435 of
  19290 rows before, 4095 with the window plan).

Measured on V100-SXM2-32GB, greedy, n-max 7, 262144 ctx / 4 slots (22.7 GiB start, 24.0 GiB under load):
2737-T prompt prefill 1185 tok/s / decode 93.4 tok/s (accept 0.41); 4919-T prompt prefill 1224 /
decode 107.9 tok/s (accept 0.50); chat 169-T prompt decode 105.9 tok/s.

`UD-Q5_K_XL` Quality (`bwe_run_muse_quality.sh`, 262144 ctx / 4 slots, 27.5 GiB start, 28.6 GiB under four
concurrent requests): 1256-T prompt prefill 1093 tok/s / decode 100.2 tok/s (accept 0.57); 4460-T prompt
prefill 1200 tok/s / decode 104.1 tok/s (accept 0.61); 4 concurrent 720-T prompts 54.3 tok/s aggregate.

## Building

Nothing changes in the build. The tree is the fork's; rebuild with the command from
[`README-27B.md`](README-27B.md):

```
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DGGML_NATIVE=OFF -DGGML_CUDA_CUB_3DOT2=ON
cmake --build build --target llama-server -j 12
```

## Checking it

`bench/quality.py` is the loop detector for the class of bug above: it asks for fixed answers and, at the
serving temperature, measures the longest repeated word n-gram. A wrong argmax in the verify or draft path
shows up as a repetition score near 1.0 with the answer failing.

```
./bwe_run.sh                                     # in one shell
python3 bench/quality.py --base http://127.0.0.1:8084   # in another
python3 bench/bench.py   --base http://127.0.0.1:8084 --label swift --conc 1 --requests 8
```

## Kernel: vectorized FP32 to FP16 conversion

`ggml/src/ggml-cuda/convert.cu`: the generic `convert_unary` kernel converts one float per
thread, which leaves the V100's memory bandwidth behind (about 65% DRAM throughput). For the
contiguous float-to-half case it now reads `float4` and writes `half2` pairs, reaching about 89%
DRAM throughput.

Measured on the V100-SXM2-32GB with `llama-bench` (Swift-1.5-Qwen3.8-27B-Q4_K_M, q8_0 KV,
`-b 2048 -ub 2048`, `-r 3`):

| test    | before | after  |
|---------|-------:|-------:|
| pp8192  | 1123   | 1152   |
| pp32768 | 830    | 893    |

The fallback path is unchanged for every other type, stride, or unaligned size.
`test-backend-ops -o CPY` passes.
