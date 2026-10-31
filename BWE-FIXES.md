# Local fixes on top of the BWE fork

Three files differ from [`inscora/llama-superfast-v100-BWE-q8-dflash2`](https://github.com/inscora/llama-superfast-v100-BWE-q8-dflash2)
at `25262fa`. Two of them are a correctness fix in the DFlash2 draft, one is log noise.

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
