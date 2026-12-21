# Muse-Glimmer-1.5-30B on 2x V100-SXM2 16 GB

This branch (`muse-v100-opt`) is [bwe-V100-engine](https://github.com/andreasknopke/bwe-V100-engine) at `72a4b69` plus
the patches below, tuned for **Muse-Glimmer-1.5-30B UD-Q4_K_XL with the DFlash2 draft, tensor-parallel over two V100-SXM2
16 GB**, 160k context, 2 slots and vision (mmproj on the CPU).

## Patches (one commit each)

| Commit | What | Effect |
|---|---|---|
| vocab, mtmd | `inkling2` pre-tokenizer, `muse-glimmer-1.5` projector name | loads Muse 1.5 |
| chat | Muse parser honours `response_format` (JSON schema) | structured output |
| context | DFlash2 feature layers on several GPUs fall back to the host | `-sm layer` with the draft |
| server: checkpoints | prompt-cache checkpoints at every message boundary and every 8192 tokens | edit in the middle of a 70k history: 80 s -> 10 s |
| server: reader hold | the hold for new prompts only where the two-user scheduler can engage | two users in parallel instead of queued |
| tensor split | DFlash draft head mirrored; draft vocabulary subset from the draft's own head | `-sm tensor` with the draft; -6 % per step |
| qpn tables | Muse shapes in the pair/triple tables | within noise |

`deploy/muse/` holds the build (`build-opt.sh`, `toolchain/`, `optimg/`), the compose service, the 250 W power-limit unit
and the draft vocabulary ranking (`draft-vocab-muse.txt`, from `mkvocab.py`: the default list in the upstream image is
Qwen's and gives Muse an arbitrary subset; German +27 %).

## Models

```
pip install -U "huggingface_hub[cli]" numpy pyyaml
M=/path/to/models/muse-glimmer
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --local-dir $M
python3 deploy/muse/make_ownhead.py $M    # -> dflash-Muse-Glimmer-1.5-30B-Q4_K_M-ownhead.gguf (3.4 GB)
```

## Build and run

```
docker build -t local/bwe-toolchain:12.8 deploy/muse/toolchain
deploy/muse/build-opt.sh
deploy/muse/optimg/build.sh local/bwe-v100:muse-opt
sudo cp deploy/muse/gpu-power-limit.service /etc/systemd/system/ && sudo systemctl enable --now gpu-power-limit.service
docker compose -f deploy/muse/docker-compose.muse.yml up -d
```

The draft must be the `-ownhead` GGUF (the DFlash2 draft with a copy of the target's `output.weight`): under
`-sm tensor` the borrowed, split head cannot feed the selector.

## Measurements (2x V100-SXM2 16 GB, PCIe host link, bge-m3 sharing GPU 1, 250 W cap)

| Test | layer split, upstream config | layer split + patches | tensor-parallel, this branch |
|---|---|---|---|
| Code rewrite (2.6k prompt) | 143 tok/s | 155 tok/s | **201 tok/s** |
| New code | 133 tok/s | 139 tok/s | **186 tok/s** |
| Short prompt, decode | 104 tok/s | 95 tok/s | **117 tok/s** |
| Decode at 32k | – | 85 tok/s | **106 tok/s** |
| Prefill 32k / 155k | – / 638 tok/s | 990 / 758 tok/s | **1122 / 958 tok/s** |
| Needle test, 142k, 5/5 | – | 106 tok/s | **137 tok/s** |
| Image (1024 tokens, mmproj on CPU) | 117 s | 81 s | 78 s |

Decode rates depend on how often the draft is accepted and vary by ±15 % with the text; the time per step is the
steadier measure: 35.7 ms (layer split) -> ~28 ms (this branch, 8-token verify).

## 256k context

`-c 262144` fits next to bge-m3 (1 GB on GPU 1) with `-b 2048 -ub 1024` (at `-ub 2048` GPU 1 runs out of memory during
prefill): 241k-token prompt in 293 s (822 tok/s), decode 96-120 tok/s after it, needle test 5/5, 14.1 / 15.1 GB in use.

## Upstream since 5dcf755

Rebased onto `72a4b69`: the DFlash2 fix for huge prompts is in; the GQA16 prompt attention measured no change here
(tensor-parallel, `-ub 2048`: 1021 vs 1022 tok/s at 33k, 922 vs 927 at 121k); RidgeFill stays off (approximate late-layer
fill, 95-97 % top-1 agreement upstream). The old base is kept as branch `muse-v100-opt-5dcf755`.

## Not done / findings

- Verifying 9 to 16 draft tokens is ~25 % slower per step than 8: the QPN kernel at T = 16 is register-bound (128 registers,
  16 warps per SM). Split tables, PAIR16 and disabling the P2P push do not help; forcing 3 blocks per SM spills
  (p16 30 -> 72 ms). Longer drafts would pay only with a new 16-token kernel, so `--spec-draft-n-max` stays 7.
- `nsys` crashes the server under `-sm tensor`; profiling `llama-bench` works.
