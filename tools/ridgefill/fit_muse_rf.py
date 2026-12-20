import argparse, glob, json, os, time
import numpy as np
import torch
import gguf
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", default="/home/andre/rf_capture")
ap.add_argument("--split", type=int, default=16)
ap.add_argument("--n-layer", type=int, default=52)
ap.add_argument("--n-embd", type=int, default=6656)
ap.add_argument("--val-mod", type=int, default=10, help="every Nth chunk is validation (0=last 10%)")
ap.add_argument("--lambdas", default="0.001,0.003,0.01,0.03,0.1,0.3,1.0,3.0")
ap.add_argument("--out", default="/home/andre/models/ridgefill-projector-muse-q5-S16.gguf")
ap.add_argument("--max-chunks", type=int, default=0)
args = ap.parse_args()

D = args.n_embd
layers = [args.split] + [il for il in range(args.split, args.n_layer) if il % 4 == 3]
print("layers (h_S + late global):", layers)
NL = len(layers)
files = sorted(glob.glob(os.path.join(args.chunks, "chunk_*.bin")))
if args.max_chunks:
    files = files[: args.max_chunks]
print("chunks:", len(files))
if not files:
    raise SystemExit("no chunks")

torch.set_num_threads(12)
dev = torch.device("cuda")


def read_chunk(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
        arr = np.fromfile(f, dtype=np.float32)
    arr = arr.reshape(NL, n, D)
    return arr


val_files = [f for i, f in enumerate(files) if (i % args.val_mod == args.val_mod - 1)] if args.val_mod else files[-max(1, len(files) // 10):]
train_files = [f for f in files if f not in set(val_files)]
print("train chunks:", len(train_files), "val chunks:", len(val_files))

Sxx = torch.zeros((D, D), dtype=torch.float32, device=dev)
Sxy = [torch.zeros((D, D), dtype=torch.float32, device=dev) for _ in range(NL - 1)]
sx = torch.zeros(D, dtype=torch.float64, device=dev)
sy = [torch.zeros(D, dtype=torch.float64, device=dev) for _ in range(NL - 1)]
n_total = 0
t0 = time.time()
for ci, path in enumerate(train_files):
    arr = read_chunk(path)
    n = arr.shape[1]
    X = torch.from_numpy(arr[0]).to(dev)
    Sxx += X.T @ X
    sx += X.sum(0, dtype=torch.float64)
    for k in range(NL - 1):
        Y = torch.from_numpy(arr[k + 1]).to(dev)
        Sxy[k] += X.T @ Y
        sy[k] += Y.sum(0, dtype=torch.float64)
        del Y
    n_total += n
    del X, arr
    if ci % 10 == 0 or ci == len(train_files) - 1:
        print(f"train chunk {ci+1}/{len(train_files)} rows={n_total} {time.time()-t0:.1f}s", flush=True)

n = float(n_total)
mux = (sx / n).float()
muy = [(s / n).float() for s in sy]
mux = torch.zeros(D, dtype=torch.float32, device=dev)  # placeholder replaced below
print("train rows:", n_total, "elapsed", round(time.time() - t0, 1), "s")
# recenter using double -> float means properly
mux = (sx / n).to(torch.float32)
muy = [(s / n).to(torch.float32) for s in sy]
Cxx = Sxx / n - torch.outer(mux, mux)
Cxy = [Sxy[k] / n - torch.outer(mux, muy[k]) for k in range(NL - 1)]
del Sxx, Sxy
print("covariances ready", flush=True)

# validation data kept on GPU
val_data = []
for path in val_files:
    arr = read_chunk(path)
    X = torch.from_numpy(arr[0]).to(dev)
    Ys = [torch.from_numpy(arr[k + 1]).to(dev) for k in range(NL - 1)]
    val_data.append((X, Ys, arr.shape[1]))
    del arr
val_rows = sum(v[2] for v in val_data)
print("val rows:", val_rows, "on gpu", flush=True)


def eval_w(W_list, b_list):
    # mean per-token cosine and mean relative MSE over validation tokens
    cos_sum = torch.zeros(NL - 1, dtype=torch.float64, device=dev)
    mse = torch.zeros(NL - 1, dtype=torch.float64, device=dev)
    yvar = torch.zeros(NL - 1, dtype=torch.float64, device=dev)
    for X, Ys, nrows in val_data:
        for k in range(NL - 1):
            Y = Ys[k]
            P = X @ W_list[k].T + b_list[k]
            cs = torch.nn.functional.cosine_similarity(P, Y, dim=1).sum(dtype=torch.float64)
            cos_sum[k] += cs
            d = P - Y
            mse[k] += (d * d).sum(dtype=torch.float64)
            yvar[k] += ((Y - muy[k]) ** 2).sum(dtype=torch.float64)
            del P, d
    cos = cos_sum / val_rows
    r2 = 1.0 - mse / yvar
    return cos.cpu().numpy(), r2.cpu().numpy()


lambdas = [float(x) for x in args.lambdas.split(",")]
results = {}
best = None
I = torch.eye(D, dtype=torch.float32, device=dev)
for lam in lambdas:
    t1 = time.time()
    A = Cxx + lam * I
    L = torch.linalg.cholesky(A)
    W_list = []
    b_list = []
    for k in range(NL - 1):
        Wt = torch.cholesky_solve(Cxy[k], L)  # [D_x, D_y]
        W = Wt.T.contiguous()
        b = muy[k] - W @ mux
        W_list.append(W)
        b_list.append(b)
    cos, r2 = eval_w(W_list, b_list)
    results[lam] = (cos, r2)
    print(f"lam {lam:g}: mean_cos {cos.mean():.5f} mean_r2 {r2.mean():.5f} per-layer cos " +
          " ".join(f"{c:.4f}" for c in cos) + f"  ({time.time()-t1:.1f}s)", flush=True)
    score = cos.mean()
    if best is None or score > best[0]:
        best = (score, lam, W_list, b_list)
    del A, L, W_list, b_list

score, lam, W_list, b_list = best
print("chosen lambda:", lam, "mean val cos:", score)
# save float32 weights for record
np.savez_compressed("/home/andre/rf_muse_projector_s%d_lam%g.npz" % (args.split, lam),
                    **{f"w{layers[k+1]}": W_list[k].cpu().numpy().astype(np.float16) for k in range(NL - 1)},
                    **{f"b{layers[k+1]}": b_list[k].cpu().numpy().astype(np.float32) for k in range(NL - 1)})

# write GGUF projector (format 1, only late global layers; SWA layers are skipped by the Muse fill graph)
out = Path(args.out)
writer = gguf.GGUFWriter(out, "muse-glimmer", use_temp_file=True)
writer.add_type(gguf.GGUFType.ADAPTER)
writer.add_string(gguf.Keys.Adapter.TYPE, "ridgefill")
writer.add_uint32("adapter.ridgefill.split", args.split)
writer.add_uint32("adapter.ridgefill.n_layer", args.n_layer)
writer.add_uint32("adapter.ridgefill.n_embd", D)
writer.add_string("adapter.ridgefill.source_file", f"muse-q5-capture-{n_total}rows-lam{lam:g}")
qtype = gguf.GGMLQuantizationType.Q8_0
for k, il in enumerate(layers[1:]):
    w = W_list[k].detach().cpu().numpy().astype(np.float32)
    b = b_list[k].detach().cpu().numpy().astype(np.float32)
    wq = gguf.quants.quantize(w, qtype)
    writer.add_tensor(f"blk.{il}.ridgefill.weight", wq, raw_dtype=qtype)
    writer.add_tensor(f"blk.{il}.ridgefill.bias", b)
    print(f"blk.{il}: cos={results[lam][0][k]:.5f} r2={results[lam][1][k]:.5f} |w|max={np.abs(w).max():.4g}")
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file(progress=False)
writer.close()
print("wrote", out, out.stat().st_size, "bytes; train rows", n_total, "lambda", lam)
