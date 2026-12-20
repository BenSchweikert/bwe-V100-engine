import argparse, glob, os, time
import numpy as np
import torch
import gguf
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", default="/home/andre/rf_capture")
ap.add_argument("--model", default="/home/andre/models/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf")
ap.add_argument("--split", type=int, default=16)
ap.add_argument("--n-layer", type=int, default=52)
ap.add_argument("--n-embd", type=int, default=6656)
ap.add_argument("--n-kv", type=int, default=256)
ap.add_argument("--val-mod", type=int, default=10)
ap.add_argument("--lambdas", default="0.001,0.003,0.01,0.03,0.1,0.3,1.0,3.0")
ap.add_argument("--out", default="/home/andre/models/ridgefill-projector-muse-q5-kv-S16.gguf")
args = ap.parse_args()

D = args.n_embd
KV = args.n_kv
NL = args.n_kv * 2
layers = [args.split] + [il for il in range(args.split, args.n_layer) if il % 4 == 3]
print("layers (h_S + late global):", layers)
files = sorted(glob.glob(os.path.join(args.chunks, "chunk_*.bin")))
val_files = [f for i, f in enumerate(files) if i % args.val_mod == args.val_mod - 1]
train_files = [f for f in files if f not in set(val_files)]
print("chunks", len(files), "train", len(train_files), "val", len(val_files))

torch.set_num_threads(12)
dev = torch.device("cuda")

# read the layer weights needed to compute the K/V targets from the captured layer inputs
reader = gguf.GGUFReader(args.model)
tensors = {t.name: t for t in reader.tensors}

def get_tensor(name, shape):
    t = tensors[name]
    d = gguf.quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(d.reshape(shape))).to(dev)

eps = 1e-5
norm_w = {}
k_w = {}
v_w = {}
kn_w = {}
for il in layers[1:]:
    norm_w[il] = get_tensor(f"blk.{il}.attn_norm.weight", (D,))
    k_w[il] = get_tensor(f"blk.{il}.attn_k.weight", (KV, D))
    v_w[il] = get_tensor(f"blk.{il}.attn_v.weight", (KV, D))
    kn_w[il] = get_tensor(f"blk.{il}.attn_k_norm.weight", (128,))
head_dim = D // 52  # placeholder replaced from kn_w shape below
head_dim = kn_w[layers[1]].shape[0]
n_head_kv = KV // head_dim
print("head_dim", head_dim, "n_head_kv", n_head_kv, "norm eps", eps)
del reader


def read_chunk(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
        arr = np.fromfile(f, dtype=np.float32)
    return arr.reshape(len(layers), n, D)


def kv_target(il, x):
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm_w[il]
    K = xn @ k_w[il].T
    K3 = K.view(K.shape[0], n_head_kv, head_dim)
    K3 = K3 * torch.rsqrt(K3.pow(2).mean(-1, keepdim=True) + eps) * kn_w[il]
    V = xn @ v_w[il].T
    return torch.cat([K3.reshape(K.shape[0], KV), V], dim=1)


Sxx = torch.zeros((D, D), dtype=torch.float32, device=dev)
Sxy = [torch.zeros((D, NL), dtype=torch.float32, device=dev) for _ in range(len(layers) - 1)]
sx = torch.zeros(D, dtype=torch.float64, device=dev)
sy = [torch.zeros(NL, dtype=torch.float64, device=dev) for _ in range(len(layers) - 1)]
n_total = 0
t0 = time.time()
for ci, path in enumerate(train_files):
    arr = read_chunk(path)
    n = arr.shape[1]
    X = torch.from_numpy(arr[0]).to(dev)
    Sxx += X.T @ X
    sx += X.sum(0, dtype=torch.float64)
    for k in range(len(layers) - 1):
        x = torch.from_numpy(arr[k + 1]).to(dev)
        Y = kv_target(layers[k + 1], x)
        Sxy[k] += X.T @ Y
        sy[k] += Y.sum(0, dtype=torch.float64)
        del x, Y
    n_total += n
    del X, arr
    if ci % 10 == 0 or ci == len(train_files) - 1:
        print(f"train chunk {ci+1}/{len(train_files)} rows={n_total} {time.time()-t0:.1f}s", flush=True)

n = float(n_total)
mux = (sx / n).to(torch.float32)
muy = [(s / n).to(torch.float32) for s in sy]
Cxx = Sxx / n - torch.outer(mux, mux)
Cxy = [Sxy[k] / n - torch.outer(mux, muy[k]) for k in range(len(layers) - 1)]
del Sxx, Sxy
print("covariances ready, train rows", n_total, flush=True)

val_X = []
val_Y = []
for path in val_files:
    arr = read_chunk(path)
    X = torch.from_numpy(arr[0]).to(dev)
    Ys = []
    for k in range(len(layers) - 1):
        x = torch.from_numpy(arr[k + 1]).to(dev)
        Ys.append(kv_target(layers[k + 1], x))
    val_X.append(X)
    val_Y.append(Ys)
    del arr
val_rows = sum(x.shape[0] for x in val_X)
print("val rows", val_rows, flush=True)


def eval_w(W_list, b_list):
    cos_sum = torch.zeros(len(layers) - 1, dtype=torch.float64, device=dev)
    mse = torch.zeros(len(layers) - 1, dtype=torch.float64, device=dev)
    yvar = torch.zeros(len(layers) - 1, dtype=torch.float64, device=dev)
    for X, Ys in zip(val_X, val_Y):
        for k in range(len(layers) - 1):
            Y = Ys[k]
            P = X @ W_list[k].T + b_list[k]
            cos_sum[k] += torch.nn.functional.cosine_similarity(P, Y, dim=1).sum(dtype=torch.float64)
            d = P - Y
            mse[k] += (d * d).sum(dtype=torch.float64)
            yvar[k] += ((Y - muy[k]) ** 2).sum(dtype=torch.float64)
            del P, d
    return (cos_sum / val_rows).cpu().numpy(), (1.0 - mse / yvar).cpu().numpy()


lambdas = [float(x) for x in args.lambdas.split(",")]
I = torch.eye(D, dtype=torch.float32, device=dev)
best = None
all_res = {}
for lam in lambdas:
    t1 = time.time()
    A = Cxx + lam * I
    L = torch.linalg.cholesky(A)
    W_list = []
    b_list = []
    for k in range(len(layers) - 1):
        Wt = torch.cholesky_solve(Cxy[k], L)  # [D, NL]
        W = Wt.T.contiguous()                 # [NL, D]
        b = muy[k] - W @ mux
        W_list.append(W)
        b_list.append(b)
    cos, r2 = eval_w(W_list, b_list)
    all_res[lam] = (cos, r2)
    print(f"lam {lam:g}: mean_cos {cos.mean():.5f} mean_r2 {r2.mean():.5f} per-layer cos " +
          " ".join(f"{c:.4f}" for c in cos), flush=True)
    if best is None or cos.mean() > best[0]:
        best = (cos.mean(), lam, W_list, b_list)
    del A, L, W_list, b_list

score, lam, W_list, b_list = best
print("chosen lambda", lam, "mean val cos", score)
np.savez_compressed("/home/andre/rf_muse_kv_lam%g.npz" % lam,
                    **{f"w{layers[k+1]}": W_list[k].cpu().numpy().astype(np.float16) for k in range(len(layers) - 1)},
                    **{f"b{layers[k+1]}": b_list[k].cpu().numpy().astype(np.float32) for k in range(len(layers) - 1)})

out = Path(args.out)
writer = gguf.GGUFWriter(out, "muse-glimmer", use_temp_file=True)
writer.add_type(gguf.GGUFType.ADAPTER)
writer.add_string(gguf.Keys.Adapter.TYPE, "ridgefill")
writer.add_uint32("adapter.ridgefill.split", args.split)
writer.add_uint32("adapter.ridgefill.n_layer", args.n_layer)
writer.add_uint32("adapter.ridgefill.n_embd", D)
writer.add_string("adapter.ridgefill.source_file", f"muse-kv-q5-{n_total}rows-lam{lam:g}")
qtype = gguf.GGMLQuantizationType.Q8_0
for k, il in enumerate(layers[1:]):
    w = W_list[k].detach().cpu().numpy().astype(np.float32)
    b = b_list[k].detach().cpu().numpy().astype(np.float32)
    wq = gguf.quants.quantize(np.ascontiguousarray(w), qtype)
    writer.add_tensor(f"blk.{il}.ridgefill.weight", wq, raw_dtype=qtype)
    writer.add_tensor(f"blk.{il}.ridgefill.bias", b)
    print(f"blk.{il}: cos={all_res[lam][0][k]:.5f} r2={all_res[lam][1][k]:.5f} |w|max={np.abs(w).max():.4g}")
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file(progress=False)
writer.close()
print("wrote", out, out.stat().st_size, "bytes; train rows", n_total, "lambda", lam)
