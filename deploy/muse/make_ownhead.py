#!/usr/bin/env python3
# Builds dflash-Muse-Glimmer-1.5-30B-Q4_K_M-ownhead.gguf: the DFlash2 draft from unsloth/Muse-Glimmer-1.5-30B-GGUF plus a
# copy of the target's token_embd.weight and output.weight (Q4_K). Needed for --split-mode tensor, where the draft cannot
# borrow the target's split head. Usage: make_ownhead.py <dir with the target and draft GGUFs>   (needs numpy, pyyaml)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
M = sys.argv[1] if len(sys.argv) > 1 else "."
tgt = GGUFReader(os.path.join(M, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"))
src = GGUFReader(os.path.join(M, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"))
out = os.path.join(M, sys.argv[2] if len(sys.argv) > 2 else "dflash-Muse-Glimmer-1.5-30B-Q4_K_M-ownhead.gguf")
arch = bytes(src.fields["general.architecture"].parts[-1]).decode()
w = GGUFWriter(out, arch)
for name, f in src.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture":
        continue
    vt = f.types[0]
    if vt == GGUFValueType.ARRAY:
        et = f.types[-1]
        if et == GGUFValueType.STRING:
            val = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        else:
            val = [f.parts[i].tolist()[0] for i in f.data]
        w.add_key_value(name, val, vt, sub_type=et)
    elif vt == GGUFValueType.STRING:
        w.add_key_value(name, bytes(f.parts[-1]).decode("utf-8", "replace"), vt)
    else:
        w.add_key_value(name, f.parts[-1].tolist()[0], vt)
def add(t):
    w.add_tensor(t.name, np.asarray(t.data), raw_shape=np.asarray(t.data).shape, raw_dtype=t.tensor_type)
for t in src.tensors:
    add(t)
for t in tgt.tensors:
    if t.name in ("token_embd.weight", "output.weight"):
        add(t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("written", out)
