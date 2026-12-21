#!/usr/bin/env python3
# Ranks Muse-Glimmer token ids by frequency in a text corpus, for LLAMA_SPEC_DRAFT_VOCAB_FILE (the DFlash2 draft's
# LM head subset, LLAMA_SPEC_DRAFT_VOCAB=65536). Tokenizes through a running llama-server with the Muse model.
# Usage: mkvocab.py http://127.0.0.1:8080 out.txt 'glob1' ['glob2' ...]   (recursive globs, quote them)
# The shipped draft-vocab-muse.txt came from ~3.5M tokens of code (C++, Python, TypeScript), docs and German/English text.
import glob, json, os, sys, urllib.request, collections
url, out, pats = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:]
N_VOCAB = 202048
def tok(text):
    req = urllib.request.Request(url + "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["tokens"]
cnt = collections.Counter(); n = 0
for p in pats:
    for f in sorted(glob.glob(os.path.expanduser(p), recursive=True)):
        if not os.path.isfile(f): continue
        t = open(f, errors="ignore").read()
        for i in range(0, len(t), 60000):
            ids = tok(t[i:i + 60000]); cnt.update(ids); n += len(ids)
print("tokens", n, "distinct", len(cnt), file=sys.stderr)
ranked = [i for i, _ in cnt.most_common()]
seen = set(ranked); ranked += [i for i in range(N_VOCAB) if i not in seen]  # rest by id (low BPE ids: frequent merges)
open(out, "w").write("\n".join(map(str, ranked)) + "\n")
