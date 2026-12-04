#!/usr/bin/env python3
"""Passkey retrieval through the endpoint (PORT): the key sits at a random depth of a long filler text, so a wrong KV / index_k
transfer (DSA top-2048 picks a subset of tokens) makes the answer wrong. Usage: PORT=8000 needle.py [N] [FILLER_REPEATS]"""
import json, os, random, sys, urllib.request, concurrent.futures as cf
port = os.environ.get("PORT", "8000"); n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000   # ~13 tokens per repeat -> ~13k tokens
random.seed(7)
def one(i):
    key = str(random.Random(i).randint(100000, 999999))
    filler = [f"The grass is green and the sky is blue, note {j}. " for j in range(reps)]
    pos = random.Random(i + 99).randint(0, reps - 1)
    filler.insert(pos, f"The pass key is {key}. Remember it. ")
    prompt = "".join(filler) + "\nWhat is the pass key? The pass key is"
    b = {"model": "amd/GLM-5.3-Quark-MXFP4-AttnFP8", "prompt": prompt, "max_tokens": 16, "temperature": 0}
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=900))
    return key in r["choices"][0]["text"], pos / reps, r["usage"]["prompt_tokens"], r["choices"][0]["text"]
with cf.ThreadPoolExecutor(4) as ex: res = list(ex.map(one, range(n)))
for ok, d, t, txt in res: print("OK " if ok else "BAD", f"depth={d:.2f} tokens={t}", repr(txt[:30]))
print(f"needle: {sum(r[0] for r in res)}/{n}")
