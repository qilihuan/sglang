#!/usr/bin/env python3
"""Greedy long-prompt probe. Usage: PORT=8000 corr_prompts.py OUT.json [N_PROMPTS] [PROMPT_TOKENS_APPROX]
Prompts are slices of real text (>= 8k tokens, so DSA top-2048 selects a subset). Saves text + token logprobs."""
import json, os, sys, glob, urllib.request
port = os.environ.get("PORT", "8000")
out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
chars = int(sys.argv[3]) * 4 if len(sys.argv) > 3 else 12000 * 4
files = sorted(glob.glob(os.environ.get("CORPUS", "/home/qilihuan/workspace/code/sglang_glm53_pd/python/sglang/srt/**/*.py"), recursive=True))
files = [f for f in files if os.path.getsize(f) > 20000]
res = []
for i in range(n):
    buf = ""
    j = i * 7
    while len(buf) < chars:
        buf += open(files[j % len(files)], errors="ignore").read(); j += 1
    prompt = buf[:chars] + "\n\n# Question: summarize in two sentences what the first file above does.\n# Answer:"
    body = {"model": "amd/GLM-5.3-Quark-MXFP4-AttnFP8", "prompt": prompt, "max_tokens": 64, "temperature": 0, "logprobs": 1}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    c = r["choices"][0]
    res.append({"i": i, "prompt_tokens": r["usage"]["prompt_tokens"], "text": c["text"],
                "tokens": c["logprobs"]["tokens"], "logprobs": c["logprobs"]["token_logprobs"]})
    print(i, r["usage"]["prompt_tokens"], repr(c["text"][:100]), flush=True)
json.dump(res, open(out, "w"))
