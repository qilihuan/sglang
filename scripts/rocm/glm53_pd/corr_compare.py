#!/usr/bin/env python3
"""Compare two corr_prompts.py outputs: common greedy token prefix and max logprob diff on it."""
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
for x, y in zip(a, b):
    k = 0
    while k < min(len(x["tokens"]), len(y["tokens"])) and x["tokens"][k] == y["tokens"][k]: k += 1
    d = max([abs(p - q) for p, q in zip(x["logprobs"][:k], y["logprobs"][:k]) if p is not None and q is not None] or [0])
    print(f'prompt {x["i"]} ({x["prompt_tokens"]} tok): same-prefix {k}/{len(x["tokens"])} tokens, max|dlogprob| {d:.4f}, exact={x["text"]==y["text"]}')
