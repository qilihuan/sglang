#!/usr/bin/env python3
"""Idle-rank probe through the PD router: 1..8 simultaneous short requests (round_robin spreads them over the 4 decode DP ranks).
Garbage output ('!' runs) from an idle rank shows the DP-attention idle batch bug."""
import json, os, urllib.request, concurrent.futures as cf
port = os.environ.get("PORT", "8000")
def gen(i):
    b = {"text": "The capital of France is", "sampling_params": {"max_new_tokens": 12, "temperature": 0}}
    q = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(q, timeout=600))["text"]
for rnd in range(3):
    for n in (1, 1, 2, 3, 4, 5, 8):
        with cf.ThreadPoolExecutor(n) as ex: o = list(ex.map(gen, range(n)))
        print(n, ["BAD" if "!" in t or not t.strip() else "ok" for t in o], o[0][:40].replace("\n", " "))
