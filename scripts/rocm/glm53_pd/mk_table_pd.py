#!/usr/bin/env python3
"""Usage: mk_table_pd.py <pd_bench_dir> [cases.txt]. Compares PD with pcp8 (target_0) and DEP8 final (target_3) mixed runs."""
import json, os, sys, math
W = os.path.expanduser('~/workspace/dockerx/glm53_fp8')
pd_dir = sys.argv[1]; cases = sys.argv[2] if len(sys.argv) > 2 else W + '/scripts/cases.txt'
def load(d, n):
    p = f'{d}/{n}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def r(d):
    ok = d['failed'] == 0 and d['mean_ttft_ms'] <= 10000 and d['mean_tpot_ms'] <= 50 and d['total_output_tokens'] == d['completed'] * 1024
    return d['total_token_throughput'], d['mean_ttft_ms'] / 1000, d['median_ttft_ms'] / 1000, d['p99_ttft_ms'] / 1000, d['mean_tpot_ms'], d['median_itl_ms'], d['p99_itl_ms'], ok
print('| 输入 | prefix | 并发 | pcp8 tok/s | DEP8 tok/s | PD tok/s | PD/pcp8 | PD/DEP8 | pcp8 TTFT s | DEP8 TTFT s | PD TTFT s (中位/P99) | pcp8 TPOT ms | DEP8 TPOT ms | PD TPOT ms | pcp8 ITL ms | DEP8 ITL ms | PD ITL ms (中位/P99) | PD 达标 |')
print('|' + '---|' * 18)
g1 = []; g2 = []
for l in open(cases):
    if not l.strip(): continue
    L, P, C = l.split(); n = f'L{L}_p{P}_c{C}'
    a = load(W + '/logs/target_0/bench', n); b = load(W + '/logs/target_3/final/bench', n); p = load(pd_dir, n)
    if p is None: continue
    th, tt, ttm, ttp, tp, itl, itlp, ok = r(p)
    ra, rb = r(a), r(b)
    g1.append(th / ra[0]); g2.append(th / rb[0])
    print(f'| {int(L)//1024}k | {float(P)*100:.0f}% | {C} | {ra[0]:.0f} | {rb[0]:.0f} | {th:.0f} | {th/ra[0]:.2f} | {th/rb[0]:.2f} | {ra[1]:.2f} | {rb[1]:.2f} | {tt:.2f} ({ttm:.2f}/{ttp:.2f}) | {ra[4]:.1f} | {rb[4]:.1f} | {tp:.1f} | {ra[5]:.1f} | {rb[5]:.1f} | {itl:.1f}/{itlp:.1f} | {"是" if ok else "否"} |')
if g1: print(f'\n几何平均: PD/pcp8 = {math.exp(sum(map(math.log,g1))/len(g1)):.3f}, PD/DEP8 = {math.exp(sum(map(math.log,g2))/len(g2)):.3f} ({len(g1)} 点)')
