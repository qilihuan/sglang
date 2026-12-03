#!/bin/bash
# DEP8 版 bench.sh。用法: RES=<结果目录> [DP_WARMUPS=8] bench_dep8.sh [case文件]; 每行: 输入长度 prefix比例 并发
# 与 bench.sh 的差别: 每个 DP rank 有独立的 radix cache，prefix>0 时用 DP_WARMUPS 个暖机请求（默认 = DP 数 8）。
# vllm bench 的暖机请求都是同一个 prompt（request[0]，含公共前缀）；服务端 round_robin 把连续 8 个请求分到 8 个不同 rank，
# 所以每个 rank 都缓存了前缀。flush_cache 语义不变（每个点之前清缓存）。
W=${W:-$HOME/workspace/dockerx/glm53_fp8}
RES=${RES:-$W/logs/target_3/dep_base/bench}
mkdir -p $RES
MODEL_DIR=${MODEL_DIR:-/mnt/nvme1/data/qilihuan_glm53/models}
IMG=${CLIENT_IMG:-docker.io/vllm/vllm-openai-rocm:nightly-rocm72-df6603f0583375f244d1ac6d36265462b7490392}
MODEL=amd/GLM-5.3-Quark-MXFP4-AttnFP8
TOK=${MODEL_C:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
run_point() {
  local L=$1 P=$2 C=$3 TAG=$4
  local PRE=$(python3 -c "print(round($L*$P))")
  local IN=$((L-PRE))
  local N=$(python3 -c "c=$C;L=$L;print(min(max(3*c,6),max(6,2*c,8000000//L)))")
  local WU=""; [ "$PRE" -gt 0 ] && WU="--num-warmups ${DP_WARMUPS:-8}"
  curl -s ${ADMIN_KEY:+-H "Authorization: Bearer $ADMIN_KEY"} -X POST http://127.0.0.1:${PORT:-8000}/flush_cache; echo
  echo "=== $TAG L=$L prefix=$PRE input=$IN c=$C n=$N $(date)"
  docker run --rm ${BCNAME:+--name $BCNAME} --network host \
    -v $MODEL_DIR:${MODEL_MNT:-/models}:ro -v $RES:/res \
    --entrypoint vllm $IMG bench serve --backend openai --base-url http://127.0.0.1:${PORT:-8000} --endpoint /v1/completions \
    --model $MODEL --tokenizer $TOK --trust-remote-code \
    --dataset-name random --random-input-len $IN --random-prefix-len $PRE \
    --random-output-len ${OUTLEN:-1024} --random-range-ratio 0 --ignore-eos \
    --max-concurrency $C --num-prompts ${NPROMPTS:-$N} $WU \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir /res --result-filename $TAG.json </dev/null
}
if [ "${SKIP_WARMUP:-0}" != 1 ]; then
  for L in 8192 65536; do for C in 1 8; do run_point $L 0 $C warmup_${L}_c$C; done; done
fi
while read L P C; do
  [ -z "$L" ] && continue
  run_point $L $P $C L${L}_p${P}_c${C}
done < ${1:-$W/scripts/cases.txt}
echo BENCH_DONE
