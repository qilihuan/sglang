#!/bin/bash
# PD bench through the router. Usage: RES=<result dir> [DP_WARMUPS=1] [PORT=8000] bench_pd.sh [case file]; line: input_len prefix_ratio concurrency
# Differs from bench_dep8.sh: flush_cache goes to prefill AND decode (and router); prefix warmups default to 1
# (only the single prefill radix tree holds prefixes; decode has no prefix cache).
W=${W:-$HOME/workspace/dockerx/glm53_fp8}
RES=${RES:-$W/logs/target_4/pd/bench}
mkdir -p $RES
MODEL_DIR=${MODEL_DIR:-/mnt/nvme1/data/qilihuan_glm53/models}
IMG=${CLIENT_IMG:-docker.io/vllm/vllm-openai-rocm:nightly-rocm72-df6603f0583375f244d1ac6d36265462b7490392}
MODEL=amd/GLM-5.3-Quark-MXFP4-AttnFP8
TOK=${MODEL_C:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
RP=${PORT:-8000}; PP=${P_PORT:-30001}; DP=${D_PORT:-30002}
run_point() {
  local L=$1 P=$2 C=$3 TAG=$4
  local PRE=$(python3 -c "print(round($L*$P))")
  local IN=$((L-PRE))
  local N=$(python3 -c "c=$C;L=$L;print(min(max(3*c,6),max(6,2*c,8000000//L)))")
  local WU=""; [ "$PRE" -gt 0 ] && WU="--num-warmups ${DP_WARMUPS:-1}"
  for p in $PP $DP $RP; do curl -s -X POST http://127.0.0.1:$p/flush_cache | head -c 80; echo; done
  echo "=== $TAG L=$L prefix=$PRE input=$IN c=$C n=$N $(date)"
  docker run --rm ${BCNAME:+--name $BCNAME} --network host \
    -v $MODEL_DIR:${MODEL_MNT:-/models}:ro -v $RES:/res \
    --entrypoint vllm $IMG bench serve --backend openai --base-url http://127.0.0.1:$RP --endpoint /v1/completions \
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
