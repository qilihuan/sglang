#!/bin/bash
# PD prefill: TP4 + prefill CP4 (interleave) on GPUs 0-3 (flags from slice PdCpPort, validated standalone at mem 0.85).
# Start with nohup; poll the log. Knobs: BACKEND (mori|mooncake|mooncake_tcp), PD (1; 0 = standalone server),
# MEM (0.85), CHUNK, MAXREQ, CG_BS, NAME, P_PORT, GPUS, XENV, XDOCKER.
source $(dirname $0)/env_pd.sh
NAME=${NAME:-glm53-pd-bringup-prefill}; GPUS=${GPUS:-0,1,2,3}; PD=${PD:-1}
PD_ARGS=""
if [ "$PD" = 1 ]; then
  PD_ARGS="--disaggregation-mode prefill --disaggregation-transfer-backend $BACKEND --disaggregation-bootstrap-port $BOOT_PORT"
  XENV="$XENV -e SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=${ALL_CP:-1}"
fi
source $(dirname $0)/docker_common.sh
exec $DOCKER_BASE python3 -m sglang.launch_server \
  --model-path $MODEL_C --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code --host 0.0.0.0 --port $P_PORT --nccl-port 31000 \
  --tensor-parallel-size 4 --expert-parallel-size 1 \
  --enable-prefill-cp --cp-strategy interleave --enable-cp-decode-attn-tp \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend aiter --dsa-decode-backend triton \
  --chunked-prefill-size ${CHUNK:-32768} --mem-fraction-static ${MEM:-0.85} \
  --context-length 264192 --max-running-requests ${MAXREQ:-512} --cuda-graph-max-bs-decode ${CG_BS:-512} \
  $PD_ARGS --reasoning-parser glm45 --tool-call-parser glm47 --watchdog-timeout 1800 --enable-metrics "$@"
