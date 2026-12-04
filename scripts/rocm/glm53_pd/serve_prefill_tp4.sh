#!/bin/bash
# Interim PD prefill: TP4 (no CP) on GPUs 0-3. Start with nohup; poll the log.
# Knobs: BACKEND (mori|mooncake|mooncake_tcp), MEM (0.80), CHUNK, MAXREQ, NAME, P_PORT, XENV, XDOCKER.
source $(dirname $0)/env_pd.sh
NAME=${NAME:-glm53-pd-bringup-prefill}; GPUS=${GPUS:-0,1,2,3}
source $(dirname $0)/docker_common.sh
exec $DOCKER_BASE python3 -m sglang.launch_server \
  --model-path $MODEL_C --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code --host 0.0.0.0 --port $P_PORT --nccl-port 31000 \
  --tensor-parallel-size 4 --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend aiter --dsa-decode-backend triton \
  --chunked-prefill-size ${CHUNK:-32768} --mem-fraction-static ${MEM:-0.80} \
  --context-length 264192 --max-running-requests ${MAXREQ:-512} \
  --disaggregation-mode prefill --disaggregation-transfer-backend $BACKEND --disaggregation-bootstrap-port $BOOT_PORT \
  --reasoning-parser glm45 --tool-call-parser glm47 --watchdog-timeout 1800 --enable-metrics "$@"
