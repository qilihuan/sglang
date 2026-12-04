#!/bin/bash
# PD decode: DEP4 (DP attention x4 + EP4) on GPUs 4-7. Start with nohup; poll the log.
# MOE=stock (aiter EP4, default) | megamoe (needs the EP4 aiter image, see logs/target_4/ep4mega/README.md).
# Knobs: BACKEND, MEM (0.80), CG_BS (128), MAXREQ (512), CHUNK, NAME, D_PORT, MOE, XENV, XDOCKER.
source $(dirname $0)/env_pd.sh
NAME=${NAME:-glm53-pd-bringup-decode}; GPUS=${GPUS:-4,5,6,7}
IMG=${IMG_D:-$IMG}   # megamoe needs glm53-pd-aiter:dev
MOE=${MOE:-stock}
MOE_ARGS="--expert-parallel-size 4"
if [ "$MOE" = megamoe ]; then
  MOE_ARGS="--moe-a2a-backend megamoe"
  XENV="$XENV -e SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1 -e SGLANG_AMD_FLYDSL_MEGA_QUANT=a4w4 -e SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=${MTPR:-128} -e SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=0 -e MORI_SHMEM_HEAP_SIZE=${HEAP:-4G} -e AITER_MEGA_FIXED_SLOT_MAX_MTPR=511"
fi
XENV="$XENV -e SGLANG_DSA_AITER_DECODE_MIN_BS=0 -e SGLANG_DSA_AITER_EXTEND_PERSISTENT=0"
DISAGG_ARGS="--disaggregation-mode decode --disaggregation-transfer-backend $BACKEND --disaggregation-bootstrap-port $BOOT_PORT"
[ "${DISAGG:-decode}" = null ] && DISAGG_ARGS=""   # standalone DEP4 server (reference for correctness runs)
source $(dirname $0)/docker_common.sh
# Both containers share ipc/host namespaces and would start with the same PIDs; RCCL names its shm
# segments by hostname+pid, so rank 0 of both roles collided ("HIP failure: invalid argument"). Shift this container's PIDs.
exec $DOCKER_BASE bash -c 'echo 30000 > /proc/sys/kernel/ns_last_pid; exec "$@"' _ python3 -m sglang.launch_server \
  --model-path $MODEL_C --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code --host 0.0.0.0 --port $D_PORT --nccl-port 31100 \
  --tensor-parallel-size 4 --attn-dp-size 4 $MOE_ARGS \
  --moe-dense-tp-size 1 --enable-dp-lm-head --load-balance-method round_robin \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend aiter --dsa-decode-backend ${DSA_DECODE:-triton} \
  --chunked-prefill-size ${CHUNK:-32768} --mem-fraction-static ${MEM:-0.80} \
  --context-length 264192 --max-running-requests ${MAXREQ:-512} --cuda-graph-max-bs-decode ${CG_BS:-128} \
  $DISAGG_ARGS \
  --reasoning-parser glm45 --tool-call-parser glm47 --watchdog-timeout 1800 --enable-metrics "$@"
