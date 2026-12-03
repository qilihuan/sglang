#!/bin/bash
# GLM-5.3 DEP8 final: branch glm53-dep8-final (= glm53-dep8-mega + aiter-decode knobs) + aiter MegaMoEV2 + optional tuned GEMM csv.
# Remote host rebay_0909 (weights from remote_env.sh). Start with nohup; poll the log (never block on it).
# Usage: [knobs] serve_dep8_final.sh [extra sglang args...]   (extra args come last and win)
# Knobs:
#   WT           worktree of glm53-dep8-final (default: remote path below)
#   TUNED=1      mount the tuned a8w8 blockscale GEMM csv (decode shapes) into aiter model_configs (default 1)
#   DSA_DECODE   triton | aiter (default triton)
#   MIN_BS       SGLANG_DSA_AITER_DECODE_MIN_BS: per-rank batches below it use triton (only with DSA_DECODE=aiter)
#   EXT_PERSIST  SGLANG_DSA_AITER_EXTEND_PERSISTENT (default 0 = non-persistent qh64 prefill, final config; 1 = persistent metadata)
#   MEM (0.80), MTPR (4096), HEAP (4G), CG_BS (64), MAXREQ (512), CHUNK (32768), NAME, PORT, XENV (extra "-e K=V ..."), XDOCKER.
source $(dirname $0)/remote_env.sh
W=${W:-/home/qilihuan/workspace/dockerx/glm53_fp8}
WT=${WT:-/home/qilihuan/workspace/code/sglang_glm53_dep8_final}
PYSGL=$WT/python/sglang; RUST=$WT/rust
CSV=$WT/scripts/rocm/glm53_dep8/a8w8_blockscale_bpreshuffle_tuned_gemm_glm53dep8_decode.csv
SGL_CACHE=${SGL_CACHE:-$W/tmp/sgl_cache}; mkdir -p $SGL_CACHE
IMG=${IMG:-glm53-dep8-aiter:dev}
NAME=${NAME:-glm53-dep8f-server}
TUNED=${TUNED:-1}
MIN_BS=${MIN_BS:-0}
EXT_PERSIST=${EXT_PERSIST:-0}
CSV_ARGS=""
[ "$TUNED" = 1 ] && CSV_ARGS="-v $CSV:/sgl-workspace/aiter/aiter/configs/model_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_glm53dep8_decode.csv:ro"
docker rm -f $NAME 2>/dev/null
exec docker run --rm --name $NAME \
  --network host --ipc host --privileged \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -v $MODEL_DIR:$MODEL_MNT \
  -v $PYSGL:/sgl-workspace/sglang/python/sglang \
  -v $RUST:/sgl-workspace/sglang/rust -v $SGL_CACHE:/sgl_cache -e SGLANG_CACHE_DIR=/sgl_cache \
  -v $W/tmp/pylib:/pylib -e PYTHONPATH=/pylib \
  $CSV_ARGS \
  -e PYTHONNOUSERSITE=1 -e SGLANG_TIMEOUT_KEEP_ALIVE=900 -e SGLANG_OPT_USE_TOPK_V2=true -e SGLANG_DSA_A8W8=1 \
  -e SGLANG_AMD_FLYDSL_MEGA_QUANT=a4w4 -e SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=${MTPR:-4096} -e SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=0 \
  -e MORI_SHMEM_HEAP_SIZE=${HEAP:-4G} -e AITER_MEGA_FIXED_SLOT_MAX_MTPR=511 \
  -e SGLANG_DSA_AITER_DECODE_MIN_BS=$MIN_BS -e SGLANG_DSA_AITER_EXTEND_PERSISTENT=$EXT_PERSIST \
  $XENV $XDOCKER \
  $IMG \
  python3 -m sglang.launch_server \
  --model-path $MODEL_C \
  --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code --host 0.0.0.0 --port ${PORT:-8000} \
  --tensor-parallel-size 8 --attn-dp-size 8 --moe-a2a-backend megamoe \
  --moe-dense-tp-size 1 --enable-dp-lm-head --load-balance-method round_robin \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend aiter --dsa-decode-backend ${DSA_DECODE:-triton} \
  --chunked-prefill-size ${CHUNK:-32768} --mem-fraction-static ${MEM:-0.80} \
  --context-length 264192 --max-running-requests ${MAXREQ:-512} --cuda-graph-max-bs-decode ${CG_BS:-64} \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --watchdog-timeout 1800 --enable-metrics "$@"
