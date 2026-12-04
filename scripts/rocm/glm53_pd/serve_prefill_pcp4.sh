#!/bin/bash
# GLM-5.3 MXFP4 prefill role: TP4 + prefill CP4 (interleave) on 4 GPUs, branch glm53-pd-cp.
# Start with nohup, poll the log (never block on it). Take the GPU lease first (gpu_0-3.lock).
# Usage: [knobs] serve_prefill_pcp4.sh [extra sglang args...]   (extra args come last and win)
# Knobs:
#   PD=1            add --disaggregation-mode prefill --disaggregation-bootstrap-port $BOOTSTRAP_PORT (default 1; 0 = standalone server)
#   PORT (8000), BOOTSTRAP_PORT (8998), GPUS (0,1,2,3), MEM (0.85), CHUNK (32768), MAXREQ (512), CG_BS (512)
#   NAME (glm53-pd-cp-prefill), IMG, WT (worktree of glm53-pd-cp), MODEL_DIR, XENV (extra "-e K=V ..."), XDOCKER
W=${W:-/home/qilihuan/workspace/dockerx/glm53_fp8}
WT=${WT:-/home/qilihuan/workspace/code/sglang_glm53_pd_cp}
MODEL_DIR=${MODEL_DIR:-/mnt/nvme1/data/qilihuan_glm53/models}
MODEL_C=${MODEL_C:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
SGL_CACHE=${SGL_CACHE:-$W/tmp/sgl_cache}; mkdir -p $SGL_CACHE
IMG=${IMG:-glm53-dep8-aiter:dev}
NAME=${NAME:-glm53-pd-cp-prefill}
GPUS=${GPUS:-0,1,2,3}
PD=${PD:-1}
PD_ARGS=""; PD_ENV=""
if [ "$PD" = 1 ]; then
  PD_ARGS="--disaggregation-mode prefill --disaggregation-bootstrap-port ${BOOTSTRAP_PORT:-8998}"
  PD_ENV="-e SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1"
fi
docker rm -f $NAME 2>/dev/null
exec docker run --rm --name $NAME \
  --network host --ipc host --privileged \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=$GPUS -e ROCR_VISIBLE_DEVICES=$GPUS \
  -v $MODEL_DIR:/models \
  -v $WT/python/sglang:/sgl-workspace/sglang/python/sglang \
  -v $WT/rust:/sgl-workspace/sglang/rust -v $SGL_CACHE:/sgl_cache -e SGLANG_CACHE_DIR=/sgl_cache \
  -v $W/tmp/pylib:/pylib -e PYTHONPATH=/pylib \
  -e PYTHONNOUSERSITE=1 -e SGLANG_TIMEOUT_KEEP_ALIVE=900 -e SGLANG_OPT_USE_TOPK_V2=true -e SGLANG_DSA_A8W8=1 \
  $PD_ENV $XENV $XDOCKER \
  $IMG \
  python3 -m sglang.launch_server \
  --model-path $MODEL_C \
  --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code --host 0.0.0.0 --port ${PORT:-8000} \
  --tensor-parallel-size 4 --expert-parallel-size 1 \
  --enable-prefill-cp --cp-strategy interleave --enable-cp-decode-attn-tp \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend aiter --dsa-decode-backend triton \
  --chunked-prefill-size ${CHUNK:-32768} --mem-fraction-static ${MEM:-0.85} \
  --context-length 264192 --max-running-requests ${MAXREQ:-512} --cuda-graph-max-bs-decode ${CG_BS:-512} \
  $PD_ARGS \
  --watchdog-timeout 1800 --enable-metrics "$@"
