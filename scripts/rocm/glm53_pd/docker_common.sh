# Sourced by serve_*.sh. Builds the docker prefix in $DOCKER_BASE (array) for one role.
# Needs: NAME GPUS (e.g. 0,1,2,3) plus env_pd.sh. Extra docker args: $XDOCKER, extra env: $XENV.
source $(dirname ${BASH_SOURCE[0]})/env_pd.sh
mkdir -p $SGL_CACHE
CSV=$WT/scripts/rocm/glm53_dep8/a8w8_blockscale_bpreshuffle_tuned_gemm_glm53dep8_decode.csv
CSV_ARGS=""
[ "${TUNED:-1}" = 1 ] && CSV_ARGS="-v $CSV:/sgl-workspace/aiter/aiter/configs/model_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_glm53dep8_decode.csv:ro"
docker rm -f $NAME >/dev/null 2>&1
DOCKER_BASE="docker run --rm --name $NAME --network host --ipc host --privileged \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=$GPUS \
  -v $MODEL_DIR:$MODEL_MNT -v $WT/python/sglang:/sgl-workspace/sglang/python/sglang -v $WT/rust:/sgl-workspace/sglang/rust \
  -v $SGL_CACHE:/sgl_cache -e SGLANG_CACHE_DIR=/sgl_cache -v $PYLIB:/pylib -e PYTHONPATH=/pylib $CSV_ARGS \
  -e PYTHONNOUSERSITE=1 -e SGLANG_TIMEOUT_KEEP_ALIVE=900 -e SGLANG_OPT_USE_TOPK_V2=true -e SGLANG_DSA_A8W8=1 \
  -e SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=${ALL_CP:-1} \
  -e MORI_DISABLE_AUTO_XGMI=0 \
  -e SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${PD_TIMEOUT:-3600} -e SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${PD_TIMEOUT:-3600} \
  $XENV $XDOCKER $IMG"
