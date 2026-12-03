#!/bin/bash
# Build the glm53-dep8-aiter image.
#   build.sh [--base IMAGE] [--tag TAG] [--branch BRANCH] [--repo URL_OR_PATH] [--ctx DIR] [--max-jobs N]
# Defaults build the final recipe on the local glm53-cp base. On rebay_0909 pass
#   --base lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261105
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=sabreshao/sglang:glm53-cp-mi35x-20261103
TAG=glm53-dep8-aiter:dev
BRANCH=glm53-megamoe-fused
REPO=https://github.com/qilihuan/aiter
CTX=/home/qilihuan/workspace/dockerx/glm53_fp8/tmp/aiter_image_ctx
MAX_JOBS=128
while [ $# -gt 0 ]; do
  case $1 in
    --base) BASE=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --branch) BRANCH=$2; shift 2;;
    --repo) REPO=$2; shift 2;;
    --ctx) CTX=$2; shift 2;;
    --max-jobs) MAX_JOBS=$2; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
rm -rf "$CTX"; mkdir -p "$CTX"
git clone --depth 1 --branch "$BRANCH" "$REPO" "$CTX/aiter"
git -C "$CTX/aiter" submodule update --init --depth 1 3rdparty/composable_kernel
cp "$HERE/Dockerfile" "$CTX/Dockerfile"
# --network host: the default bridge network does not work on these hosts.
docker build --network host --build-arg BASE="$BASE" --build-arg MAX_JOBS="$MAX_JOBS" \
  -t "$TAG" -f "$CTX/Dockerfile" "$CTX" 2>&1 | tee "$CTX/../aiter_image_build_$(echo "$TAG" | tr ':/' '__').log"
rm -rf "$CTX"
