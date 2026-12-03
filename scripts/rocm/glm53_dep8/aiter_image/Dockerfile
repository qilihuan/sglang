# glm53-dep8-aiter: base image + the glm53-megamoe-fused aiter branch (MegaMoEV2 fused small_m / large_m for
# GLM-5.3 EP8) + FlyDSL 0.5.3. Build with build.sh (it prepares the context `aiter/` = branch checkout with the
# composable_kernel submodule).
#
# BASE:
#   sabreshao/sglang:glm53-cp-mi35x-20261103          (final recipe: sglang fork glm53-cp-v2 + torch 2.11 ROCm 10 + mori)
#   lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261105 (rebay_0909, no glm53-cp image there; same aiter / mori / torch)
#
# The base aiter (285579b62) carries local changes of the glm53-cp image. All of them are commits of the branch, so the
# checkout replaces /sgl-workspace/aiter without a copy step:
#   - aiter/configs/model_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_glm53cp.csv
#   - aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4/GEMM-AFP4WFP4-N=6144-K=1536.json (NaN workaround)
#   - hsa/gfx950/mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm.co (replaced qh64 a8w8 MLA kernel)
#   - aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py (lru_cache(32) -> cache)
#   - csrc/cpp_itfs/torch_utils.py (torch.Stream branch; already in upstream main)
ARG BASE=sabreshao/sglang:glm53-cp-mi35x-20261103
FROM ${BASE}
# `| tail` style pipes must not hide a failing build.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG FLYDSL_VERSION=0.5.3
ARG MAX_JOBS=128
# Empty: keep the mori of the base image (0.5.22.dev / f39fa765, enough for MegaMoEV2). E.g. "1.2.5" to pip install amd-mori.
ARG MORI_VERSION=""

RUN pip install --no-cache-dir "flydsl==${FLYDSL_VERSION}" \
    && if [ -n "${MORI_VERSION}" ]; then pip install --no-cache-dir "amd-mori==${MORI_VERSION}"; fi

# Replace the base aiter tree (its prebuilt modules belong to the old sources).
# Drop the old editable install too: its metadata would keep reporting the base version.
RUN pip uninstall -y amd-aiter && rm -rf /sgl-workspace/aiter
COPY aiter /sgl-workspace/aiter
WORKDIR /sgl-workspace/aiter

# AITER_MEGA_FIXED_SLOT_MAX_MTPR=511: the small-input kernels for 256 / 512 rows a rank need fixed-slot dispatch; the FlyDSL AOT
# cache keys its kernels on this variable, so the prebuild and the serving process must use the same value (it stays in the image).
# `pip install -e .` fails with PREBUILD_KERNELS=1 (metadata stage has no aiter/ on the path): use setup.py develop.
ENV GPU_ARCHS=gfx950 \
    PREBUILD_KERNELS=1 \
    AITER_MEGA_FIXED_SLOT_MAX_MTPR=511 \
    BUILD_AITER_ALL=1 \
    MAX_JOBS=${MAX_JOBS} \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.1.30.dev0+glm53megamoefused
RUN python3 setup.py develop 2>&1 | tee /tmp/aiter_build.log | tail -n 150 \
    && python3 -c "import flydsl, importlib.metadata as m; print('flydsl', m.version('flydsl'))" \
    && ls aiter/jit/*.so | wc -l
