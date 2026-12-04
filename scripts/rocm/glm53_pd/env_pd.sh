# Shared settings for the single-node PD scripts (local host, 8x MI355X).
export W=${W:-/home/qilihuan/workspace/dockerx/glm53_fp8}
export WT=${WT:-/home/qilihuan/workspace/code/sglang_glm53_pd}
export MODEL_DIR=${MODEL_DIR:-/mnt/nvme1/data/qilihuan_glm53/models}
export MODEL_MNT=/models
export MODEL_C=/models/GLM-5.3-Quark-MXFP4-AttnFP8
export IMG=${IMG:-glm53-dep8-aiter:dev}
export SGL_CACHE=${SGL_CACHE:-$W/tmp/sgl_cache}
export PYLIB=${PYLIB:-$W/tmp/pylib}
export P_PORT=${P_PORT:-30001} D_PORT=${D_PORT:-30002} R_PORT=${R_PORT:-8000} BOOT_PORT=${BOOT_PORT:-8998}
# Transfer backend: mooncake (tcp+hip GPU-IPC transport, no RDMA NIC). mori XGMI fallback works but is ~10x slower here.
export BACKEND=${BACKEND:-mooncake}
