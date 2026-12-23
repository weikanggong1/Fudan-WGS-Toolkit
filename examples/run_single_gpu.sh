#!/usr/bin/env bash
# 从已激活的预处理环境运行一份完整单卡样本。只管理本进程新建的 MPS 服务。
set -euo pipefail
umask 077
: "${DATA:?需要 DATA}" "${BUILD:?需要 BUILD}" "${OUT:?需要 OUT}"
: "${SAMPLE_ID:?需要 SAMPLE_ID}" "${PROJECT_GPU_UUID:?需要 PROJECT_GPU_UUID}"
: "${CONDA_PREFIX:?先激活预处理环境}"
[[ $SAMPLE_ID =~ ^[A-Za-z0-9_.-]+$ && $SAMPLE_ID != 0 && $SAMPLE_ID != . && $SAMPLE_ID != .. ]] || exit 2
[[ $PROJECT_GPU_UUID =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || exit 2
here=$(cd -P -- "$(dirname -- "$0")" && pwd)
export CUDA_VISIBLE_DEVICES="$PROJECT_GPU_UUID"
export JAVA_HOME="$CONDA_PREFIX" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FUDAN_WGS_VCF_PTX_DIR="$BUILD/vcf_ptx"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p -- "$OUT/$SAMPLE_ID" "$FUDAN_WGS_VCF_PTX_DIR"
export TMPDIR="$OUT/$SAMPLE_ID/tmp"
mkdir -p -- "$TMPDIR"

# 已有调度器管理 MPS 时选 WGS_PRIVATE_MPS=0，直接继承作业环境。
if [[ ${WGS_PRIVATE_MPS:-1} == 1 ]]; then
    command -v nvidia-cuda-mps-control >/dev/null
    pipe_dir=$(mktemp -d /tmp/wgs-mps-XXXXXXXX)
    export CUDA_MPS_PIPE_DIRECTORY="$pipe_dir"
    export CUDA_MPS_LOG_DIRECTORY="$OUT/$SAMPLE_ID/mps_logs"
    mkdir -p -- "$CUDA_MPS_LOG_DIRECTORY"
    env -u LD_LIBRARY_PATH nvidia-cuda-mps-control -d
    close_private_mps() {
        printf 'quit\n' | env -u LD_LIBRARY_PATH nvidia-cuda-mps-control || true
        rmdir -- "$pipe_dir" 2>/dev/null || true
    }
    trap close_private_mps EXIT
fi

python "$here/single_sample.py" gpu --sample-id "$SAMPLE_ID" \
    --data "$DATA" --build "$BUILD" --output "$OUT/$SAMPLE_ID/gpu" "$@"
