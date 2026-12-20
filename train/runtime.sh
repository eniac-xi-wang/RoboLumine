# Source from a repository entry point before launching any GPU process.
if [[ "${CONDA_DEFAULT_ENV:-}" != "${TOOLARM_ENV:-toolarm}" ]]; then
    source "${TOOLARM_ACTIVATE:-$HOME/miniconda3/bin/activate}" "${TOOLARM_ENV:-toolarm}" || return 1
fi
export TOOLARM_LOG_DIR="${TOOLARM_LOG_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/toolarm/logs}"
export TOOLARM_CONFIG="${TOOLARM_CONFIG:-${XDG_CACHE_HOME:-$HOME/.cache}/toolarm/libero}"
source data_pipeline/env.sh || return 1
export TOOLARM_SCHEDULER="${TOOLARM_SCHEDULER:-}"
export TOOLARM_SCHEDULER_ROOT="${TOOLARM_SCHEDULER_ROOT:-$TOOLARM_LOG_DIR/scheduler}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HOME="$TOOLARM_SHARED/hf" TORCH_HOME="$TOOLARM_SHARED/cache/torch"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 LP_NUM_THREADS=2 NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export SFT_CONFIG="${SFT_CONFIG:-train/config.yaml}"
