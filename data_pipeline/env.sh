# Source after activating the toolarm Conda environment. Preserve the scheduler's device mask.
: "${CONDA_PREFIX:?Activate the toolarm Conda environment first}"
export TOOLARM_SHARED="${TOOLARM_SHARED:-$HOME/.local/share/robolumine}"
export TOOLARM_EXTERNAL="${TOOLARM_EXTERNAL:-$TOOLARM_SHARED/datasets/preflight/external-offline-v1}"
export RUA_HARNESS="${RUA_HARNESS:-$TOOLARM_SHARED/deps/rua-harness}"
export STUDENT="${STUDENT:-$TOOLARM_SHARED/weights/Qwen3.5-9B}"
export TEACHER="${TEACHER:-$TOOLARM_SHARED/weights/Fast-RUA-27B-RL}"
export ANNOTATOR="${ANNOTATOR:-$TOOLARM_SHARED/weights/Qwen3.8-27B}"
export SAM_CHECKPOINT="${SAM_CHECKPOINT:-$TOOLARM_SHARED/weights/sam3/sam3.pt}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="${TOOLARM_CONFIG:-$HOME/.cache/toolarm/libero}"
mkdir -p "$LIBERO_CONFIG_PATH"
if [ ! -e "$LIBERO_CONFIG_PATH/config.yaml" ]; then
    libero_dir="$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/libero/libero"
    cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $libero_dir
bddl_files: $libero_dir/bddl_files
init_states: $libero_dir/init_files
datasets: $TOOLARM_SHARED/datasets/libero
assets: $TOOLARM_SHARED/datasets/libero/assets
EOF
    unset libero_dir
fi
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$LIBERO_CONFIG_PATH/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$LIBERO_CONFIG_PATH/matplotlib}"
