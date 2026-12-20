#!/usr/bin/env bash
set -e
case "${1:-help}" in
    help|-h|--help)
        cat <<'USAGE'
  eval/run.sh test
  eval/run.sh recovery --out PATH
  GPU=0 eval/run.sh evaluate --checkpoint DIR --out PATH [--backend sash|vllm]
      [--smoke TICKS] [--mode auto|direct] [--think-decoder auto|mtp|graph|original] [--no-speculation]
  GPU=0 eval/run.sh vqa [--checkpoint DIR] [--limit N] --out PATH
  GPU=0 eval/run.sh stream --checkpoint DIR --out PATH
  GPU=0 eval/run.sh verify-export --checkpoint DIR --out PATH [--world 8]
  GPUS=0,1,2,3 eval/run.sh routes --checkpoint DIR --out PATH

Use an exported hf-* directory. Evaluation defaults to SASH with speculation.
Auto uses the trained MTP CUDA graph when exported. Older checkpoints use the original decoder.
A smoke run uses one task and seed across all conditions. The recovery command
replays recorded controls. The stream command checks long-context state.
For verify-export, set --world to the training GPU count.
USAGE
        exit 0 ;;
esac
cd "$(dirname "$0")/.."
source train/runtime.sh
set -uo pipefail
mode=$1
shift
export MUJOCO_EGL_DEVICE_ID=0
case "$mode" in
    evaluate)
        export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
        exec python -m train.lease "${GPU:-0}" sft-eval \
          python -m eval.evaluate --config "$SFT_CONFIG" "$@" ;;
    vqa) exec python -m train.lease "${GPU:-0}" sft-vqa \
          python -m eval.check_vqa --config "$SFT_CONFIG" "$@" ;;
    stream) exec python -m train.lease "${GPU:-0}" sft-stream \
          python -m eval.verify_stream --config "$SFT_CONFIG" "$@" ;;
    verify-export) exec python -m train.lease "${GPU:-0}" sft-export-check \
          python -m eval.verify_export "$@" ;;
    routes)
        ids=${GPUS:-0,1,2,3}
        IFS=, read -ra ranks <<< "$ids"
        exec python -m train.lease "$ids" sft-routes torchrun --standalone \
          --nproc-per-node="${#ranks[@]}" -m eval.check_routes "$@" ;;
    recovery) exec python -m eval.recovery_fixture --config "$SFT_CONFIG" "$@" ;;
    test) exec python -m unittest discover -v -s eval/tests -t . ;;
    *) echo "Unknown command $mode. See eval/run.sh --help" >&2; exit 2 ;;
esac
