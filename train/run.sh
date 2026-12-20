#!/usr/bin/env bash
set -e
case "${1:-help}" in
    help|-h|--help)
        cat <<'USAGE'
  train/run.sh fetch-vqa [--config train/vqa.yaml]
  train/run.sh prepare-vqa [--config train/vqa.yaml]
  train/run.sh index
  train/run.sh test
  GPU=0 train/run.sh isolation [--with-vqa] --out PATH
  GPUS=0,1,2,3,4,5,6,7 train/run.sh train --experiment NAME [--smoke N] [--workers N]
      [--stop-after STEP] [--resume] [--no-vqa] [--unpacked] [--benchmark]

Prepare the robot index and, for mixed training, the VQA bank first. VQA is
enabled by train/config.yaml and requires packing. Set mtp: null to disable the
stage 2 Think auxiliary loss and MTP export. For --unpacked, pass --no-vqa.
Each new run needs a unique NAME. Use the same configuration and world size
with --resume. A smoke run takes up to N updates per stage and writes resumable
shards only at an explicit --stop-after step.
Set SFT_CONFIG to override train/config.yaml.
USAGE
        exit 0 ;;
esac
cd "$(dirname "$0")/.."
source train/runtime.sh
set -uo pipefail
mode=$1
shift
case "$mode" in
    fetch-vqa) exec python -m train.fetch_vqa "$@" ;;
    prepare-vqa) exec python -m train.prepare_vqa "$@" ;;
    index) exec python -m train.index --config "$SFT_CONFIG" "$@" ;;
    train)
        ids=${GPUS:-0,1,2,3,4,5,6,7}
        IFS=, read -ra ranks <<< "$ids"
        exec python -m train.lease "$ids" sft-train torchrun --standalone \
          --nproc-per-node="${#ranks[@]}" -m train --config "$SFT_CONFIG" "$@" ;;
    isolation) exec python -m train.lease "${GPU:-0}" sft-isolation \
          python -m train.isolation --config "$SFT_CONFIG" "$@" ;;
    test) python -m unittest discover -v -s model/tests -t .
          exec python -m unittest discover -v -s train/tests -t . ;;
    *) echo "Unknown command $mode. See train/run.sh --help" >&2; exit 2 ;;
esac
