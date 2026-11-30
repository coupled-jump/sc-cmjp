#!/usr/bin/env bash
# Fine-tune Lumina-DiMOO into a CO₂Jump model with torchrun (single- or multi-node).
#
#   bash scripts/train/train.sh edit                       # 1 node × all GPUs
#   bash scripts/train/train.sh maze --epochs 10           # extra args are forwarded to train.py
#
#   # multi-node: run on every node (paper: 8 nodes × 8 H100, global batch 512 for edit)
#   NNODES=8 NODE_RANK=$RANK MASTER_ADDR=node0 MASTER_PORT=29500 bash scripts/train/train.sh edit
#
# Env: NNODES (1) NODE_RANK (0) NPROC_PER_NODE (all GPUs) MASTER_ADDR (127.0.0.1) MASTER_PORT (29500)
#      INIT_FROM (Alpha-VLLM/Lumina-DiMOO) DATA_CONFIG (configs/<task>.yaml) OUTPUT_DIR (outputs/train/<task>)
set -euo pipefail
TASK=${1:?usage: train.sh {edit|maze|nonogram} [extra train.py args]}; shift

# Paper presets: per-GPU batch, max sequence length, epochs.
case $TASK in
  edit)     BATCH=8; MAX_SEQ_LEN=4096; EPOCHS=100  ;;
  maze)     BATCH=4; MAX_SEQ_LEN=7168; EPOCHS=200  ;;
  nonogram) BATCH=8; MAX_SEQ_LEN=3072; EPOCHS=1000 ;;
  *) echo "unknown task: $TASK"; exit 1 ;;
esac

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
INIT_FROM=${INIT_FROM:-Alpha-VLLM/Lumina-DiMOO}
DATA_CONFIG=${DATA_CONFIG:-configs/$TASK.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/train/$TASK}
mkdir -p "$OUTPUT_DIR"

echo "[$TASK] $NNODES node(s) × $NPROC_PER_NODE GPU(s), batch/GPU $BATCH, global batch $((NNODES * NPROC_PER_NODE * BATCH)) → $OUTPUT_DIR"
torchrun --nnodes "$NNODES" --node_rank "$NODE_RANK" --nproc_per_node "$NPROC_PER_NODE" \
         --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
  scripts/train/train.py \
    --task "$TASK" \
    --data_config "$DATA_CONFIG" \
    --init_from "$INIT_FROM" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH" --accum_iter 1 \
    --max_seq_len "$MAX_SEQ_LEN" \
    --epochs "$EPOCHS" --warmup_epochs 0.001 \
    --lr 2e-5 --min_lr 2e-5 --wd 0.1 --dropout 0.05 --clip_grad 4 \
    --num_workers 16 --save_iteration_interval 1000 \
    --model_parallel_size 1 --data_parallel fsdp --precision bf16 --grad_precision fp32 \
    "$@" 2>&1 | tee -a "$OUTPUT_DIR/train_node$NODE_RANK.log"
