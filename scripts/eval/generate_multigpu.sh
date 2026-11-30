#!/usr/bin/env bash
# Run scripts/eval/generate.py with one shard per GPU on this machine.
#   bash scripts/eval/generate_multigpu.sh --task edit --benchmark ... --image_root ... --output_dir ...
# For several machines, set NUM_MACHINES and MACHINE_RANK (shards are interleaved).
set -euo pipefail
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
NUM_MACHINES=${NUM_MACHINES:-1}
MACHINE_RANK=${MACHINE_RANK:-0}
TOTAL=$((NGPU * NUM_MACHINES))

for ((g = 0; g < NGPU; g++)); do
  SHARD=$((MACHINE_RANK * NGPU + g))
  CUDA_VISIBLE_DEVICES=$g python scripts/eval/generate.py "$@" --shard "$SHARD" --num_shards "$TOTAL" &
done
wait
echo "All ${NGPU} shards on machine ${MACHINE_RANK} finished."
