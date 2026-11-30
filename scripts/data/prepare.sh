#!/usr/bin/env bash
# Download a JFull-1.4M corpus from the Hub and turn it into a training index of VQ codes.
#
#   bash scripts/data/prepare.sh edit        # JEdit-1M, already pre-tokenized → data/pretokenized/edit/all_records.json
#   bash scripts/data/prepare.sh maze        # JMaze-200K (pre-tokenized here) → data/pretokenized/maze/all_records.json
#   bash scripts/data/prepare.sh nonogram    # JNono-200K (pre-tokenized here) → data/pretokenized/nonogram/all_records.json
#
# Env: NGPU (default: all visible GPUs), DATA_DIR (default: data), VAE (default: Alpha-VLLM/Lumina-DiMOO)
#      IMAGE_ROOT (edit only): pre-tokenize JEdit-1M from your own copy of the images instead.
set -euo pipefail
TASK=${1:?usage: prepare.sh {edit|maze|nonogram}}
DATA_DIR=${DATA_DIR:-data}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}; NGPU=$(( NGPU > 0 ? NGPU : 1 ))
VAE=${VAE:-Alpha-VLLM/Lumina-DiMOO}
REPO=lmquan/JFull-1.4M
RAW=$DATA_DIR/JFull-1.4M
OUT=$DATA_DIR/pretokenized/$TASK
mkdir -p "$RAW" "$OUT"

if [[ $TASK == edit && -z ${IMAGE_ROOT:-} ]]; then
  # JEdit-1M ships as VQ codes (Lumina-DiMOO VQ-VAE, 512px): no images or GPUs needed.
  ZIP=imgedit_omniedit_1M_pretokenized_512.zip
  hf download "$REPO" "$ZIP" --repo-type dataset --local-dir "$RAW"
  SHARDS=$OUT/ti2ti_imgedit_omniedit_1M_vae_code-512
  [ -d "$SHARDS" ] || { echo "Unzipping $ZIP (≈2M small files)…"; unzip -q "$RAW/$ZIP" -d "$OUT"; }
  python scripts/data/concat_records.py --record_dir "$SHARDS" --path_root "$OUT" --save_path "$OUT/all_records.json"
  exit 0
fi

case $TASK in
  maze)
    hf download "$REPO" Maze-6to20-200k.zip --repo-type dataset --local-dir "$RAW"
    [ -d "$RAW/Maze-6to20-200k" ] || unzip -q "$RAW/Maze-6to20-200k.zip" -d "$RAW"
    JSONL=$RAW/Maze-6to20-200k/maze_records.jsonl; IMAGE_ROOT=$RAW/Maze-6to20-200k/images ;;
  nonogram)
    hf download "$REPO" Nonogram-200k.zip --repo-type dataset --local-dir "$RAW"
    [ -d "$RAW/Nonogram-200k" ] || unzip -q "$RAW/Nonogram-200k.zip" -d "$RAW"
    JSONL=$RAW/Nonogram-200k/nonogram_records.jsonl; IMAGE_ROOT=$RAW/Nonogram-200k/images ;;
  edit)
    hf download "$REPO" imgedit_omniedit_1M.jsonl --repo-type dataset --local-dir "$RAW"
    JSONL=$RAW/imgedit_omniedit_1M.jsonl ;;  # IMAGE_ROOT must contain imgedit/ and OmniEdit-368k/
  *) echo "unknown task: $TASK"; exit 1 ;;
esac

echo "Pre-tokenizing $JSONL with $NGPU GPU(s) → $OUT"
for ((i = 0; i < NGPU; i++)); do
  CUDA_VISIBLE_DEVICES=$i python scripts/data/pretokenize.py --jsonl "$JSONL" --image_root "$IMAGE_ROOT" \
    --out_dir "$OUT" --vae "$VAE" --shard "$i" --num_shards "$NGPU" > "$OUT/log_$i.txt" 2>&1 &
done
wait
python scripts/data/concat_records.py --record_dir "$OUT"
