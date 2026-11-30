#!/usr/bin/env bash
# Download the evaluation benchmarks into $DATA_DIR (default: data/).
#   ImgEdit-Bench (single-turn, 737 edits)  → data/ImgEdit/Benchmark/singleturn/
#   JMaze-Test500 / JNono-Test500           → data/JFull-1.4M/{Maze-3to22-Test500,Nonogram-Test500}/
set -euo pipefail
DATA_DIR=${DATA_DIR:-data}
mkdir -p "$DATA_DIR/ImgEdit"
hf download sysuyy/ImgEdit Benchmark.tar --repo-type dataset --local-dir "$DATA_DIR/ImgEdit"
tar -xf "$DATA_DIR/ImgEdit/Benchmark.tar" -C "$DATA_DIR/ImgEdit"
hf download lmquan/JFull-1.4M --repo-type dataset --local-dir "$DATA_DIR/JFull-1.4M" \
  --include "Maze-3to22-Test500/*" "Nonogram-Test500/*"
echo "Benchmarks ready under $DATA_DIR/"
