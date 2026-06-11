#!/bin/bash
# =============================================================
# run_geo_utility.sh
# 主对比实验：在所有数据集上运行所有 context 选择方法
# =============================================================
# 用法：
#   bash scripts/run_geo_utility.sh --root_dir /path/to/root
#   bash scripts/run_geo_utility.sh --root_dir /path/to/root --dataset nq --method geo_utility
# =============================================================

set -e

# ── 默认参数 ──────────────────────────────────────────────────
ROOT_DIR=""
DATASETS="nq triviaqa hotpotqa 2wikimultihopqa asqa fever"
METHODS="cosine pmi kv_cache geo_utility"
GENERATOR="llama3-8B-instruct"
RETRIEVER="e5"
GPU_ID="0"
MODE="test"
RETRIEVAL_TOPK=10
REFINER_TOPK=5
TEST_SAMPLE_NUM=1000

# ── 解析命令行参数 ─────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --root_dir)       ROOT_DIR="$2";       shift 2 ;;
    --dataset)        DATASETS="$2";       shift 2 ;;
    --method)         METHODS="$2";        shift 2 ;;
    --generator)      GENERATOR="$2";      shift 2 ;;
    --retriever)      RETRIEVER="$2";      shift 2 ;;
    --gpu_id)         GPU_ID="$2";         shift 2 ;;
    --mode)           MODE="$2";           shift 2 ;;
    --retrieval_topk) RETRIEVAL_TOPK="$2"; shift 2 ;;
    --refiner_topk)   REFINER_TOPK="$2";   shift 2 ;;
    --test_sample_num) TEST_SAMPLE_NUM="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$ROOT_DIR" ]]; then
  echo "Error: --root_dir is required"
  echo "Usage: bash scripts/run_geo_utility.sh --root_dir /path/to/root [options]"
  exit 1
fi

OUTPUT_DIR="$ROOT_DIR/experiments/main_results"
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "  Root Dir      : $ROOT_DIR"
echo "  Datasets      : $DATASETS"
echo "  Methods       : $METHODS"
echo "  Generator     : $GENERATOR"
echo "  Retriever     : $RETRIEVER"
echo "  Output Dir    : $OUTPUT_DIR"
echo "============================================================"

# ── 主循环 ────────────────────────────────────────────────────
for DATASET in $DATASETS; do
  for METHOD in $METHODS; do

    OUTPUT_FILE="$OUTPUT_DIR/${METHOD}_${DATASET}_${MODE}.json"

    # 跳过已完成的实验
    if [[ -f "$OUTPUT_FILE" ]]; then
      echo "[SKIP] $METHOD on $DATASET — result already exists at $OUTPUT_FILE"
      continue
    fi

    echo ""
    echo ">>> Running: method=$METHOD  dataset=$DATASET"
    echo "    Output : $OUTPUT_FILE"

    python scripts/run_geo_utility.py \
      --root_dir       "$ROOT_DIR" \
      --dataset        "$DATASET" \
      --method         "$METHOD" \
      --generator      "$GENERATOR" \
      --retriever      "$RETRIEVER" \
      --gpu_id         "$GPU_ID" \
      --mode           "$MODE" \
      --retrieval_topk "$RETRIEVAL_TOPK" \
      --refiner_topk   "$REFINER_TOPK" \
      --test_sample_num "$TEST_SAMPLE_NUM" \
      --output_dir     "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/${METHOD}_${DATASET}_${MODE}.log"

    echo "<<< Done: $METHOD on $DATASET"
  done
done

echo ""
echo "============================================================"
echo "  All experiments finished."
echo "  Results saved in: $OUTPUT_DIR"
echo "============================================================"
