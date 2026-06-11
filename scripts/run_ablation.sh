#!/bin/bash
# =============================================================
# run_ablation.sh
# 消融实验：验证 ID / CKA / OT 各几何量的独立贡献
# 以及 OT 子需求分解模式的影响（single_point / retrieval / llm）
# =============================================================
# 用法：
#   bash scripts/run_ablation.sh --root_dir /path/to/root
#   bash scripts/run_ablation.sh --root_dir /path/to/root --dataset nq
# =============================================================

set -e

# ── 默认参数 ──────────────────────────────────────────────────
ROOT_DIR=""
DATASETS="nq triviaqa hotpotqa"   # 消融实验默认只跑 3 个数据集
GENERATOR="llama3-8B-instruct"
RETRIEVER="e5"
GPU_ID="0"
MODE="test"
RETRIEVAL_TOPK=10
REFINER_TOPK=5
TEST_SAMPLE_NUM=500   # 消融实验用较少样本

# ── 解析命令行参数 ─────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --root_dir)       ROOT_DIR="$2";       shift 2 ;;
    --dataset)        DATASETS="$2";       shift 2 ;;
    --generator)      GENERATOR="$2";      shift 2 ;;
    --gpu_id)         GPU_ID="$2";         shift 2 ;;
    --mode)           MODE="$2";           shift 2 ;;
    --test_sample_num) TEST_SAMPLE_NUM="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$ROOT_DIR" ]]; then
  echo "Error: --root_dir is required"
  exit 1
fi

OUTPUT_DIR="$ROOT_DIR/experiments/ablation"
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "  消融实验 | Root Dir: $ROOT_DIR"
echo "  Datasets: $DATASETS"
echo "============================================================"

# ── Part 1: 各几何量消融 ──────────────────────────────────────
# 格式：变体名称 use_id use_cka use_ot ot_mode
ABLATION_VARIANTS=(
  "only_id       true  false false retrieval"
  "only_cka      false true  false retrieval"
  "only_ot       false false true  retrieval"
  "id_cka        true  true  false retrieval"
  "id_ot         true  false true  retrieval"
  "cka_ot        false true  true  retrieval"
  "full          true  true  true  retrieval"
)

echo ""
echo "── Part 1: 几何量消融 ──────────────────────────────────"

for DATASET in $DATASETS; do
  for VARIANT_STR in "${ABLATION_VARIANTS[@]}"; do
    read -r VARIANT USE_ID USE_CKA USE_OT OT_MODE <<< "$VARIANT_STR"

    OUTPUT_FILE="$OUTPUT_DIR/ablation_${VARIANT}_${DATASET}_${MODE}.json"
    if [[ -f "$OUTPUT_FILE" ]]; then
      echo "[SKIP] ablation/$VARIANT on $DATASET"
      continue
    fi

    echo ">>> ablation/$VARIANT  dataset=$DATASET"

    python scripts/run_geo_utility.py \
      --root_dir        "$ROOT_DIR" \
      --dataset         "$DATASET" \
      --method          geo_utility \
      --generator       "$GENERATOR" \
      --retriever       "$RETRIEVER" \
      --gpu_id          "$GPU_ID" \
      --mode            "$MODE" \
      --retrieval_topk  "$RETRIEVAL_TOPK" \
      --refiner_topk    "$REFINER_TOPK" \
      --test_sample_num "$TEST_SAMPLE_NUM" \
      --output_dir      "$OUTPUT_DIR" \
      --use_id          "$USE_ID" \
      --use_cka         "$USE_CKA" \
      --use_ot          "$USE_OT" \
      --ot_mode         "$OT_MODE" \
      2>&1 | tee "$OUTPUT_DIR/ablation_${VARIANT}_${DATASET}_${MODE}.log"

    # 重命名输出文件加上变体名称
    if [[ -f "$OUTPUT_DIR/geo_utility_${DATASET}_${MODE}.json" ]]; then
      mv "$OUTPUT_DIR/geo_utility_${DATASET}_${MODE}.json" "$OUTPUT_FILE"
    fi

    echo "<<< Done: ablation/$VARIANT on $DATASET"
  done
done

# ── Part 2: OT 模式消融 ───────────────────────────────────────
OT_MODES=("single_point" "retrieval")
# llm 模式需要离线预计算，视环境决定是否启用
# OT_MODES=("single_point" "retrieval" "llm")

echo ""
echo "── Part 2: OT 模式消融 ─────────────────────────────────"

for DATASET in $DATASETS; do
  for OT_MODE in "${OT_MODES[@]}"; do
    OUTPUT_FILE="$OUTPUT_DIR/ot_mode_${OT_MODE}_${DATASET}_${MODE}.json"
    if [[ -f "$OUTPUT_FILE" ]]; then
      echo "[SKIP] ot_mode/$OT_MODE on $DATASET"
      continue
    fi

    echo ">>> ot_mode/$OT_MODE  dataset=$DATASET"

    python scripts/run_geo_utility.py \
      --root_dir        "$ROOT_DIR" \
      --dataset         "$DATASET" \
      --method          geo_utility \
      --generator       "$GENERATOR" \
      --retriever       "$RETRIEVER" \
      --gpu_id          "$GPU_ID" \
      --mode            "$MODE" \
      --retrieval_topk  "$RETRIEVAL_TOPK" \
      --refiner_topk    "$REFINER_TOPK" \
      --test_sample_num "$TEST_SAMPLE_NUM" \
      --output_dir      "$OUTPUT_DIR" \
      --use_id          true \
      --use_cka         true \
      --use_ot          true \
      --ot_mode         "$OT_MODE" \
      2>&1 | tee "$OUTPUT_DIR/ot_mode_${OT_MODE}_${DATASET}_${MODE}.log"

    if [[ -f "$OUTPUT_DIR/geo_utility_${DATASET}_${MODE}.json" ]]; then
      mv "$OUTPUT_DIR/geo_utility_${DATASET}_${MODE}.json" "$OUTPUT_FILE"
    fi

    echo "<<< Done: ot_mode/$OT_MODE on $DATASET"
  done
done

# ── 汇总消融结果 ───────────────────────────────────────────────
echo ""
echo "── 汇总消融结果 ────────────────────────────────────────"
python experiments/ablation/run_ablation.py \
  --result_dir "$OUTPUT_DIR" \
  --output     "$OUTPUT_DIR/ablation_summary.json" \
  2>/dev/null || echo "(汇总脚本需结果文件就绪后运行)"

echo ""
echo "============================================================"
echo "  消融实验完成。结果保存在: $OUTPUT_DIR"
echo "============================================================"
