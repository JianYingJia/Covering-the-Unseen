"""
run_ablation.py
===============
消融实验结果汇总与分析脚本。

功能：
  1. 读取 experiments/ablation/ 目录下所有消融实验结果 JSON
  2. 按变体（only_id, only_cka, full 等）和数据集汇总 EM/F1 指标
  3. 输出 Markdown 格式的对比表格
  4. 保存汇总 JSON

用法：
  python experiments/ablation/run_ablation.py \
      --result_dir experiments/ablation/ \
      --output experiments/ablation/ablation_summary.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── 消融变体顺序（用于表格排列）─────────────────────────────────
ABLATION_ORDER = [
    "only_id",
    "only_cka",
    "only_ot",
    "id_cka",
    "id_ot",
    "cka_ot",
    "full",
]

OT_MODE_ORDER = [
    "single_point",
    "retrieval",
    "llm",
]

DATASETS_ORDER = [
    "nq", "triviaqa", "hotpotqa", "2wikimultihopqa", "asqa", "fever"
]

METRICS = ["em", "f1"]


def parse_args():
    parser = argparse.ArgumentParser(description="消融实验结果汇总")
    parser.add_argument("--result_dir", type=str, default="experiments/ablation/",
                        help="消融实验结果目录")
    parser.add_argument("--output", type=str, default=None,
                        help="汇总 JSON 输出路径")
    parser.add_argument("--markdown", action="store_true", default=True,
                        help="打印 Markdown 格式表格")
    return parser.parse_args()


def load_result(path: str) -> Optional[dict]:
    """加载单个实验结果 JSON"""
    try:
        with open(path) as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"  Warning: Failed to load {path}: {e}")
        return None


def extract_metrics(data: dict) -> dict:
    """从结果 JSON 中提取 EM/F1 分数"""
    metrics = {}
    # 尝试常见字段名
    for metric in METRICS:
        for key in [metric, f"metric_{metric}", f"eval_{metric}"]:
            if key in data:
                metrics[metric] = float(data[key])
                break
        # 也尝试嵌套在 "eval_result" 下
        if metric not in metrics and "eval_result" in data:
            er = data["eval_result"]
            if isinstance(er, dict) and metric in er:
                metrics[metric] = float(er[metric])
    return metrics


def scan_results(result_dir: str) -> Tuple[dict, dict]:
    """
    扫描结果目录，返回：
      ablation_results[variant][dataset] = metrics_dict
      ot_mode_results[ot_mode][dataset]  = metrics_dict
    """
    ablation_results: Dict[str, Dict[str, dict]] = {}
    ot_mode_results: Dict[str, Dict[str, dict]] = {}

    result_dir = Path(result_dir)
    if not result_dir.exists():
        return ablation_results, ot_mode_results

    for fpath in sorted(result_dir.glob("*.json")):
        fname = fpath.stem  # e.g. "ablation_only_id_nq_test"

        # ── 几何量消融文件 ──
        if fname.startswith("ablation_"):
            parts = fname.split("_")
            # "ablation_{variant}_{dataset}_{mode}"
            # variant 可能含多个下划线，如 ablation_id_cka_nq_test
            # 从已知变体中匹配
            matched_variant = None
            matched_dataset = None
            for variant in ABLATION_ORDER:
                v_parts = ("ablation_" + variant).split("_")
                n = len(v_parts)
                if "_".join(parts[:n]) == "ablation_" + variant:
                    matched_variant = variant
                    # 剩余部分：dataset_mode
                    rest = parts[n:]
                    if rest:
                        matched_dataset = rest[0]
                    break

            if matched_variant and matched_dataset:
                data = load_result(str(fpath))
                if data:
                    m = extract_metrics(data)
                    if m:
                        ablation_results.setdefault(matched_variant, {})[matched_dataset] = m

        # ── OT 模式消融文件 ──
        elif fname.startswith("ot_mode_"):
            parts = fname.split("_")
            # "ot_mode_{ot_mode}_{dataset}_{mode}"
            matched_mode = None
            matched_dataset = None
            for ot_mode in OT_MODE_ORDER:
                prefix = "ot_mode_" + ot_mode
                if fname.startswith(prefix + "_"):
                    matched_mode = ot_mode
                    rest = fname[len(prefix)+1:].split("_")
                    if rest:
                        matched_dataset = rest[0]
                    break

            if matched_mode and matched_dataset:
                data = load_result(str(fpath))
                if data:
                    m = extract_metrics(data)
                    if m:
                        ot_mode_results.setdefault(matched_mode, {})[matched_dataset] = m

    return ablation_results, ot_mode_results


def format_markdown_table(
    results: Dict[str, Dict[str, dict]],
    row_order: List[str],
    datasets: List[str],
    title: str,
    metric: str = "f1",
) -> str:
    """生成 Markdown 格式表格"""
    # 只显示有结果的数据集
    available_datasets = [d for d in datasets if any(d in v for v in results.values())]
    if not available_datasets:
        return f"### {title}\n\n（暂无结果）\n"

    lines = [f"### {title} | Metric: {metric.upper()}", ""]
    header = "| 变体/模式 | " + " | ".join(available_datasets) + " | 平均 |"
    sep    = "|" + "---|" * (len(available_datasets) + 2)
    lines += [header, sep]

    for row_key in row_order:
        if row_key not in results:
            continue
        scores = []
        cells = [f"**{row_key}**"]
        for ds in available_datasets:
            val = results[row_key].get(ds, {}).get(metric, None)
            if val is not None:
                cells.append(f"{val*100:.1f}")
                scores.append(val)
            else:
                cells.append("—")
        avg = f"{np.mean(scores)*100:.1f}" if scores else "—"
        cells.append(avg)
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main():
    args = parse_args()

    ablation_results, ot_mode_results = scan_results(args.result_dir)

    if not ablation_results and not ot_mode_results:
        print(f"No ablation results found in: {args.result_dir}")
        print("Run 'bash scripts/run_ablation.sh' first to generate results.")
        # 仍然输出空的汇总
        summary = {"ablation": {}, "ot_mode": {}}
    else:
        summary = {
            "ablation": ablation_results,
            "ot_mode":  ot_mode_results,
        }

    # ── 打印 Markdown 表格 ──────────────────────────────────
    if args.markdown:
        print("\n" + "="*70)
        print("  消融实验结果汇总")
        print("="*70 + "\n")

        for metric in METRICS:
            print(format_markdown_table(
                ablation_results, ABLATION_ORDER, DATASETS_ORDER,
                title="Part 1: 几何量消融", metric=metric
            ))
            print()
            print(format_markdown_table(
                ot_mode_results, OT_MODE_ORDER, DATASETS_ORDER,
                title="Part 2: OT 模式消融", metric=metric
            ))
            print()

    # ── 数值汇总 ────────────────────────────────────────────
    print("\n── 关键数字对比（EM） ──────────────────────────────")
    for variant in ABLATION_ORDER:
        if variant not in ablation_results:
            continue
        scores = [v.get("em", 0.0) for v in ablation_results[variant].values()]
        if scores:
            print(f"  {variant:<20s}: avg EM = {np.mean(scores)*100:.2f}%  "
                  f"(n={len(scores)} datasets)")

    print("\n── OT 模式对比（EM）────────────────────────────────")
    for mode in OT_MODE_ORDER:
        if mode not in ot_mode_results:
            continue
        scores = [v.get("em", 0.0) for v in ot_mode_results[mode].values()]
        if scores:
            print(f"  {mode:<20s}: avg EM = {np.mean(scores)*100:.2f}%  "
                  f"(n={len(scores)} datasets)")

    # ── 保存汇总 ────────────────────────────────────────────
    output_path = args.output or os.path.join(args.result_dir, "ablation_summary.json")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {output_path}")


if __name__ == "__main__":
    main()
