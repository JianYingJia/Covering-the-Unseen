"""
significance_test.py
====================
配对 Bootstrap 显著性检验：对比两个结果文件（方案三 vs 基线）在 EM/F1
上的差异是否统计显著。

用法：
    python scripts/significance_test.py \
        --file_a results/scheme3_nq.jsonl \
        --file_b results/baselines_nq.jsonl \
        --method_b mmr \
        --metric em \
        --n_bootstrap 10000 \
        --alpha 0.05

输出：
  - p 值（双侧）、观测差异、95% CI
  - 结果写到 results/significance/report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("significance_test")


# ─────────────────────────────────────────────────────────────────────────────
# 文本归一化（与 Evaluator 保持一致）
# ─────────────────────────────────────────────────────────────────────────────

import re
import string
from collections import Counter


def normalize(text: str) -> str:
    text = text.lower()
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    common = sum((pred_counter & gold_counter).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall    = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_score(pred: str, golds: List[str], metric: str) -> float:
    if not golds:
        return 0.0
    if metric == "em":
        return max(exact_match(pred, g) for g in golds)
    else:
        return max(token_f1(pred, g) for g in golds)


# ─────────────────────────────────────────────────────────────────────────────
# 加载结果文件
# ─────────────────────────────────────────────────────────────────────────────

def load_results(path: str) -> Dict[str, Dict]:
    """加载 JSONL 结果文件，以 id 为键。"""
    records: Dict[str, Dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    records[obj["id"]] = obj
                except Exception:
                    pass
    logger.info(f"加载 {len(records)} 条: {path}")
    return records


def extract_scores(
    records_a: Dict[str, Dict],
    records_b: Dict[str, Dict],
    method_b: Optional[str],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    对两个文件的共同 id，提取对应的 per-sample 分数。

    Args:
        records_a:  文件 A（方案三），predicted_answer 字段
        records_b:  文件 B（基线），字段名为 {method_b}_answer 或 predicted_answer
        method_b:   基线方法名；None 时使用 predicted_answer
        metric:     "em" 或 "f1"

    Returns:
        scores_a, scores_b: shape (N,)
        common_ids: list
    """
    common_ids = sorted(set(records_a.keys()) & set(records_b.keys()))
    logger.info(f"共同样本数: {len(common_ids)}")

    scores_a, scores_b = [], []
    answer_key_b = f"{method_b}_answer" if method_b else "predicted_answer"

    for qid in common_ids:
        ra = records_a[qid]
        rb = records_b[qid]
        golds = ra.get("gold_answers", [])

        pred_a = ra.get("predicted_answer", "")
        pred_b = rb.get(answer_key_b, "")

        scores_a.append(best_score(pred_a, golds, metric))
        scores_b.append(best_score(pred_b, golds, metric))

    return np.array(scores_a), np.array(scores_b), common_ids


# ─────────────────────────────────────────────────────────────────────────────
# 配对 Bootstrap 显著性检验
# ─────────────────────────────────────────────────────────────────────────────

def paired_bootstrap_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict:
    """
    配对 Bootstrap 显著性检验（双侧）。

    原假设 H0: mean(A) - mean(B) = 0
    p 值 = 2 × min(P(delta* > 2*obs_delta), P(delta* < 2*obs_delta - 2*obs_delta))

    实现：重抽样差值序列，检验 obs_delta 在 null distribution 下的显著性。

    Returns:
        dict with: obs_delta, p_value, ci_lo, ci_hi, significant
    """
    rng = np.random.default_rng(seed)
    N = len(scores_a)
    assert N == len(scores_b), "scores 长度不一致"

    obs_delta = float(scores_a.mean() - scores_b.mean())

    # Bootstrap：每次随机抽 N 个索引（有放回），计算差值均值
    boot_deltas = np.empty(n_bootstrap)
    diff = scores_a - scores_b
    for i in range(n_bootstrap):
        sample = rng.choice(diff, size=N, replace=True)
        boot_deltas[i] = sample.mean()

    # 95% CI of obs_delta（基于 bootstrap）
    ci_lo = float(np.percentile(boot_deltas, 100 * alpha / 2))
    ci_hi = float(np.percentile(boot_deltas, 100 * (1 - alpha / 2)))

    # p 值（双侧）：null distribution 为 boot_deltas - obs_delta（中心化）
    null_dist = boot_deltas - boot_deltas.mean()
    p_value = float(np.mean(np.abs(null_dist) >= np.abs(obs_delta)))

    return {
        "obs_delta":     obs_delta,
        "mean_a":        float(scores_a.mean()),
        "mean_b":        float(scores_b.mean()),
        "ci_lo":         ci_lo,
        "ci_hi":         ci_hi,
        "p_value":       p_value,
        "alpha":         alpha,
        "significant":   bool(p_value < alpha),
        "n_bootstrap":   n_bootstrap,
        "n_samples":     N,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap significance test")
    parser.add_argument("--file_a",      required=True, help="方案三输出 JSONL（predicted_answer）")
    parser.add_argument("--file_b",      required=True, help="基线输出 JSONL")
    parser.add_argument("--method_b",    default=None,  help="file_b 中的方法名（如 mmr / dpp / cosine）；None=predicted_answer")
    parser.add_argument("--metric",      default="em",  choices=["em", "f1"])
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--alpha",       type=float, default=0.05, help="显著性水平")
    parser.add_argument("--output_dir",  default="results/significance")
    args = parser.parse_args()

    records_a = load_results(args.file_a)
    records_b = load_results(args.file_b)

    scores_a, scores_b, common_ids = extract_scores(
        records_a, records_b, args.method_b, args.metric
    )

    if len(common_ids) == 0:
        logger.error("没有共同样本，无法进行检验。请确认两个文件的 id 字段一致。")
        sys.exit(1)

    logger.info(f"方案三平均 {args.metric.upper()}: {scores_a.mean():.4f}")
    logger.info(f"基线平均   {args.metric.upper()}: {scores_b.mean():.4f}")
    logger.info(f"运行 Bootstrap (n={args.n_bootstrap}) ...")

    result = paired_bootstrap_test(
        scores_a, scores_b,
        n_bootstrap=args.n_bootstrap,
        alpha=args.alpha,
    )

    method_b_label = args.method_b or "baseline"

    logger.info("=" * 60)
    logger.info(f"指标: {args.metric.upper()}")
    logger.info(f"方案三均值:   {result['mean_a']:.4f}")
    logger.info(f"{method_b_label} 均值: {result['mean_b']:.4f}")
    logger.info(f"观测差异:     {result['obs_delta']:+.4f}")
    logger.info(f"95% CI:       [{result['ci_lo']:.4f}, {result['ci_hi']:.4f}]")
    logger.info(f"p 值 (双侧):  {result['p_value']:.4f}")
    logger.info(f"显著 (α={args.alpha}): {'✓ YES' if result['significant'] else '✗ NO'}")
    logger.info("=" * 60)

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "file_a":       args.file_a,
        "file_b":       args.file_b,
        "method_b":     method_b_label,
        "metric":       args.metric,
        **result,
    }

    import time as _time
    report_name = f"sig_{args.metric}_{method_b_label}_{int(_time.time())}.json"
    report_path = output_dir / report_name
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"检验报告写入: {report_path}")


if __name__ == "__main__":
    main()
