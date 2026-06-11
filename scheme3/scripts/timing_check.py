"""
timing_check.py
===============
单次运行时延验证脚本：使用随机合成数据对方案三的各模块单独计时，
不需要真实的模型或数据集，纯数值模拟，快速验证算法实现开销。

用法：
    python scripts/timing_check.py \
        --config configs/scheme3.yaml \
        --n_queries 100 \
        --n_candidates 200 \
        --dim 1024

输出：
  - 控制台打印各组件平均时延（含 std）
  - results/timing/timing_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.demand_distribution import DemandDistribution
from src.selector import Selector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("timing_check")


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def l2_normalize(x: np.ndarray) -> np.ndarray:
    """逐行 L2 归一化。"""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def make_random_embeddings(n: int, d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal((n, d)).astype(np.float32))


def timeit_fn(fn, n_repeat: int = 1) -> float:
    """执行 fn() n_repeat 次，返回平均时延（毫秒）。"""
    t0 = time.perf_counter()
    for _ in range(n_repeat):
        fn()
    return (time.perf_counter() - t0) / n_repeat * 1000


# ─────────────────────────────────────────────────────────────────────────────
# 各模块时延测试
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_demand_distribution(
    demand_dist: DemandDistribution,
    n_candidates: int,
    n_subqueries: int,
    dim: int,
    n_queries: int,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    times = []
    for i in range(n_queries):
        cand_embs   = l2_normalize(rng.standard_normal((n_candidates, dim)).astype(np.float32))
        sq_embs     = l2_normalize(rng.standard_normal((n_subqueries, dim)).astype(np.float32))
        ret_scores  = rng.standard_normal(n_candidates).astype(np.float32)

        t0 = time.perf_counter()
        demand_dist.build(
            candidate_embeddings=cand_embs,
            retrieval_scores=ret_scores,
            subquery_embeddings=sq_embs,
        )
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    return {"mean_ms": float(arr.mean()), "std_ms": float(arr.std()), "min_ms": float(arr.min()), "max_ms": float(arr.max())}


def benchmark_selector(
    selector: Selector,
    n_candidates: int,
    dim: int,
    n_queries: int,
    n_subqueries: int = 10,
    seed: int = 1,
) -> Dict[str, float]:
    from src.demand_distribution import DemandDistribution
    dd = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})
    rng = np.random.default_rng(seed)
    times = []

    for i in range(n_queries):
        cand_embs  = l2_normalize(rng.standard_normal((n_candidates, dim)).astype(np.float32))
        sq_embs    = l2_normalize(rng.standard_normal((n_subqueries, dim)).astype(np.float32))
        ret_scores = rng.standard_normal(n_candidates).astype(np.float32)
        q_emb      = l2_normalize(rng.standard_normal((1, dim)).astype(np.float32))[0]
        cand_texts = [f"chunk_{j}" for j in range(n_candidates)]

        dist = dd.build(cand_embs, ret_scores, sq_embs)

        t0 = time.perf_counter()
        selector.select(
            candidate_texts=cand_texts,
            candidate_embeddings=cand_embs,
            query_embedding=q_emb,
            demand_dist=dist,
        )
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    return {"mean_ms": float(arr.mean()), "std_ms": float(arr.std()), "min_ms": float(arr.min()), "max_ms": float(arr.max())}


def benchmark_full_pipeline_no_model(
    demand_dist: DemandDistribution,
    selector: Selector,
    n_candidates: int,
    dim: int,
    n_queries: int,
    n_subqueries: int = 10,
    fake_retrieval_ms: float = 80.0,
    fake_subquery_ms: float = 200.0,
    fake_generator_ms: float = 350.0,
    seed: int = 2,
) -> Dict[str, float]:
    """
    模拟完整流水线时延（retrieval / subquery / generator 用合理默认值模拟，
    demand_dist 和 selector 实际运行）。
    """
    rng = np.random.default_rng(seed)
    totals = []

    for _ in range(n_queries):
        t_retrieval = fake_retrieval_ms + rng.standard_normal() * 5
        t_subquery  = fake_subquery_ms  + rng.standard_normal() * 10

        cand_embs  = l2_normalize(rng.standard_normal((n_candidates, dim)).astype(np.float32))
        sq_embs    = l2_normalize(rng.standard_normal((n_subqueries, dim)).astype(np.float32))
        ret_scores = rng.standard_normal(n_candidates).astype(np.float32)
        q_emb      = l2_normalize(rng.standard_normal((1, dim)).astype(np.float32))[0]
        cand_texts = [f"chunk_{j}" for j in range(n_candidates)]

        t0 = time.perf_counter()
        dist = demand_dist.build(cand_embs, ret_scores, sq_embs)
        t_dd = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        selector.select(cand_texts, cand_embs, q_emb, dist)
        t_sel = (time.perf_counter() - t0) * 1000

        t_generator = fake_generator_ms + rng.standard_normal() * 15

        total = max(t_retrieval, 0) + max(t_subquery, 0) + t_dd + t_sel + max(t_generator, 0)
        totals.append(total)

    arr = np.array(totals)
    return {"mean_ms": float(arr.mean()), "std_ms": float(arr.std()), "min_ms": float(arr.min()), "max_ms": float(arr.max())}


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Timing check for Scheme 3 components")
    parser.add_argument("--config",      required=True)
    parser.add_argument("--n_queries",   type=int, default=100, help="测试 query 数量")
    parser.add_argument("--n_candidates",type=int, default=200, help="候选块数量 K")
    parser.add_argument("--n_subqueries",type=int, default=10,  help="子查询数量 m")
    parser.add_argument("--dim",         type=int, default=1024, help="嵌入维度 d")
    parser.add_argument("--output_dir",  default="results/timing", help="输出目录")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    demand_dist = DemandDistribution(config["demand_distribution"])
    selector    = Selector(config["selector"])

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict = {
        "config": {
            "n_queries":    args.n_queries,
            "n_candidates": args.n_candidates,
            "n_subqueries": args.n_subqueries,
            "dim":          args.dim,
        }
    }

    logger.info("=" * 60)
    logger.info(f"时延测试参数: K={args.n_candidates}, m={args.n_subqueries}, d={args.dim}, n={args.n_queries}")
    logger.info("=" * 60)

    # ── 1. DemandDistribution ────────────────────────────────────────────────
    logger.info("测试 DemandDistribution ...")
    dd_stats = benchmark_demand_distribution(
        demand_dist, args.n_candidates, args.n_subqueries, args.dim, args.n_queries
    )
    report["demand_distribution"] = dd_stats
    logger.info(f"  DemandDist:  {dd_stats['mean_ms']:.2f} ± {dd_stats['std_ms']:.2f} ms")

    # ── 2. Selector ──────────────────────────────────────────────────────────
    logger.info("测试 Selector ...")
    sel_stats = benchmark_selector(
        selector, args.n_candidates, args.dim, args.n_queries, args.n_subqueries
    )
    report["selector"] = sel_stats
    logger.info(f"  Selector:    {sel_stats['mean_ms']:.2f} ± {sel_stats['std_ms']:.2f} ms")

    # ── 3. 模拟全流水线 ───────────────────────────────────────────────────────
    logger.info("模拟完整流水线（retrieval/subquery/generator 使用默认估计值）...")
    full_stats = benchmark_full_pipeline_no_model(
        demand_dist, selector,
        args.n_candidates, args.dim, args.n_queries, args.n_subqueries,
    )
    report["full_pipeline_simulated"] = full_stats
    logger.info(f"  Full (sim):  {full_stats['mean_ms']:.2f} ± {full_stats['std_ms']:.2f} ms")

    # ── 报告输出 ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("时延报告摘要（平均 ms）：")
    logger.info(f"  需求分布构建:  {report['demand_distribution']['mean_ms']:8.2f} ms")
    logger.info(f"  贪心选择器:    {report['selector']['mean_ms']:8.2f} ms")
    logger.info(f"  完整流水线*:   {report['full_pipeline_simulated']['mean_ms']:8.2f} ms")
    logger.info("  (* retrieval/subquery/generator 为估计值)")
    logger.info("=" * 60)

    report_path = output_dir / "timing_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"报告已写入: {report_path}")


if __name__ == "__main__":
    main()
