"""
run_scheme3.py
==============
方案三完整流水线：
  retrieval → subquery_gen → subquery_validator → demand_distribution → selector → generator → evaluate

用法：
    python scripts/run_scheme3.py \
        --config configs/scheme3.yaml \
        --dataset nq \
        --output results/scheme3_nq.jsonl

每条样本写一行 JSON 到 output，格式见 ResultRecord。
最终聚合指标写到 <output>.metrics.json。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# ── 把项目根加入 sys.path ───────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import Retriever
from src.subquery_generator import SubqueryGenerator
from src.subquery_validator import SubqueryValidator
from src.demand_distribution import DemandDistribution
from src.selector import Selector
from src.generator import Generator
from src.evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("run_scheme3")


# ─────────────────────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(dataset_path: str) -> List[Dict]:
    """
    加载 JSONL 格式数据集。

    每行格式：
        {"question": "...", "gold_answers": ["...", ...], "id": "..."}

    Returns:
        样本列表
    """
    samples = []
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")

    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "question" not in obj:
                    logger.warning(f"第 {lineno} 行缺少 'question' 字段，跳过")
                    continue
                if "gold_answers" not in obj:
                    obj["gold_answers"] = []
                if "id" not in obj:
                    obj["id"] = str(lineno)
                samples.append(obj)
            except json.JSONDecodeError as e:
                logger.warning(f"第 {lineno} 行 JSON 解析失败 ({e})，跳过")
    logger.info(f"加载数据集完成，共 {len(samples)} 条样本：{dataset_path}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 单条样本推理
# ─────────────────────────────────────────────────────────────────────────────

def run_single(
    sample: Dict,
    retriever: Retriever,
    subquery_gen: SubqueryGenerator,
    validator: Optional[SubqueryValidator],
    demand_dist: DemandDistribution,
    selector: Selector,
    generator: Generator,
) -> Dict:
    """
    对单条样本完整运行方案三流水线，返回结果字典（含逐步计时）。

    流水线：
        retrieve → subquery_gen → [subquery_validator] → demand_dist → selector → generator
    """
    question = sample["question"]
    gold_answers = sample.get("gold_answers", [])

    timings: Dict[str, float] = {}

    # Step 1: Retrieval
    t0 = time.perf_counter()
    retrieval_result = retriever.retrieve(question)
    timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

    # Step 2: Subquery Generation
    t0 = time.perf_counter()
    subquery_result = subquery_gen.generate(question)
    timings["subquery_ms"] = (time.perf_counter() - t0) * 1000

    # Step 3: Subquery Validation（反向验证，可选）
    quality_weights = None
    validation_info: Dict = {}
    if validator is not None:
        t0 = time.perf_counter()
        val_result = validator.validate(
            subquery_embeddings=subquery_result.embeddings,
            candidate_faiss_indices=retrieval_result.faiss_indices,
        )
        timings["validator_ms"] = (time.perf_counter() - t0) * 1000
        quality_weights = val_result.quality_scores
        validation_info = {
            "overlap_scores":   val_result.overlap_scores.tolist(),
            "novelty_scores":   val_result.novelty_scores.tolist(),
            "quality_scores":   val_result.quality_scores.tolist(),
            "dropped_indices":  val_result.dropped_indices,
        }

    # Step 4: Demand Distribution
    t0 = time.perf_counter()
    dist_result = demand_dist.build(
        candidate_embeddings=retrieval_result.embeddings,
        retrieval_scores=retrieval_result.scores,
        subquery_embeddings=subquery_result.embeddings,
        quality_weights=quality_weights,
    )
    timings["demand_dist_ms"] = (time.perf_counter() - t0) * 1000

    # Step 5: Greedy Selection
    t0 = time.perf_counter()
    selection_result = selector.select(
        candidate_texts=retrieval_result.candidates,
        candidate_embeddings=retrieval_result.embeddings,
        query_embedding=retrieval_result.query_embedding,
        demand_dist=dist_result,
    )
    timings["selector_ms"] = (time.perf_counter() - t0) * 1000

    # Step 6: Generation
    context = "\n\n".join(selection_result.selected_texts)
    t0 = time.perf_counter()
    predicted_answer = generator.generate(question=question, context=context)
    timings["generator_ms"] = (time.perf_counter() - t0) * 1000

    timings["total_ms"] = sum(timings.values())

    return {
        "id":               sample["id"],
        "question":         question,
        "gold_answers":     gold_answers,
        "predicted_answer": predicted_answer,
        "selected_chunks":  selection_result.selected_texts,
        "selected_indices": selection_result.selected_indices,
        "mu_scores":        selection_result.mu_scores,
        "subqueries":       subquery_result.subqueries,
        "dedup_triggered":  subquery_result.dedup_triggered,
        "validation":       validation_info,
        "timings":          timings,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run Scheme 3 RAG pipeline")
    parser.add_argument("--config",  required=True, help="YAML 配置文件路径")
    parser.add_argument("--dataset", required=True, help="数据集名称（nq / trivia / fever）或完整路径")
    parser.add_argument("--output",  required=True, help="输出 JSONL 文件路径")
    parser.add_argument("--max_samples", type=int, default=None, help="最多处理样本数（调试用）")
    parser.add_argument("--resume",  action="store_true", help="从已有输出文件断点续跑")
    args = parser.parse_args()

    # ── 加载配置 ────────────────────────────────────────────────────────────
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info(f"配置加载完成: {args.config}")

    # ── 解析数据集路径 ───────────────────────────────────────────────────────
    data_cfg = config.get("data", {})
    dataset_name = args.dataset
    if os.path.exists(dataset_name):
        dataset_path = dataset_name
    else:
        # 用 config 中的路径模板
        dataset_dir  = data_cfg.get("dataset_dir", "data/datasets")
        dataset_path = os.path.join(
            PROJECT_ROOT, dataset_dir, f"{dataset_name}.jsonl"
        )

    samples = load_dataset(dataset_path)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
        logger.info(f"调试模式：仅处理前 {args.max_samples} 条")

    # ── 断点续跑：跳过已完成的 id ─────────────────────────────────────────
    done_ids: set = set()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
        logger.info(f"断点续跑：已完成 {len(done_ids)} 条")

    pending = [s for s in samples if s["id"] not in done_ids]
    logger.info(f"待处理样本数: {len(pending)}")

    # ── 初始化各模块 ─────────────────────────────────────────────────────────
    logger.info("初始化 Retriever ...")
    retriever = Retriever(config["retriever"])

    logger.info("初始化 SubqueryGenerator ...")
    subquery_gen = SubqueryGenerator(config["subquery"], retriever)

    # 子查询反向验证器（有 subquery_validator 配置时启用）
    validator: Optional[SubqueryValidator] = None
    if "subquery_validator" in config:
        logger.info("初始化 SubqueryValidator ...")
        validator = SubqueryValidator(config["subquery_validator"], retriever)
    else:
        logger.info("SubqueryValidator 未配置，跳过反向验证步骤。")

    logger.info("初始化 DemandDistribution ...")
    demand_dist = DemandDistribution(config["demand_distribution"])

    logger.info("初始化 Selector ...")
    selector = Selector(config["selector"])

    logger.info("初始化 Generator ...")
    generator = Generator(config["generator"])

    # ── 推理循环 ──────────────────────────────────────────────────────────────
    all_results: List[Dict] = []
    write_mode = "a" if args.resume else "w"

    with open(output_path, write_mode, encoding="utf-8") as out_f:
        for i, sample in enumerate(pending):
            try:
                result = run_single(
                    sample, retriever, subquery_gen,
                    validator, demand_dist, selector, generator,
                )
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()
                all_results.append(result)

                if (i + 1) % 10 == 0 or (i + 1) == len(pending):
                    logger.info(
                        f"进度: {i+1}/{len(pending)} | "
                        f"avg total_ms={sum(r['timings']['total_ms'] for r in all_results) / len(all_results):.1f}"
                    )
            except Exception as e:
                logger.error(f"样本 {sample.get('id', i)} 推理失败: {e}", exc_info=True)
                # 写入失败记录，保持行数对齐
                error_record = {
                    "id": sample.get("id", str(i)),
                    "question": sample.get("question", ""),
                    "gold_answers": sample.get("gold_answers", []),
                    "predicted_answer": "",
                    "error": str(e),
                }
                out_f.write(json.dumps(error_record, ensure_ascii=False) + "\n")
                out_f.flush()

    # ── 聚合读取全部结果（含已跑完的）────────────────────────────────────────
    all_results_full: List[Dict] = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    all_results_full.append(json.loads(line))
                except Exception:
                    pass

    # ── 评估 ─────────────────────────────────────────────────────────────────
    evaluator = Evaluator(config["evaluation"])
    valid_results = [r for r in all_results_full if "error" not in r and r.get("predicted_answer")]
    metrics = evaluator.evaluate(valid_results)

    # 计算平均时延
    timing_keys = ["retrieval_ms", "subquery_ms", "validator_ms", "demand_dist_ms", "selector_ms", "generator_ms", "total_ms"]
    avg_timings: Dict[str, float] = {}
    timed_results = [r for r in all_results_full if "timings" in r]
    if timed_results:
        for k in timing_keys:
            vals = [r["timings"].get(k, 0.0) for r in timed_results]
            avg_timings[f"avg_{k}"] = sum(vals) / len(vals)

    metrics.update(avg_timings)
    metrics["dataset"] = dataset_name
    metrics["n_total"] = len(all_results_full)
    metrics["n_valid"] = len(valid_results)

    metrics_path = str(output_path) + ".metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info(f"评估完成 | EM={metrics['em']:.4f} | F1={metrics['f1']:.4f}")
    logger.info(f"95% CI  | EM ± {metrics['em_ci']:.4f} | F1 ± {metrics['f1_ci']:.4f}")
    if avg_timings:
        logger.info(f"平均总时延: {avg_timings.get('avg_total_ms', 0):.1f} ms/query")
    logger.info(f"指标已写入: {metrics_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
