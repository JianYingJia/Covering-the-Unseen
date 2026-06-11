"""
run_baselines.py
================
基线对比脚本，包含原有基线与新增基线：

原有基线：
  cosine        : 直接 Top-k 余弦相似度
  mmr           : 最大边缘相关度
  dpp           : 行列式点过程（贪心近似）

新增基线（验证 OT 必要性 & 外部方法对比）：
  subq_maxcos   : 子查询 + Max-Cos 选块（证明 OT 必要性）
  subq_avgcos   : 子查询 + 质量加权 Avg-Cos 选块（= 仅用似然 L_i 排序）
  hyde          : HyDE（假设文档嵌入检索 + Cosine Top-k）
  multi_query   : MultiQueryRetriever（子查询扩展候选池 + Cosine Top-k）
  cross_encoder : BGE-Reranker-v2-m3 交叉编码器重排序

用法示例：
    # 原有三基线
    python scripts/run_baselines.py --config configs/scheme3.yaml \
        --dataset nq --output results/baseline_nq.jsonl \
        --methods cosine mmr dpp

    # OT 必要性消融（最关键）
    python scripts/run_baselines.py --config configs/scheme3.yaml \
        --dataset nq --output results/subq_ablation_nq.jsonl \
        --methods subq_maxcos subq_avgcos

    # 外部方法对比
    python scripts/run_baselines.py --config configs/scheme3.yaml \
        --dataset nq --output results/external_nq.jsonl \
        --methods hyde multi_query cross_encoder
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import Retriever
from src.generator import Generator
from src.evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("run_baselines")

ALL_METHODS = [
    "cosine", "mmr", "dpp",
    "subq_maxcos", "subq_avgcos",
    "hyde", "multi_query", "cross_encoder",
]

# ─────────────────────────────────────────────────────────────────────────────
# 原有基线选择器
# ─────────────────────────────────────────────────────────────────────────────

def select_cosine(
    candidate_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    budget: int,
) -> List[int]:
    """Top-k 余弦相似度选择。"""
    cos_scores = candidate_embeddings @ query_embedding
    return np.argsort(-cos_scores)[:budget].tolist()


def select_mmr(
    candidate_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    budget: int,
    lam: float = 0.5,
) -> List[int]:
    """MMR 贪心选择。score = λ·cos(c,Q) - (1-λ)·max_{s∈S}cos(c,s)"""
    K = len(candidate_embeddings)
    cos_to_query = candidate_embeddings @ query_embedding
    cos_matrix   = candidate_embeddings @ candidate_embeddings.T
    selected: List[int] = []
    remaining = list(range(K))
    for _ in range(min(budget, K)):
        if not selected:
            best = remaining[int(np.argmax(cos_to_query[remaining]))]
        else:
            scores = np.full(K, -np.inf)
            for idx in remaining:
                redundancy = cos_matrix[idx, selected].max()
                scores[idx] = lam * cos_to_query[idx] - (1 - lam) * redundancy
            best = int(np.argmax(scores))
        selected.append(best)
        remaining.remove(best)
    return selected


def select_dpp(
    candidate_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    budget: int,
    quality_weight: float = 1.0,
) -> List[int]:
    """DPP 贪心近似选择（Schur 补行列式增量）。"""
    K = len(candidate_embeddings)
    cos_to_query = candidate_embeddings @ query_embedding
    quality      = np.exp(quality_weight * cos_to_query)
    cos_matrix   = np.clip(candidate_embeddings @ candidate_embeddings.T, -1.0, 1.0)
    L = quality[:, None] * quality[None, :] * cos_matrix
    selected: List[int] = []
    remaining = list(range(K))
    for _ in range(min(budget, K)):
        if not selected:
            dets = np.array([L[i, i] for i in remaining])
            best_local = int(np.argmax(dets))
        else:
            S = np.array(selected)
            L_SS_inv = np.linalg.pinv(L[np.ix_(S, S)])
            schur = np.array([
                L[i, i] - L[i, S] @ L_SS_inv @ L[S, i]
                for i in remaining
            ])
            best_local = int(np.argmax(schur))
        best = remaining[best_local]
        selected.append(best)
        remaining.remove(best)
    return selected


# ─────────────────────────────────────────────────────────────────────────────
# 新基线一：SubQ-MaxCos（子查询 + Max-Cos，无 OT）
# ─────────────────────────────────────────────────────────────────────────────

def select_subq_maxcos(
    candidate_embeddings: np.ndarray,   # (K, d)
    subquery_embeddings: np.ndarray,    # (m, d)
    budget: int,
) -> List[int]:
    """
    每个候选块的得分 = 与任意子查询的最大余弦相似度。
    直接 Top-k，不用 OT。验证"有子查询但无 OT"的效果。
    """
    cos_matrix = candidate_embeddings @ subquery_embeddings.T  # (K, m)
    scores = cos_matrix.max(axis=1)                            # (K,)
    return np.argsort(-scores)[:budget].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# 新基线二：SubQ-AvgCos（子查询 + 质量加权 Avg-Cos，无 OT）
# ─────────────────────────────────────────────────────────────────────────────

def select_subq_avgcos(
    candidate_embeddings: np.ndarray,   # (K, d)
    subquery_embeddings: np.ndarray,    # (m, d)
    quality_weights: np.ndarray,        # (m,)，RV 质量权重，sum=1
    budget: int,
) -> List[int]:
    """
    每个候选块的得分 = 质量加权平均余弦相似度（= 需求分布中的似然 L_i）。
    直接 Top-k，不用 OT。验证"仅用似然排序 vs OT 选择"的差距。
    """
    cos_matrix = np.clip(candidate_embeddings @ subquery_embeddings.T, 0.0, 1.0)  # (K, m)
    scores = cos_matrix @ quality_weights                                           # (K,)
    return np.argsort(-scores)[:budget].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# 新基线三：HyDE（假设文档嵌入检索 + Cosine Top-k）
# ─────────────────────────────────────────────────────────────────────────────

HYDE_PROMPT_TEMPLATE = (
    "请为下面的问题写一段简短、信息丰富的答案段落（约 2-3 句话），"
    "直接给出内容，不要重复问题本身。

问题：{question}"
)


def run_hyde(
    question: str,
    retriever: Retriever,
    generator: Generator,
    budget: int,
    topk: int = 200,
) -> Tuple[List[int], List[str], float]:
    """
    HyDE 流程：
      1. LLM 生成假设答案文档
      2. 用假设文档嵌入检索 Top-K
      3. 对检索结果做 Cosine Top-k（按假设文档余弦排序）

    Returns: (selected_local_indices, selected_texts, hyde_ms)
    """
    t0 = time.perf_counter()

    # Step 1：生成假设文档
    hyde_prompt = HYDE_PROMPT_TEMPLATE.format(question=question)
    hypothetical_doc = generator.generate(question=hyde_prompt, context="")

    # Step 2：编码假设文档
    hyde_emb = retriever.encode([hypothetical_doc])[0]  # (d,)

    # Step 3：用假设文档嵌入检索
    scores_2d, indices_2d = retriever.search_by_embedding(
        hyde_emb[np.newaxis, :], topk
    )
    raw_indices = indices_2d[0]
    valid_mask  = raw_indices >= 0
    faiss_indices = raw_indices[valid_mask]

    if len(faiss_indices) == 0:
        return [], [], (time.perf_counter() - t0) * 1000

    candidates = [retriever.corpus_texts[i] for i in faiss_indices]
    embeddings = retriever._encode_from_index(faiss_indices)  # (K', d)

    # Step 4：对检索结果 Cosine Top-k（用假设文档嵌入排序）
    cos_scores  = embeddings @ hyde_emb
    ranked_local = np.argsort(-cos_scores)[:budget].tolist()
    selected_texts = [candidates[i] for i in ranked_local]

    hyde_ms = (time.perf_counter() - t0) * 1000
    return ranked_local, selected_texts, hyde_ms


# ─────────────────────────────────────────────────────────────────────────────
# 新基线四：MultiQueryRetriever（扩展候选池 + Cosine Top-k）
# ─────────────────────────────────────────────────────────────────────────────

def run_multi_query(
    retriever: Retriever,
    subquery_embeddings: np.ndarray,    # (m, d)
    query_embedding: np.ndarray,        # (d,)
    original_candidates: List[str],
    original_faiss_indices: np.ndarray, # (K,)
    budget: int,
    topk_per_subq: int = 20,
) -> Tuple[List[int], List[str], int]:
    """
    MultiQueryRetriever：
      1. 每个子查询独立检索 topk_per_subq 个结果
      2. 合并去重，扩展原始候选池
      3. 对扩展后的候选池做 Cosine Top-k

    Returns: (selected_local_indices, selected_texts, n_expanded)
    """
    original_set = set(original_faiss_indices.tolist())

    # 子查询批量检索
    _, indices_2d = retriever.search_by_embedding(subquery_embeddings, topk_per_subq)

    # 收集新块（不在原始候选集中的）
    new_faiss_indices = []
    seen = set(original_set)
    for row in indices_2d:
        for idx in row:
            if idx >= 0 and int(idx) not in seen:
                new_faiss_indices.append(int(idx))
                seen.add(int(idx))

    if new_faiss_indices:
        new_faiss_arr = np.array(new_faiss_indices)
        new_texts  = [retriever.corpus_texts[i] for i in new_faiss_arr]
        new_embs   = retriever._encode_from_index(new_faiss_arr)
        orig_embs  = retriever._encode_from_index(original_faiss_indices)

        all_texts = list(original_candidates) + new_texts
        all_embs  = np.vstack([orig_embs, new_embs])
    else:
        all_texts = list(original_candidates)
        all_embs  = retriever._encode_from_index(original_faiss_indices)

    # Cosine Top-k from expanded pool
    cos_scores   = all_embs @ query_embedding
    ranked_local = np.argsort(-cos_scores)[:budget].tolist()
    selected_texts = [all_texts[i] for i in ranked_local]

    return ranked_local, selected_texts, len(new_faiss_indices)


# ─────────────────────────────────────────────────────────────────────────────
# 新基线五：CrossEncoder（BGE-Reranker-v2-m3）
# ─────────────────────────────────────────────────────────────────────────────

class CrossEncoderSelector:
    """
    基于 BAAI/bge-reranker-v2-m3 的交叉编码器重排序器。

    对每个 (query, candidate) 对打分，选出得分最高的 budget 个候选块。
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device    = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch     = torch
        logger.info(f"[CrossEncoder] 加载模型 {model_name} 到 {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()
        logger.info("[CrossEncoder] 模型加载完成。")

    def select(
        self,
        question: str,
        candidates: List[str],
        budget: int,
        batch_size: int = 32,
    ) -> List[int]:
        """
        对所有候选块打分，返回得分最高的 budget 个的本地索引列表。
        """
        torch = self.torch
        scores: List[float] = []

        for i in range(0, len(candidates), batch_size):
            batch_cands = candidates[i : i + batch_size]
            pairs = [[question, c] for c in batch_cands]
            encoded = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits.squeeze(-1)
                batch_scores = logits.cpu().float().numpy()
            scores.extend(batch_scores.tolist())

        scores_arr = np.array(scores)
        ranked = np.argsort(-scores_arr)[:budget].tolist()
        return ranked


# ─────────────────────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(dataset_path: str) -> List[Dict]:
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "question" not in obj:
                    continue
                obj.setdefault("gold_answers", [])
                obj.setdefault("id", str(lineno))
                samples.append(obj)
            except json.JSONDecodeError:
                pass
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run baseline RAG methods")
    parser.add_argument("--config",      required=True)
    parser.add_argument("--dataset",     required=True)
    parser.add_argument("--output",      required=True)
    parser.add_argument("--methods",     nargs="+", default=["cosine", "mmr", "dpp"],
                        choices=ALL_METHODS)
    parser.add_argument("--mmr_lambda",  type=float, default=0.5)
    parser.add_argument("--max_samples", type=int,   default=None)
    parser.add_argument("--cross_encoder_model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--topk_per_subq", type=int, default=20,
                        help="MultiQueryRetriever 每个子查询的检索数")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    budget = config["selector"]["budget"]

    dataset_name = args.dataset
    if os.path.exists(dataset_name):
        dataset_path = dataset_name
    else:
        dataset_dir  = config.get("data", {}).get("dataset_dir", "data/datasets")
        dataset_path = str(PROJECT_ROOT / dataset_dir / f"{dataset_name}.jsonl")

    samples = load_dataset(dataset_path)
    if args.max_samples:
        samples = samples[: args.max_samples]
    logger.info(f"样本数: {len(samples)} | 方法: {args.methods} | budget={budget}")

    # ── 初始化公共模块 ──────────────────────────────────────────────────────
    logger.info("初始化 Retriever ...")
    retriever = Retriever(config["retriever"])

    logger.info("初始化 Generator ...")
    generator = Generator(config["generator"])

    # ── 按需初始化额外模块 ───────────────────────────────────────────────────
    needs_subq = any(m in args.methods for m in ["subq_maxcos", "subq_avgcos", "multi_query"])
    subq_gen = None
    validator = None
    if needs_subq:
        from src.subquery_generator import SubqueryGenerator
        from src.subquery_validator import SubqueryValidator
        logger.info("初始化 SubqueryGenerator ...")
        subq_gen = SubqueryGenerator(config["subquery"], retriever)
        if "subquery_validator" in config:
            logger.info("初始化 SubqueryValidator ...")
            validator = SubqueryValidator(config["subquery_validator"], retriever)

    cross_encoder = None
    if "cross_encoder" in args.methods:
        cross_encoder = CrossEncoderSelector(args.cross_encoder_model)

    # ── 输出文件 ─────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict] = []

    with open(output_path, "w", encoding="utf-8") as out_f:
        for i, sample in enumerate(samples):
            question = sample["question"]
            gold     = sample.get("gold_answers", [])
            record: Dict = {
                "id": sample["id"],
                "question": question,
                "gold_answers": gold,
            }

            try:
                # ── 公共检索（所有方法共享 Top-200 结果）─────────────────────
                t0 = time.perf_counter()
                ret = retriever.retrieve(question)
                retrieval_ms = (time.perf_counter() - t0) * 1000

                # ── 子查询生成（需要时）──────────────────────────────────────
                subq_result   = None
                quality_weights = None
                if needs_subq and subq_gen is not None:
                    t0 = time.perf_counter()
                    subq_result = subq_gen.generate(question)
                    subq_ms = (time.perf_counter() - t0) * 1000
                    if validator is not None:
                        val_result = validator.validate(
                            subq_result.embeddings, ret.faiss_indices
                        )
                        quality_weights = val_result.quality_scores
                    else:
                        # 均匀权重
                        m = subq_result.embeddings.shape[0]
                        quality_weights = np.full(m, 1.0 / m, dtype=np.float32)

                # ── 逐方法选块 + 生成 ────────────────────────────────────────
                for method in args.methods:
                    t0 = time.perf_counter()

                    if method == "cosine":
                        indices = select_cosine(ret.embeddings, ret.query_embedding, budget)
                        texts   = [ret.candidates[idx] for idx in indices]

                    elif method == "mmr":
                        indices = select_mmr(ret.embeddings, ret.query_embedding, budget, args.mmr_lambda)
                        texts   = [ret.candidates[idx] for idx in indices]

                    elif method == "dpp":
                        indices = select_dpp(ret.embeddings, ret.query_embedding, budget)
                        texts   = [ret.candidates[idx] for idx in indices]

                    elif method == "subq_maxcos":
                        assert subq_result is not None, "SubqueryGenerator 未初始化"
                        indices = select_subq_maxcos(
                            ret.embeddings, subq_result.embeddings, budget
                        )
                        texts = [ret.candidates[idx] for idx in indices]

                    elif method == "subq_avgcos":
                        assert subq_result is not None and quality_weights is not None
                        indices = select_subq_avgcos(
                            ret.embeddings, subq_result.embeddings,
                            quality_weights, budget
                        )
                        texts = [ret.candidates[idx] for idx in indices]

                    elif method == "hyde":
                        _, texts, _ = run_hyde(
                            question, retriever, generator, budget
                        )
                        indices = list(range(len(texts)))  # 本地索引

                    elif method == "multi_query":
                        assert subq_result is not None
                        _, texts, n_new = run_multi_query(
                            retriever,
                            subq_result.embeddings,
                            ret.query_embedding,
                            ret.candidates,
                            ret.faiss_indices,
                            budget,
                            topk_per_subq=args.topk_per_subq,
                        )
                        indices = list(range(len(texts)))
                        record[f"{method}_n_expanded"] = n_new

                    elif method == "cross_encoder":
                        assert cross_encoder is not None
                        indices = cross_encoder.select(
                            question, ret.candidates, budget
                        )
                        texts = [ret.candidates[idx] for idx in indices]

                    else:
                        continue

                    sel_ms = (time.perf_counter() - t0) * 1000

                    # 生成答案
                    context = "\n\n".join(texts)
                    t0 = time.perf_counter()
                    pred = generator.generate(question=question, context=context)
                    gen_ms = (time.perf_counter() - t0) * 1000

                    record[f"{method}_answer"]   = pred
                    record[f"{method}_indices"]  = indices
                    record[f"{method}_total_ms"] = retrieval_ms + sel_ms + gen_ms

            except Exception as e:
                logger.error(f"样本 {sample.get('id', i)} 失败: {e}", exc_info=True)
                for method in args.methods:
                    record.setdefault(f"{method}_answer", "")

            all_records.append(record)
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            if (i + 1) % 20 == 0 or (i + 1) == len(samples):
                logger.info(f"进度: {i+1}/{len(samples)}")

    # ── 评估 ─────────────────────────────────────────────────────────────────
    evaluator = Evaluator(config["evaluation"])
    all_metrics: Dict[str, Dict] = {}

    for method in args.methods:
        method_results = []
        for r in all_records:
            pred = r.get(f"{method}_answer", "")
            if pred:
                method_results.append({
                    "predicted_answer": pred,
                    "gold_answers":     r.get("gold_answers", []),
                })
        if method_results:
            m = evaluator.evaluate(method_results)
            all_metrics[method] = m
            logger.info(
                f"[{method.upper():15s}] EM={m['em']:.4f} ± {m['em_ci']:.4f} | "
                f"F1={m['f1']:.4f} ± {m['f1_ci']:.4f}"
            )

    metrics_path = str(output_path) + ".metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    logger.info(f"基线评估完成，指标写入: {metrics_path}")


if __name__ == "__main__":
    main()
