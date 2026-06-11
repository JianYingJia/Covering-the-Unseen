"""
geo_utility_pipeline.py
========================
基于几何效用（GeoUtility）的 RAG Pipeline — v3

在 RAG-CSM 的 SequentialPipeline 基础上，
将 CSM context 选择模块替换为无需训练的几何效用打分器（v3）。

流程：
    retrieve → embed_chunks → geo_score(greedy) → generate

v3 主要变化：
  - 方案 A/B 切换支持
  - 两阶段 LLM 子查询生成（需在 config 中指定生成模型）
  - Sinkhorn OT 替代匈牙利算法
  - 非冗余度改用 max-cosine，移除 ID_gain / CKA
  - 新增退化率统计输出
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np
import torch

from flashrag.pipeline.pipeline import BasicPipeline
from flashrag.utils import get_retriever, get_generator
from flashrag.prompt import PromptTemplate
from flashrag.evaluator import Evaluator

logger = logging.getLogger(__name__)


class GeoUtilityPipeline(BasicPipeline):
    """
    几何效用 RAG Pipeline — v3

    Parameters
    ----------
    config : Config
        FlashRAG 配置对象。需包含 geo_utility_* 配置字段（见 configs/geo_utility.yaml）。
    prompt_template : PromptTemplate | None
    retriever : 检索器对象 | None（None 时自动从 config 初始化）
    generator : 生成器对象 | None（None 时自动从 config 初始化）

    关键 Config 字段：
    ```
    geo_utility_plan: "A"              # A=完整几何, B=简化几何
    geo_utility_ot_mode: "twostage_llm"
    geo_utility_n_generate: 20        # Stage 1 生成数（方案A=20, 方案B=6）
    geo_utility_n_keep: 10            # Stage 2 保留数（方案A=10, 方案B=3）
    geo_utility_dedup_threshold: 0.95
    geo_utility_ot_reg: 0.01
    geo_utility_ot_iter: 100
    geo_utility_selection_threshold: 0.0
    geo_utility_subquery_cache_dir: "cache/subqueries/"
    refiner_topk: 5                   # 最终 chunk 数量（预算 k）
    retrieval_topk: 200               # 方案A=200, 方案B-10=10, 方案B-200=200
    ```
    """

    def __init__(
        self,
        config,
        prompt_template: Optional[PromptTemplate] = None,
        retriever=None,
        generator=None,
    ):
        super().__init__(config, prompt_template)

        # ── 检索器 ──
        self.retriever = retriever if retriever is not None else get_retriever(config)

        # ── 生成器 ──
        self.generator = generator if generator is not None else get_generator(config)

        # ── GeoUtility 配置 ──
        self.top_k = config.get("refiner_topk", 5)
        plan            = config.get("geo_utility_plan", "A")
        ot_mode         = config.get("geo_utility_ot_mode", "twostage_llm")
        n_generate      = config.get("geo_utility_n_generate", 20)
        n_keep          = config.get("geo_utility_n_keep", 10)
        dedup_threshold = config.get("geo_utility_dedup_threshold", 0.95)
        ot_reg          = config.get("geo_utility_ot_reg", 0.01)
        ot_iter         = config.get("geo_utility_ot_iter", 100)
        sel_threshold   = config.get("geo_utility_selection_threshold", 0.0)
        subq_cache_dir  = config.get("geo_utility_subquery_cache_dir", "cache/subqueries/")
        # GeoRAG 信息需求代理 P_Q（论文忠实路径）
        demand_proxy    = config.get("geo_demand_proxy", True)
        alpha           = config.get("geo_alpha", 1.0)
        beta            = config.get("geo_beta", 1.0)
        tau_rv          = config.get("geo_tau_rv", 0.05)
        rv_topk         = config.get("geo_rv_topk", 20)

        # ── 初始化 GeoUtilityScorer ──
        self._init_geo_scorer(
            plan=plan,
            ot_mode=ot_mode,
            n_generate=n_generate,
            n_keep=n_keep,
            dedup_threshold=dedup_threshold,
            ot_reg=ot_reg,
            ot_iter=ot_iter,
            sel_threshold=sel_threshold,
            subq_cache_dir=subq_cache_dir,
            demand_proxy=demand_proxy,
            alpha=alpha,
            beta=beta,
            tau_rv=tau_rv,
            rv_topk=rv_topk,
        )

        logger.info(
            f"GeoUtilityPipeline v3 | plan={plan}, ot_mode={ot_mode}, "
            f"n_generate={n_generate}, n_keep={n_keep}, "
            f"ot_reg={ot_reg}, top_k={self.top_k}"
        )

    def _init_geo_scorer(
        self,
        plan: str,
        ot_mode: str,
        n_generate: int,
        n_keep: int,
        dedup_threshold: float,
        ot_reg: float,
        ot_iter: int,
        sel_threshold: float,
        subq_cache_dir: str,
        demand_proxy: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
        tau_rv: float = 0.05,
        rv_topk: int = 20,
    ) -> None:
        """初始化 GeoUtilityScorer，复用 retriever 的 encoder"""
        from geo_utility.geo_scorer import GeoUtilityScorer

        encoder = getattr(self.retriever, "encoder", None)
        if encoder is not None:
            embedding_model = _EncoderAdapter(encoder)
        else:
            embedding_model = None
            logger.warning("Retriever has no .encoder. GeoUtilityScorer needs explicit embeddings.")

        # LLM 复用 generator（仅在 twostage_llm 模式下需要）
        llm_adapter = None
        if ot_mode == "twostage_llm":
            llm_adapter = _GeneratorAdapter(self.generator)

        self.geo_scorer = GeoUtilityScorer(
            embedding_model=embedding_model,
            plan=plan,
            ot_mode=ot_mode,
            llm=llm_adapter,
            n_generate=n_generate,
            n_keep=n_keep,
            dedup_threshold=dedup_threshold,
            ot_reg=ot_reg,
            ot_iter=ot_iter,
            selection_threshold=sel_threshold,
            subquery_cache_dir=subq_cache_dir,
            demand_proxy=demand_proxy,
            alpha=alpha,
            beta=beta,
            tau_rv=tau_rv,
            rv_topk=rv_topk,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 核心推理流程
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, dataset, do_eval: bool = True, pred_process_fun=None):
        """
        几何效用 RAG 推理流程：
          Step 1: 检索
          Step 2: 几何效用贪心选择 context
          Step 3: 生成答案
          Step 4: 评估

        Returns
        -------
        dataset  （带 "pred" 字段）
        """
        input_query = dataset.question

        # Step 1: 检索
        logger.info("Step 1: Retrieving documents...")
        retrieval_results = self.retriever.batch_search(input_query)
        dataset.update_output("retrieval_result", retrieval_results)

        # Step 2: 几何效用 context 选择
        logger.info("Step 2: Selecting contexts with GeoUtility v3...")
        selected_contexts = self._geo_select_batch(input_query, retrieval_results)
        dataset.update_output("refine_result", selected_contexts)

        # Step 3: 生成
        logger.info("Step 3: Generating answers...")
        input_prompts = [
            self.prompt_template.get_string(question=q, formatted_reference=ctx)
            for q, ctx in zip(input_query, selected_contexts)
        ]
        dataset.update_output("prompt", input_prompts)
        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        # Step 4: 评估
        dataset = self.evaluate(dataset, do_eval=do_eval, pred_process_fun=pred_process_fun)

        # 退化率统计
        degen_rate = self.geo_scorer.degenerate_rate()
        if degen_rate > 0:
            logger.info(f"[SubQuery] Degeneration rate: {degen_rate:.2%}")

        return dataset

    def _geo_select_batch(
        self,
        questions: List[str],
        retrieval_results: List[List[dict]],
    ) -> List[str]:
        """
        对一批 query，分别执行几何效用贪心选择，返回拼接后的 context 字符串。
        """
        selected_contexts = []

        for query, docs in zip(questions, retrieval_results):
            candidate_chunks = [
                doc.get("contents", doc.get("text", str(doc)))
                for doc in docs
            ]

            if not candidate_chunks:
                selected_contexts.append("")
                continue

            # 检索分数（用于 P_Q 的 r_i），缺失时传 None 由 scorer 用 cos 替代
            retrieval_scores = None
            if all(isinstance(d, dict) and ("score" in d) for d in docs):
                try:
                    retrieval_scores = np.array(
                        [float(d["score"]) for d in docs], dtype=np.float64
                    )
                except Exception:
                    retrieval_scores = None

            try:
                selected = self.geo_scorer.greedy_select(
                    query=query,
                    candidate_chunks=candidate_chunks,
                    k=self.top_k,
                    threshold=self.geo_scorer.selection_threshold,
                    retrieval_scores=retrieval_scores,
                )
            except Exception as e:
                logger.warning(
                    f"GeoUtility selection failed for '{query[:60]}': {e}. "
                    "Falling back to top-k by order."
                )
                selected = candidate_chunks[:self.top_k]

            selected_contexts.append("\n\n".join(selected))

        return selected_contexts

    # ─────────────────────────────────────────────────────────────────────────
    # 便捷方法
    # ─────────────────────────────────────────────────────────────────────────

    def select_contexts(
        self,
        questions: List[str],
        retrieval_results: List[List[dict]],
    ) -> List[List[str]]:
        """仅执行 context 选择，返回每个 query 的已选 chunk 列表（不拼接）。"""
        all_selected = []
        for query, docs in zip(questions, retrieval_results):
            chunks = [doc.get("contents", doc.get("text", str(doc))) for doc in docs]
            if not chunks:
                all_selected.append([])
                continue
            selected = self.geo_scorer.greedy_select(
                query=query,
                candidate_chunks=chunks,
                k=self.top_k,
                threshold=self.geo_scorer.selection_threshold,
            )
            all_selected.append(selected)
        return all_selected


# ─────────────────────────────────────────────────────────────────────────────
# Adapter：Encoder → embedding_model 接口
# ─────────────────────────────────────────────────────────────────────────────

class _EncoderAdapter:
    """将 flashrag Encoder 包装为 .encode(texts) -> np.ndarray 接口"""

    def __init__(self, encoder):
        self._encoder = encoder

    def encode(self, texts: List[str]) -> np.ndarray:
        embs = self._encoder.encode(texts, is_query=False)
        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        return np.array(embs, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Adapter：Generator → LLM 接口（用于子查询生成）
# ─────────────────────────────────────────────────────────────────────────────

class _GeneratorAdapter:
    """
    将 flashrag Generator 包装为 GeoUtilityScorer 所需的
    LLM 接口（.generate([prompt]) -> [str]）。
    """

    def __init__(self, generator):
        self._generator = generator

    def generate(self, prompts: List[str]) -> List[str]:
        try:
            return self._generator.generate(prompts)
        except Exception as e:
            logger.warning(f"_GeneratorAdapter.generate failed: {e}")
            return [""] * len(prompts)


# ─────────────────────────────────────────────────────────────────────────────
# 论文命名别名：GeoRAGPipeline == GeoUtilityPipeline
# ─────────────────────────────────────────────────────────────────────────────

GeoRAGPipeline = GeoUtilityPipeline
