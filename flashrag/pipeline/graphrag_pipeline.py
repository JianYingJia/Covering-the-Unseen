"""
graphrag_pipeline.py
====================
GraphRAG-Light RAG Pipeline

支持两种运行模式（通过 config 的 graphrag_mode 字段切换）：

  "direct"   → Dense 检索 Top-N → GraphRAG 重排 → 截取 Top-K（基线）
  "geo"      → Dense 检索 Top-N → GraphRAG 重排 → Top-200 →
               GeoUtility 贪心选 Top-K（本文方法）

流程
----
  Step 1 : Dense 检索 Top-retrieval_topk 候选（复用 FAISS）
  Step 2 : GraphRAG-Light 打分并重排候选
  Step 3 : 若 mode="geo"，调用 GeoUtility 进一步精选
           若 mode="direct"，直接截取 Top-K
  Step 4 : 生成答案
  Step 5 : 评估

Config 字段
-----------
    graphrag_mode      : "direct" | "geo"  (默认 "direct")
    graphrag_alpha     : float  余弦权重（默认 0.6）
    graphrag_damping   : float  PageRank 阻尼（默认 0.85）
    graphrag_pr_iter   : int    PageRank 迭代次数（默认 30）
    retrieval_topk     : int    Dense 初检数（默认 200）
    refiner_topk       : int    最终 chunk 数（默认 5）
    # GeoUtility 参数（mode="geo" 时生效，与 geo_utility_pipeline 共享）
    geo_utility_plan, geo_utility_ot_mode, ... （见 geo_utility.yaml）
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import torch

from flashrag.pipeline.pipeline import BasicPipeline
from flashrag.utils import get_retriever, get_generator
from flashrag.prompt import PromptTemplate

logger = logging.getLogger(__name__)


class GraphRAGPipeline(BasicPipeline):
    """
    GraphRAG-Light RAG Pipeline（支持 direct / +GeoUtility 两种模式）。

    Parameters
    ----------
    config : Config
    prompt_template : PromptTemplate | None
    retriever : 检索器对象 | None
    generator : 生成器对象 | None
    """

    def __init__(
        self,
        config,
        prompt_template: Optional[PromptTemplate] = None,
        retriever=None,
        generator=None,
    ):
        super().__init__(config, prompt_template)

        self.retriever = retriever or get_retriever(config)
        self.generator = generator or get_generator(config)

        self.top_k = config.get("refiner_topk", 5)
        self.mode  = config.get("graphrag_mode", "direct")  # "direct" | "geo"

        alpha   = config.get("graphrag_alpha", 0.6)
        damping = config.get("graphrag_damping", 0.85)
        pr_iter = config.get("graphrag_pr_iter", 30)

        # ── GraphRAG 检索器（复用 retriever encoder）──
        encoder = getattr(self.retriever, "encoder", None)
        if encoder is not None:
            embedding_model = _EncoderAdapter(encoder)
        else:
            embedding_model = None
            logger.warning("Retriever has no .encoder — GraphRAG will use text-only scoring.")

        from geo_utility.baselines.graphrag_retriever import GraphRAGRetriever
        self.graph_retriever = GraphRAGRetriever(
            embedding_model=embedding_model,
            alpha=alpha,
            damping=damping,
            pr_iter=pr_iter,
        )

        # ── GeoUtility 打分器（mode="geo" 时初始化）──
        self.geo_scorer = None
        if self.mode == "geo":
            self._init_geo_scorer(config)

        logger.info(
            f"GraphRAGPipeline | mode={self.mode}, alpha={alpha}, "
            f"damping={damping}, top_k={self.top_k}"
        )

    def _init_geo_scorer(self, config) -> None:
        """初始化 GeoUtilityScorer（复用 geo_utility_pipeline 逻辑）"""
        from geo_utility.geo_scorer import GeoUtilityScorer

        encoder = getattr(self.retriever, "encoder", None)
        embedding_model = _EncoderAdapter(encoder) if encoder else None

        llm_adapter = None
        ot_mode = config.get("geo_utility_ot_mode", "twostage_llm")
        if ot_mode == "twostage_llm":
            from flashrag.pipeline.geo_utility_pipeline import _GeneratorAdapter
            llm_adapter = _GeneratorAdapter(self.generator)

        self.geo_scorer = GeoUtilityScorer(
            embedding_model=embedding_model,
            plan=config.get("geo_utility_plan", "A"),
            ot_mode=ot_mode,
            llm=llm_adapter,
            n_generate=config.get("geo_utility_n_generate", 20),
            n_keep=config.get("geo_utility_n_keep", 10),
            dedup_threshold=config.get("geo_utility_dedup_threshold", 0.95),
            ot_reg=config.get("geo_utility_ot_reg", 0.01),
            ot_iter=config.get("geo_utility_ot_iter", 100),
            selection_threshold=config.get("geo_utility_selection_threshold", 0.0),
            subquery_cache_dir=config.get(
                "geo_utility_subquery_cache_dir", "cache/subqueries/"),
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 核心推理流程
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, dataset, do_eval: bool = True, pred_process_fun=None):
        """
        GraphRAG-Light 推理流程。
        """
        input_query = dataset.question

        # Step 1: Dense 检索
        logger.info("Step 1: Dense retrieving documents...")
        retrieval_results = self.retriever.batch_search(input_query)
        dataset.update_output("retrieval_result", retrieval_results)

        # Step 2 & 3: GraphRAG 重排 + 可选 GeoUtility 精选
        logger.info(f"Step 2: GraphRAG-Light reranking (mode={self.mode})...")
        selected_contexts = self._select_batch(input_query, retrieval_results)
        dataset.update_output("refine_result", selected_contexts)

        # Step 4: 生成
        logger.info("Step 3: Generating answers...")
        input_prompts = [
            self.prompt_template.get_string(question=q, formatted_reference=ctx)
            for q, ctx in zip(input_query, selected_contexts)
        ]
        dataset.update_output("prompt", input_prompts)
        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        # Step 5: 评估
        dataset = self.evaluate(dataset, do_eval=do_eval,
                                pred_process_fun=pred_process_fun)

        # 退化率统计（geo 模式）
        if self.geo_scorer is not None:
            degen = self.geo_scorer.degenerate_rate()
            if degen > 0:
                logger.info(f"[SubQuery] Degeneration rate: {degen:.2%}")

        return dataset

    def _select_batch(
        self,
        questions: List[str],
        retrieval_results: List[List[dict]],
    ) -> List[str]:
        """
        批量选择：GraphRAG 重排 → (可选) GeoUtility 精选 → 拼接 context。
        """
        selected_contexts = []

        for query, docs in zip(questions, retrieval_results):
            chunks = [doc.get("contents", doc.get("text", str(doc))) for doc in docs]
            if not chunks:
                selected_contexts.append("")
                continue

            try:
                if self.mode == "direct":
                    # GraphRAG 直接选 Top-K
                    selected = self.graph_retriever.rerank(
                        query=query,
                        candidate_chunks=chunks,
                        top_k=self.top_k,
                    )
                else:
                    # GraphRAG 重排全部候选（保留全部，让 GeoUtility 从中选）
                    scores = self.graph_retriever.score_chunks(
                        query=query, candidate_chunks=chunks)
                    sorted_idx = np.argsort(scores)[::-1]
                    reranked_chunks = [chunks[i] for i in sorted_idx]

                    # GeoUtility 从 GraphRAG 重排后的候选中选 Top-K
                    selected = self.geo_scorer.greedy_select(
                        query=query,
                        candidate_chunks=reranked_chunks,
                        k=self.top_k,
                        threshold=self.geo_scorer.selection_threshold,
                    )
            except Exception as e:
                logger.warning(
                    f"GraphRAG selection failed for '{query[:60]}': {e}. "
                    "Falling back to top-k by order."
                )
                selected = chunks[:self.top_k]

            selected_contexts.append("\n\n".join(selected))

        return selected_contexts


# ─────────────────────────────────────────────────────────────────────────────
# Adapter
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
