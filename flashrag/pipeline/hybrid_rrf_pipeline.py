"""
hybrid_rrf_pipeline.py
======================
方案 D：稀疏-密集混合检索 RAG Pipeline（BM25 + Dense RRF）。

将 BM25（词汇匹配）与 Dense 检索（语义匹配）通过
倒数排名融合（RRF）合并，无需额外神经网络推理，延迟极低。

流程：
    dense_retrieve (Top-N) → bm25_rank (候选集内) → RRF 融合 → select Top-K → generate

设计决策：
  - Dense 检索复用已有的 FAISS 检索器（Top-N 候选，N ≥ 50）
  - BM25 在 Dense 候选集上重新打分（无需独立索引，适合小到中等规模候选）
  - 对于大规模离线场景，可通过 scripts/build_bm25_index.py 预构建 BM25 索引

Config 字段（在 config_dict 或 yaml 中指定）：
    hybrid_rrf_k             : RRF 平滑常数（默认 60）
    hybrid_bm25_k1           : BM25 k1（默认 1.5）
    hybrid_bm25_b            : BM25 b（默认 0.75）
    retrieval_topk           : Dense 检索候选数（建议 50~100，默认 50）
    refiner_topk             : 最终选择的 chunk 数（默认 5）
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


class HybridRRFPipeline(BasicPipeline):
    """
    BM25 + Dense RRF 混合检索 RAG Pipeline。

    Parameters
    ----------
    config : Config
        FlashRAG 配置对象。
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

        # ── 检索器 ──
        self.retriever = retriever or get_retriever(config)

        # ── 生成器 ──
        self.generator = generator or get_generator(config)

        # ── RRF 配置 ──
        self.top_k  = config.get("refiner_topk", 5)
        rrf_k       = config.get("hybrid_rrf_k", 60)
        bm25_k1     = config.get("hybrid_bm25_k1", 1.5)
        bm25_b      = config.get("hybrid_bm25_b", 0.75)

        # ── 初始化 HybridRRFScorer（复用 retriever encoder 提供 Dense 侧）──
        self._init_scorer(rrf_k=rrf_k, bm25_k1=bm25_k1, bm25_b=bm25_b)

        logger.info(
            f"HybridRRFPipeline initialized | "
            f"rrf_k={rrf_k}, bm25_k1={bm25_k1}, bm25_b={bm25_b}, "
            f"top_k={self.top_k}"
        )

    def _init_scorer(self, rrf_k: int, bm25_k1: float, bm25_b: float) -> None:
        """初始化 HybridRRFScorer，复用 retriever 的 encoder 提供 Dense embeddings"""
        try:
            from geo_utility.baselines.hybrid_rrf_scorer import HybridRRFScorer

            encoder = getattr(self.retriever, "encoder", None)
            if encoder is not None:
                embedding_model = _EncoderAdapter(encoder)
            else:
                embedding_model = None
                logger.warning(
                    "Retriever has no .encoder — Dense side of RRF will be skipped. "
                    "Falling back to BM25-only ranking."
                )

            self.scorer = HybridRRFScorer(
                embedding_model=embedding_model,
                rrf_k=rrf_k,
                bm25_k1=bm25_k1,
                bm25_b=bm25_b,
            )
        except ImportError as e:
            raise ImportError(
                f"geo_utility.baselines.hybrid_rrf_scorer not found.\n{e}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 核心推理流程
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, dataset, do_eval: bool = True, pred_process_fun=None):
        """
        BM25 + Dense RRF 推理流程：
          Step 1: Dense 检索 Top-N 候选（复用 FAISS 检索器）
          Step 2: BM25 在候选集上打分 + RRF 融合，选 Top-K
          Step 3: 生成答案
          Step 4: 评估

        Parameters
        ----------
        dataset          : FlashRAG Dataset 对象
        do_eval          : bool
        pred_process_fun : 可选预处理函数

        Returns
        -------
        dataset
        """
        input_query = dataset.question

        # ── Step 1: Dense 检索 ──
        logger.info("Step 1: Dense retrieving documents...")
        retrieval_results = self.retriever.batch_search(input_query)
        dataset.update_output("retrieval_result", retrieval_results)

        # ── Step 2: RRF 融合选择 ──
        logger.info("Step 2: RRF fusion (BM25 + Dense) selecting contexts...")
        selected_contexts = self._rrf_select_batch(
            questions=input_query,
            retrieval_results=retrieval_results,
        )
        dataset.update_output("refine_result", selected_contexts)

        # ── Step 3: 生成 ──
        logger.info("Step 3: Generating answers...")
        input_prompts = [
            self.prompt_template.get_string(
                question=q, formatted_reference=ctx
            )
            for q, ctx in zip(input_query, selected_contexts)
        ]
        dataset.update_output("prompt", input_prompts)

        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        # ── Step 4: 评估 ──
        dataset = self.evaluate(
            dataset, do_eval=do_eval, pred_process_fun=pred_process_fun
        )
        return dataset

    def _rrf_select_batch(
        self,
        questions: List[str],
        retrieval_results: List[List[dict]],
    ) -> List[str]:
        """
        对一批 query，在 Dense 检索候选集上执行 RRF 融合，返回格式化 context 字符串。

        返回
        -------
        List[str]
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

            try:
                # 若 Dense 检索顺序即为分数降序（FAISS 默认），
                # 则 Dense 排名可直接从顺序读取，无需重新计算 embedding。
                # 这里统一走 score_chunks 接口保证正确性。
                selected = self.scorer.greedy_select(
                    query=query,
                    candidate_chunks=candidate_chunks,
                    k=self.top_k,
                )
            except Exception as e:
                logger.warning(
                    f"RRF selection failed for query '{query[:60]}': {e}. "
                    "Falling back to top-k by retrieval order."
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
        """
        仅执行 RRF 选择，返回每个 query 的已选 chunk 列表（不拼接）。
        用于实验分析。

        Returns
        -------
        List[List[str]]
        """
        all_selected = []
        for query, docs in zip(questions, retrieval_results):
            candidate_chunks = [
                doc.get("contents", doc.get("text", str(doc)))
                for doc in docs
            ]
            if not candidate_chunks:
                all_selected.append([])
                continue
            selected = self.scorer.greedy_select(
                query=query,
                candidate_chunks=candidate_chunks,
                k=self.top_k,
            )
            all_selected.append(selected)
        return all_selected


# ─────────────────────────────────────────────────────────────────────────────
# Encoder Adapter
# ─────────────────────────────────────────────────────────────────────────────

class _EncoderAdapter:
    """将 flashrag Encoder 包装为 embedding_model 接口（支持 .encode()）"""

    def __init__(self, encoder):
        self._encoder = encoder

    def encode(self, texts: List[str]) -> np.ndarray:
        embs = self._encoder.encode(texts, is_query=False)
        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        return np.array(embs, dtype=np.float32)
