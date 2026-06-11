"""
cross_encoder_pipeline.py
=========================
方案 C：跨编码器重排序 RAG Pipeline（Cross-Encoder Reranking）。

在标准 RAG 检索流程之后，用 Cross-Encoder 对 Query-Chunk 对进行
精细化打分，取 Top-K 作为生成上下文。

流程：
    retrieve (Top-N) → cross_encoder_rerank → select Top-K → generate

与 GeoUtilityPipeline 的差异：
  - 不依赖几何度量，使用有监督神经模型直接打分
  - 延迟更高（每个 Query-Chunk 对需独立前向推理）
  - 支持 pure_score 和 MMR-CE 两种选择策略

Config 字段（在 config_dict 或 yaml 中指定）：
    cross_encoder_model      : 模型路径或 HuggingFace 名称
    cross_encoder_batch_size : 批推理大小（默认 32）
    cross_encoder_max_length : 最大 token 长度（默认 512）
    cross_encoder_diversity  : 多样性模式 "none" | "mmr"（默认 "none"）
    cross_encoder_mmr_lambda : MMR λ（默认 0.7，仅 mmr 模式生效）
    refiner_topk             : 最终选择的 chunk 数量（默认 5）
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


class CrossEncoderPipeline(BasicPipeline):
    """
    跨编码器重排序 RAG Pipeline。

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

        # ── Cross-Encoder 配置 ──
        self.top_k = config.get("refiner_topk", 5)

        model_name = config.get(
            "cross_encoder_model", "BAAI/bge-reranker-v2-m3"
        )
        batch_size    = config.get("cross_encoder_batch_size", 32)
        max_length    = config.get("cross_encoder_max_length", 512)
        diversity     = config.get("cross_encoder_diversity", "none")
        mmr_lambda    = config.get("cross_encoder_mmr_lambda", 0.7)

        # GPU 设备：从 config 读取（与主模型共享或独立指定）
        gpu_id = str(config.get("gpu_id", "0"))
        device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"

        # ── 初始化 CrossEncoderScorer ──
        self._init_scorer(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            diversity_mode=diversity,
            mmr_lambda=mmr_lambda,
        )

        logger.info(
            f"CrossEncoderPipeline initialized | "
            f"model={model_name}, diversity={diversity}, "
            f"top_k={self.top_k}, device={device}"
        )

    def _init_scorer(
        self,
        model_name: str,
        device: str,
        batch_size: int,
        max_length: int,
        diversity_mode: str,
        mmr_lambda: float,
    ) -> None:
        """初始化 CrossEncoderScorer"""
        try:
            from geo_utility.baselines.cross_encoder_scorer import CrossEncoderScorer

            # MMR 模式需要 embedding_model 提供多样性计算
            embedding_model = None
            if diversity_mode == "mmr":
                encoder = getattr(self.retriever, "encoder", None)
                if encoder is not None:
                    embedding_model = _EncoderAdapter(encoder)
                else:
                    logger.warning(
                        "MMR mode requires embedding_model. "
                        "Retriever has no .encoder — falling back to pure score mode."
                    )
                    diversity_mode = "none"

            self.scorer = CrossEncoderScorer(
                model_name_or_path=model_name,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                diversity_mode=diversity_mode,
                mmr_lambda=mmr_lambda,
                embedding_model=embedding_model,
            )
        except ImportError as e:
            raise ImportError(
                f"geo_utility.baselines.cross_encoder_scorer not found.\n{e}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 核心推理流程
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, dataset, do_eval: bool = True, pred_process_fun=None):
        """
        跨编码器重排序 RAG 推理流程：
          Step 1: 检索 Top-N 候选
          Step 2: Cross-Encoder 重排序，选 Top-K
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

        # ── Step 1: 检索 ──
        logger.info("Step 1: Retrieving documents...")
        retrieval_results = self.retriever.batch_search(input_query)
        dataset.update_output("retrieval_result", retrieval_results)

        # ── Step 2: Cross-Encoder 重排序 ──
        logger.info("Step 2: Reranking with Cross-Encoder...")
        selected_contexts = self._rerank_batch(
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

    def _rerank_batch(
        self,
        questions: List[str],
        retrieval_results: List[List[dict]],
    ) -> List[str]:
        """
        对一批 query，分别执行 Cross-Encoder 重排序，返回格式化后的 context 字符串。

        Returns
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
                selected = self.scorer.greedy_select(
                    query=query,
                    candidate_chunks=candidate_chunks,
                    k=self.top_k,
                )
            except Exception as e:
                logger.warning(
                    f"CrossEncoder reranking failed for query '{query[:60]}': {e}. "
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
        仅执行重排序，返回每个 query 的已选 chunk 列表（不拼接）。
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
# Encoder Adapter（与 GeoUtilityPipeline 保持一致）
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
