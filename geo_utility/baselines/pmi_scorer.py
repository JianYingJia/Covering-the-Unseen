"""
pmi_scorer.py
=============
PMI（Pointwise Mutual Information）打分器。

仅用于验证实验（与几何量做 Spearman 相关性分析），
不用于在线 RAG 推理（计算代价高）。

PMI(q, c) ≈ log P(q|c) - log P(q)
通过 LLM token 概率计算。

注意：
  - 需要 LLM 支持返回 token log-probabilities
  - 当 LLM 不支持时，提供基于 TF-IDF 的近似替代
"""

from __future__ import annotations

import math
import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class PMIScorer:
    """
    PMI 打分器（仅用于验证实验）。

    Parameters
    ----------
    llm
        LLM 对象。需支持 .get_token_logprobs(prompt: str) -> float 接口，
        或以 log-prob 方式调用 generate。
    tokenizer
        （可选）Tokenizer，用于估算 token 数量。
    use_approx : bool
        True 时使用 TF-IDF 近似替代，适用于无法访问 logprob 的场景。
    """

    def __init__(self, llm=None, tokenizer=None, use_approx: bool = False):
        self.llm = llm
        self.tokenizer = tokenizer
        self.use_approx = use_approx

    # ─────────────────────────────────────────────────────────────────────────
    # LLM log-prob 接口
    # ─────────────────────────────────────────────────────────────────────────

    def _get_logprob(self, prompt: str) -> float:
        """
        获取 LLM 对 prompt 的 token 平均 log-probability。
        尝试多种常见接口：
          1. llm.get_logprobs(prompt)
          2. llm.score(prompt)
          3. 通过 generate 接口（部分 API 支持 logprobs 参数）
        """
        if self.llm is None:
            raise RuntimeError("LLM must be provided for PMI scoring.")

        # 尝试接口 1：get_logprobs
        if hasattr(self.llm, "get_logprobs"):
            return float(self.llm.get_logprobs(prompt))

        # 尝试接口 2：score
        if hasattr(self.llm, "score"):
            return float(self.llm.score(prompt))

        # 降级警告
        logger.warning(
            "LLM does not support log-probability access. "
            "PMI approximation via generation not available."
        )
        return 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # PMI 计算
    # ─────────────────────────────────────────────────────────────────────────

    def score(
        self,
        query: str,
        chunk: str,
        context_template: str = "Context: {chunk}\n\nQuestion: {query}",
    ) -> float:
        """
        计算 PMI(q, c) = log P(q|c) - log P(q)。

        Parameters
        ----------
        query             : str  问题文本
        chunk             : str  候选 chunk 文本
        context_template  : str  拼接模板

        Returns
        -------
        float  PMI 分数（越高越好）
        """
        if self.use_approx:
            return self._approx_pmi(query, chunk)

        # log P(q|c)
        prompt_with_ctx = context_template.format(chunk=chunk, query=query)
        logp_q_given_c = self._get_logprob(prompt_with_ctx)

        # log P(q)
        prompt_no_ctx = f"Question: {query}"
        logp_q = self._get_logprob(prompt_no_ctx)

        return logp_q_given_c - logp_q

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        context_template: str = "Context: {chunk}\n\nQuestion: {query}",
    ) -> List[float]:
        """
        批量计算 PMI(q, chunk_i)。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        context_template : str

        Returns
        -------
        List[float]
        """
        scores = []
        for chunk in candidate_chunks:
            s = self.score(query, chunk, context_template)
            scores.append(s)
        return scores

    # ─────────────────────────────────────────────────────────────────────────
    # TF-IDF 近似（use_approx=True 时使用）
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """简单分词：小写 + 按空格/标点分割"""
        import re
        return re.findall(r"\b\w+\b", text.lower())

    def _approx_pmi(self, query: str, chunk: str) -> float:
        """
        基于词频的 PMI 近似：
            PMI_approx(q, c) = avg_{w in q} log [ P(w|c) / P(w) ]
        其中 P(w|c) 用 chunk 内词频估计，P(w) 视为均匀分布（归一化）。
        """
        query_tokens = set(self._tokenize(query))
        chunk_tokens = self._tokenize(chunk)

        if not chunk_tokens or not query_tokens:
            return 0.0

        # chunk 内词频
        from collections import Counter
        chunk_freq = Counter(chunk_tokens)
        total_chunk = len(chunk_tokens)

        pmi_sum = 0.0
        count = 0
        for token in query_tokens:
            p_w_given_c = (chunk_freq.get(token, 0) + 1e-6) / total_chunk
            p_w = 1.0 / max(len(query_tokens), 1)   # 均匀先验
            pmi_sum += math.log(p_w_given_c / p_w + 1e-10)
            count += 1

        return pmi_sum / count if count > 0 else 0.0
