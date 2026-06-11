"""
hybrid_rrf_scorer.py
====================
方案 D：稀疏-密集混合检索打分器（BM25 + Dense RRF）。

核心思路：
  将 BM25（词汇匹配）与 Dense 检索（语义匹配）的排名通过
  倒数排名融合（Reciprocal Rank Fusion, RRF）合并，
  无需额外神经网络推理，延迟极低。

公式：
    RRF(c_i) = 1 / (k + rank_BM25(c_i)) + 1 / (k + rank_Dense(c_i))

其中 k=60 为平滑常数（标准设置，防止顶部排名支配）。

使用场景：
  - 低延迟、追求强基线的生产环境
  - 词汇关键词精确匹配很重要的场景（如命名实体、专有名词）
  - 无额外重排序模型的轻量部署

依赖：
  - rank_bm25（pip install rank-bm25）
  - numpy
"""

from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 轻量 BM25 实现（无外部依赖版本，用于 fallback）
# ─────────────────────────────────────────────────────────────────────────────

class _BM25Okapi:
    """
    简洁的 BM25 Okapi 实现。
    当 rank_bm25 库不可用时作为 fallback。

    参数与标准 BM25 一致：k1=1.5, b=0.75
    """

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.N = len(corpus)
        self.avgdl = sum(len(d) for d in corpus) / max(self.N, 1)

        # 文档频率
        df: Dict[str, int] = {}
        for doc in corpus:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        self.df = df

        # IDF（BM25 版本）
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log(
                (self.N - freq + 0.5) / (freq + 0.5) + 1
            )

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N)
        for term in query_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for i, doc in enumerate(self.corpus):
                tf = doc.count(term)
                dl = len(doc)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf_val * tf * (self.k1 + 1) / denom
        return scores


# ─────────────────────────────────────────────────────────────────────────────
# 主打分器
# ─────────────────────────────────────────────────────────────────────────────

class HybridRRFScorer:
    """
    BM25 + Dense 混合检索 RRF 融合打分器。

    Parameters
    ----------
    embedding_model
        支持 .encode(texts: List[str]) -> np.ndarray 的 Bi-Encoder 模型。
        用于计算 Dense 侧的余弦相似度分数。
    rrf_k : int
        RRF 平滑常数，标准值为 60。
    bm25_k1 : float
        BM25 k1 参数，控制词频饱和度。默认 1.5。
    bm25_b : float
        BM25 b 参数，控制文档长度归一化。默认 0.75。
    tokenizer : callable | None
        自定义分词函数，接收字符串返回 token 列表。
        默认使用空格+标点分词（英文）。
    """

    def __init__(
        self,
        embedding_model=None,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        tokenizer=None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self._tokenizer = tokenizer or self._default_tokenize
        # 权重：允许 BM25-only (dense_weight=0) 或 Dense-only (bm25_weight=0)
        self.dense_weight = dense_weight
        self.bm25_weight  = bm25_weight

    # ─────────────────────────────────────────────────────────────────────────
    # 分词
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _default_tokenize(text: str) -> List[str]:
        """
        默认分词：小写 + 按非字母数字分割。
        支持中英文混合（中文按字符分割）。
        """
        text = text.lower()
        # 将中文字符单独切出
        tokens = re.findall(r'[一-鿿]|[a-z0-9]+', text)
        return tokens

    def tokenize(self, text: str) -> List[str]:
        return self._tokenizer(text)

    # ─────────────────────────────────────────────────────────────────────────
    # 编码工具
    # ─────────────────────────────────────────────────────────────────────────

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None, \
            "embedding_model must be provided for Dense side of HybridRRFScorer"
        embs = self.embedding_model.encode(texts)
        return np.array(embs, dtype=np.float32)

    @staticmethod
    def _cosine_similarity(query_emb: np.ndarray, cand_embs: np.ndarray) -> np.ndarray:
        """query_emb: (d,)  cand_embs: (n, d)  -> (n,)"""
        q = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        c = cand_embs / (np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-10)
        return c @ q

    # ─────────────────────────────────────────────────────────────────────────
    # BM25 排名
    # ─────────────────────────────────────────────────────────────────────────

    def _bm25_ranks(
        self,
        query: str,
        candidate_chunks: List[str],
    ) -> np.ndarray:
        """
        对候选 chunks 按 BM25 打分，返回每个 chunk 的排名（从 1 开始）。

        Returns
        -------
        np.ndarray  shape (n,)  排名数组，值越小越相关
        """
        tokenized_corpus = [self.tokenize(c) for c in candidate_chunks]
        query_tokens = self.tokenize(query)

        # 尝试使用 rank_bm25 库，失败时 fallback 到内置实现
        try:
            from rank_bm25 import BM25Okapi
            bm25 = BM25Okapi(
                tokenized_corpus, k1=self.bm25_k1, b=self.bm25_b
            )
            bm25_scores = np.array(bm25.get_scores(query_tokens))
        except ImportError:
            logger.debug("rank_bm25 not found, using built-in BM25 implementation.")
            bm25 = _BM25Okapi(tokenized_corpus, k1=self.bm25_k1, b=self.bm25_b)
            bm25_scores = bm25.get_scores(query_tokens)

        # 分数 → 排名（分数越高排名越靠前，即排名值越小）
        # argsort 降序，返回原始索引位置
        sorted_indices = np.argsort(bm25_scores)[::-1]
        ranks = np.empty(len(candidate_chunks), dtype=np.float32)
        for rank, idx in enumerate(sorted_indices, start=1):
            ranks[idx] = rank
        return ranks

    # ─────────────────────────────────────────────────────────────────────────
    # Dense 排名
    # ─────────────────────────────────────────────────────────────────────────

    def _dense_ranks(
        self,
        query_emb: np.ndarray,
        cand_embs: np.ndarray,
    ) -> np.ndarray:
        """
        按余弦相似度打分，返回每个 chunk 的排名（从 1 开始）。

        Returns
        -------
        np.ndarray  shape (n,)
        """
        dense_scores = self._cosine_similarity(query_emb, cand_embs)
        sorted_indices = np.argsort(dense_scores)[::-1]
        ranks = np.empty(len(cand_embs), dtype=np.float32)
        for rank, idx in enumerate(sorted_indices, start=1):
            ranks[idx] = rank
        return ranks

    # ─────────────────────────────────────────────────────────────────────────
    # RRF 融合
    # ─────────────────────────────────────────────────────────────────────────

    def _rrf_scores(
        self,
        bm25_ranks: np.ndarray,
        dense_ranks: np.ndarray,
    ) -> np.ndarray:
        """
        倒数排名融合（支持加权）。

        RRF(i) = w_bm25 / (k + rank_BM25(i)) + w_dense / (k + rank_Dense(i))

        Returns
        -------
        np.ndarray  shape (n,)  融合后的分数（越高越相关）
        """
        k = self.rrf_k
        score = np.zeros(len(bm25_ranks), dtype=np.float32)
        if self.bm25_weight > 0:
            score += self.bm25_weight / (k + bm25_ranks)
        if self.dense_weight > 0:
            score += self.dense_weight / (k + dense_ranks)
        return score

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ─────────────────────────────────────────────────────────────────────────

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        selected_chunks: Optional[List[str]] = None,
        query_emb: Optional[np.ndarray] = None,
        cand_embs: Optional[np.ndarray] = None,
    ) -> List[float]:
        """
        对所有候选 chunk 打 RRF 融合分数。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        selected_chunks  : 忽略（RRF 不做增量选择）
        query_emb        : 预计算 query embedding（可选，传入时跳过编码）
        cand_embs        : 预计算 chunk embeddings（可选）

        Returns
        -------
        List[float]
        """
        if not candidate_chunks:
            return []

        # Dense 侧：计算 embeddings（若未预提供）
        if cand_embs is None:
            cand_embs = self._encode(candidate_chunks)
        if query_emb is None:
            query_emb = self._encode([query])[0]

        bm25_ranks  = self._bm25_ranks(query, candidate_chunks)
        dense_ranks = self._dense_ranks(query_emb, cand_embs)
        rrf_scores  = self._rrf_scores(bm25_ranks, dense_ranks)

        return rrf_scores.tolist()

    def select_topk(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
        query_emb: Optional[np.ndarray] = None,
        cand_embs: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        按 RRF 融合分数选出 Top-K chunks。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        k                : int
        query_emb        : 预计算 query embedding（可选）
        cand_embs        : 预计算 chunk embeddings（可选）

        Returns
        -------
        List[str]  按 RRF 分数降序排列的 Top-K chunk 列表
        """
        if not candidate_chunks:
            return []
        k = min(k, len(candidate_chunks))

        scores = self.score_chunks(
            query, candidate_chunks,
            query_emb=query_emb, cand_embs=cand_embs
        )
        sorted_indices = np.argsort(scores)[::-1][:k]
        return [candidate_chunks[i] for i in sorted_indices]

    def select_topk_with_scores(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
    ) -> Tuple[List[str], List[float]]:
        """
        返回 Top-K chunks 及其对应 RRF 分数（供调试分析）。

        Returns
        -------
        (List[str], List[float])
        """
        if not candidate_chunks:
            return [], []
        k = min(k, len(candidate_chunks))

        scores = self.score_chunks(query, candidate_chunks)
        sorted_indices = np.argsort(scores)[::-1][:k]
        return (
            [candidate_chunks[i] for i in sorted_indices],
            [scores[i] for i in sorted_indices],
        )

    # greedy_select 为统一接口别名
    def greedy_select(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
    ) -> List[str]:
        return self.select_topk(query, candidate_chunks, k)
