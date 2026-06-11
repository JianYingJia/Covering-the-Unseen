"""
cosine_scorer.py
================
余弦相似度 Top-K 基线打分器。

用 query 与每个候选 chunk 的余弦相似度排序，直接选出 Top-K chunks。
这是最简单也是最常用的 RAG 检索基线。
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class CosineSimilarityScorer:
    """
    余弦相似度打分器。

    Parameters
    ----------
    embedding_model
        支持 .encode(texts: List[str]) -> np.ndarray 的 embedding 模型。
    """

    def __init__(self, embedding_model=None):
        self.embedding_model = embedding_model

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None, \
            "embedding_model must be provided"
        embs = self.embedding_model.encode(texts)
        return np.array(embs, dtype=np.float32)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        计算向量 a (d,) 与矩阵 B (n, d) 每一行的余弦相似度。

        Returns
        -------
        np.ndarray  shape (n,)
        """
        a_norm = a / (np.linalg.norm(a) + 1e-10)
        B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
        return B_norm @ a_norm

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        selected_chunks: Optional[List[str]] = None,
    ) -> List[float]:
        """
        计算 query 与每个候选 chunk 的余弦相似度。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        selected_chunks  : List[str]  （余弦基线忽略此参数）

        Returns
        -------
        List[float]
        """
        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        scores = self._cosine_similarity(query_emb, cand_embs)
        return scores.tolist()

    def score_chunks_from_embs(
        self,
        query_emb: np.ndarray,
        cand_embs: np.ndarray,
    ) -> List[float]:
        """使用预计算 embeddings 的高效版本"""
        scores = self._cosine_similarity(query_emb, cand_embs)
        return scores.tolist()

    def select_topk(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
    ) -> List[str]:
        """
        选出与 query 余弦相似度最高的 Top-K chunks。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        k                : int

        Returns
        -------
        List[str]  按相似度降序排列的 Top-K chunk 列表
        """
        scores = self.score_chunks(query, candidate_chunks)
        sorted_indices = np.argsort(scores)[::-1][:k]
        return [candidate_chunks[i] for i in sorted_indices]
