"""
mmr_scorer.py
=============
MMR（Maximal Marginal Relevance）基线打分器。

公式：
    MMR(c_i, S) = λ × cos(c_i, Q) - (1-λ) × max_{s∈S} cos(c_i, s)

支持两个 lambda 版本：
    λ=0.7  — 偏相关性
    λ=0.5  — 相关性与多样性均衡

参考：
    Carbonell & Goldstein, "The Use of MMR, Diversity-Based Reranking for
    Reordering Documents and Producing Summaries", SIGIR 1998.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


def _cosine_sim(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """向量 a (d,) 与矩阵 B (n, d) 的余弦相似度 (n,)"""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return B_norm @ a_norm


class MMRScorer:
    """
    MMR 贪心选择器。

    Parameters
    ----------
    embedding_model
        支持 .encode(texts) -> np.ndarray 的 embedding 模型。
    lam : float
        λ ∈ [0, 1]，1=纯相关性，0=纯多样性（默认 0.7）
    """

    def __init__(self, embedding_model=None, lam: float = 0.7):
        self.embedding_model = embedding_model
        self.lam = lam

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None
        return np.array(self.embedding_model.encode(texts), dtype=np.float32)

    # ── 预计算 embedding 版本（Pipeline 中使用）──

    def greedy_select_from_embs(
        self,
        candidate_chunks: List[str],
        cand_embs: np.ndarray,
        query_emb: np.ndarray,
        k: int = 5,
    ) -> List[str]:
        """
        用预计算 embeddings 做 MMR 贪心选择。

        Parameters
        ----------
        candidate_chunks : List[str]
        cand_embs        : (N, d)
        query_emb        : (d,)
        k                : int

        Returns
        -------
        List[str]  按 MMR 顺序选出的 k 个 chunk
        """
        N = len(cand_embs)
        if N == 0:
            return []
        k = min(k, N)

        # cos(c_i, Q)
        cos_q = _cosine_sim(query_emb, cand_embs)  # (N,)

        remaining = list(range(N))
        selected: List[int] = []
        S_embs: Optional[np.ndarray] = None

        for _ in range(k):
            if not remaining:
                break

            if S_embs is None or len(S_embs) == 0:
                # 第一步：没有 S，直接选最相关
                scores = np.array([cos_q[i] for i in remaining])
            else:
                # MMR
                S_norm = S_embs / (np.linalg.norm(S_embs, axis=1, keepdims=True) + 1e-10)
                scores = np.zeros(len(remaining))
                for local_idx, i in enumerate(remaining):
                    c_norm = cand_embs[i] / (np.linalg.norm(cand_embs[i]) + 1e-10)
                    max_sim_s = float(np.max(S_norm @ c_norm))
                    scores[local_idx] = (self.lam * cos_q[i]
                                         - (1 - self.lam) * max_sim_s)

            best_local = int(np.argmax(scores))
            best_global = remaining[best_local]
            selected.append(best_global)
            remaining.remove(best_global)
            S_embs = cand_embs[selected]

        return [candidate_chunks[i] for i in selected]

    def greedy_select(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int = 5,
    ) -> List[str]:
        """文本输入版（自动编码）"""
        if not candidate_chunks:
            return []
        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        return self.greedy_select_from_embs(candidate_chunks, cand_embs, query_emb, k)

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        selected_chunks: Optional[List[str]] = None,
    ) -> List[float]:
        """
        打分接口（非贪心，给定当前 S 计算每个候选的 MMR 分数）。
        """
        if not candidate_chunks:
            return []

        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        cos_q = _cosine_sim(query_emb, cand_embs)

        if not selected_chunks:
            return cos_q.tolist()

        S_embs = self._encode(selected_chunks)
        S_norm = S_embs / (np.linalg.norm(S_embs, axis=1, keepdims=True) + 1e-10)

        scores = []
        for i in range(len(cand_embs)):
            c_norm = cand_embs[i] / (np.linalg.norm(cand_embs[i]) + 1e-10)
            max_sim_s = float(np.max(S_norm @ c_norm))
            scores.append(self.lam * cos_q[i] - (1 - self.lam) * max_sim_s)
        return scores
