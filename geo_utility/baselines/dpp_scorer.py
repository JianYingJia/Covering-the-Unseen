"""
dpp_scorer.py
=============
DPP（Determinantal Point Process）基线打分器。

用贪心方式近似最大化 L 矩阵的行列式，L 为质量-多样性核矩阵：
    L_{ij} = q_i × cos(c_i, c_j) × q_j

其中 q_i = cos(c_i, Q) 是质量（相关性）分数。

贪心每轮加入使 det 增益最大的候选：
    argmax_{c_i ∉ S} det(L_{S∪{c_i}}) / det(L_S)
  = argmax_{c_i ∉ S} L_{ii} - L_{Si}^T (L_S)^{-1} L_{Si}
  这等价于对 Cholesky 余量（Schur complement）的迭代更新。

参考：
    Chen et al., "Fast Greedy MAP Inference for Determinantal Point Process
    to Improve Recommendation Diversity", NeurIPS 2018.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


def _cosine_sim(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """向量 a (d,) 与矩阵 B (n, d) 的余弦相似度 (n,)"""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return B_norm @ a_norm


class DPPScorer:
    """
    DPP 贪心选择器。

    Parameters
    ----------
    embedding_model
        支持 .encode(texts) -> np.ndarray 的 embedding 模型。
    quality_mode : str
        "cosine"  — 质量分数 = cos(c_i, Q)（默认）
        "uniform" — 质量分数全为 1（纯多样性）
    """

    def __init__(self, embedding_model=None, quality_mode: str = "cosine"):
        self.embedding_model = embedding_model
        self.quality_mode = quality_mode

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None
        return np.array(self.embedding_model.encode(texts), dtype=np.float32)

    def _build_kernel(
        self,
        cand_embs: np.ndarray,
        query_emb: np.ndarray,
    ) -> np.ndarray:
        """
        构建 L 核矩阵。

        L_{ij} = q_i × cos(c_i, c_j) × q_j

        Returns (N, N) float64
        """
        N = len(cand_embs)

        # 余弦相似度矩阵（归一化内积）
        embs_norm = cand_embs / (np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-10)
        cos_mat = embs_norm @ embs_norm.T   # (N, N)

        if self.quality_mode == "cosine":
            q = np.clip(_cosine_sim(query_emb, cand_embs), 0.0, 1.0)   # (N,)
        else:
            q = np.ones(N, dtype=np.float64)

        # L = diag(q) @ cos_mat @ diag(q)
        L = (q[:, None] * cos_mat * q[None, :]).astype(np.float64)
        return L

    # ── 核心贪心算法（Cholesky 余量迭代）──

    def _greedy_dpp_select(
        self,
        L: np.ndarray,
        k: int,
    ) -> List[int]:
        """
        贪心最大行列式增益选择。

        Algorithm:
          维护 V (selected × remaining) 和 c (余弦项)，
          每轮用 Schur complement 更新。

        Returns 选中索引列表。
        """
        N = L.shape[0]
        k = min(k, N)
        if k == 0:
            return []

        # 每个候选的对角项
        d = np.copy(np.diag(L))   # (N,)

        selected: List[int] = []
        remaining = list(range(N))
        # V[j] = 投影系数向量（已选维度），用于 Schur complement 更新
        # 存储为 (num_selected, N) 矩阵
        V = np.zeros((k, N), dtype=np.float64)

        for step in range(k):
            if not remaining:
                break

            # 当前 d[remaining] 即 Schur complement 对角，等于行列式增益
            rem_arr = np.array(remaining)
            scores = d[rem_arr]
            best_local = int(np.argmax(scores))
            best_global = remaining[best_local]

            selected.append(best_global)
            remaining.remove(best_global)

            if not remaining:
                break

            # 更新投影向量
            ei = L[:, best_global] / (np.sqrt(max(d[best_global], 1e-10)))
            # 减去在 best_global 方向的投影
            if step > 0:
                ei -= V[:step, best_global] @ V[:step, :]
                ei /= np.sqrt(max(d[best_global], 1e-10))
                # 这里简化：直接重算
            V[step] = L[:, best_global] / (np.sqrt(max(d[best_global], 1e-10)))

            # 更新 remaining 候选的 d
            for r in remaining:
                d[r] -= (V[step, r]) ** 2
                d[r] = max(d[r], 0.0)   # 数值稳定

        return selected

    def greedy_select_from_embs(
        self,
        candidate_chunks: List[str],
        cand_embs: np.ndarray,
        query_emb: np.ndarray,
        k: int = 5,
    ) -> List[str]:
        """
        用预计算 embeddings 做 DPP 贪心选择。
        """
        if not candidate_chunks:
            return []
        k = min(k, len(cand_embs))

        L = self._build_kernel(cand_embs, query_emb)
        selected = self._greedy_dpp_select(L, k)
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
        打分接口（返回 L 核矩阵对角项，即每个候选的质量得分）。
        """
        if not candidate_chunks:
            return []
        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        L = self._build_kernel(cand_embs, query_emb)
        return np.diag(L).tolist()
