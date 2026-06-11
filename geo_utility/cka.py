"""
cka.py
======
CKA（Centered Kernel Alignment）冗余系数计算模块。

用线性 CKA 衡量 chunk_i 与已选集合 S 的几何结构重叠程度。
非冗余系数 = 1 - CKA(chunk_i, S)。

参考：
  Kornblith et al., "Similarity of Neural Network Representations Revisited",
  ICML 2019.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────────────────

def _centering(K: np.ndarray) -> np.ndarray:
    """双中心化 Gram 矩阵：H K H，H = I - 1/n * 11^T"""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _gram_linear(X: np.ndarray) -> np.ndarray:
    """线性核 Gram 矩阵：G = X X^T"""
    return X @ X.T


# ─────────────────────────────────────────────────────────────────────────────
# 公开接口
# ─────────────────────────────────────────────────────────────────────────────

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    线性 CKA。

    Parameters
    ----------
    X : np.ndarray  shape (n, d)  chunk_i 及其近邻的 embeddings
    Y : np.ndarray  shape (m, d)  已选集合 S 的 embeddings

    Returns
    -------
    float  ∈ [0, 1]，值越大代表两组表征越相似（越冗余）
    """
    # 为使两组 Gram 矩阵可计算 HSIC，需要统一样本数
    # 取最小行数截断（简单对齐策略）
    n = min(X.shape[0], Y.shape[0])
    if n < 2:
        return 0.0

    X = X[:n]
    Y = Y[:n]

    K = _centering(_gram_linear(X))
    L = _centering(_gram_linear(Y))

    hsic_xy = np.sum(K * L)
    hsic_xx = np.sum(K * K)
    hsic_yy = np.sum(L * L)

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-8:
        return 0.0

    cka = hsic_xy / denom
    # 数值截断到 [0, 1]
    return float(np.clip(cka, 0.0, 1.0))


def compute_cka_redundancy(
    chunk_emb: np.ndarray,
    S_embs: np.ndarray,
    all_chunk_embs: np.ndarray,
    k_neighbors: int = 10,
) -> float:
    """
    计算 chunk_i 与已选集合 S 之间的 CKA 冗余系数。

    用 chunk_i 的 k 近邻集合（在所有候选 chunk 中）构造局部表征矩阵，
    与 S 计算线性 CKA。

    Parameters
    ----------
    chunk_emb      : (d,)   候选 chunk 的 embedding
    S_embs         : (k, d) 已选集合的 embeddings；k=0 时传入 shape (0,d) 或 None
    all_chunk_embs : (N, d) 所有候选 chunk 的 embeddings
    k_neighbors    : int    构造 chunk_i 局部表征时使用的近邻数

    Returns
    -------
    float  ∈ [0, 1]，S 为空时返回 0.0
    """
    S_embs = np.array(S_embs) if S_embs is not None else np.empty((0, chunk_emb.shape[-1]))

    # S 为空：第一个 chunk 无冗余
    if len(S_embs) == 0:
        return 0.0

    chunk_emb = chunk_emb.reshape(1, -1)  # (1, d)

    # 用 chunk_i 的 k 近邻构造局部表征矩阵 X
    k = min(k_neighbors, len(all_chunk_embs))
    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto")
    nbrs.fit(all_chunk_embs)
    _, idx = nbrs.kneighbors(chunk_emb)     # (1, k)
    neighbors = all_chunk_embs[idx[0]]       # (k, d)

    # X = chunk_i 本身 + 其近邻
    X = np.vstack([chunk_emb, neighbors])    # (k+1, d)

    return linear_cka(X, S_embs)
