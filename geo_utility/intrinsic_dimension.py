"""
intrinsic_dimension.py
======================
本征维度（Intrinsic Dimension）计算模块。

使用 TwoNN 估计器计算 embedding 集合的本征维度，
并以此衡量加入某个 chunk 后在 query 相关子空间中新增的语义自由度。

参考：
  Facco et al., "Estimating the intrinsic dimension of datasets by a minimal
  neighborhood information", Scientific Reports 2017.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────────────────

def _project_away(embeddings: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """
    从 embeddings 中去除 basis 张成的子空间分量（正交投影）。

    Parameters
    ----------
    embeddings : np.ndarray  shape (n, d)
    basis      : np.ndarray  shape (k, d)  已选集合的 embeddings，作为投影方向

    Returns
    -------
    np.ndarray  shape (n, d)  残差（正交补）
    """
    if basis.shape[0] == 0:
        return embeddings.copy()

    # QR 分解取正交基
    Q, _ = np.linalg.qr(basis.T)          # Q: (d, r), r = rank
    # 投影到已选子空间，然后取残差
    proj = embeddings @ Q @ Q.T            # (n, d)
    return embeddings - proj


# ─────────────────────────────────────────────────────────────────────────────
# 公开接口
# ─────────────────────────────────────────────────────────────────────────────

def get_query_relevant_subspace(
    chunk_emb: np.ndarray,
    S_embs: np.ndarray,
    all_chunk_embs: np.ndarray,
    query_emb: np.ndarray,
    topk: int = 20,
) -> np.ndarray:
    """
    构造加入 chunk_i 后的 query 相关局部子空间，并去除 S 已覆盖的方向。

    Parameters
    ----------
    chunk_emb      : (d,)   候选 chunk 的 embedding
    S_embs         : (k, d) 已选集合的 embeddings（k=0 时为空）
    all_chunk_embs : (N, d) 所有候选 chunk 的 embeddings
    query_emb      : (d,)   query 的 embedding
    topk           : int    子空间大小（取 query 的 Top-K 邻居）

    Returns
    -------
    np.ndarray  shape (m, d)  经正交投影后的局部子空间，m ≤ topk+1
    """
    query_emb = query_emb.reshape(1, -1)          # (1, d)
    chunk_emb = chunk_emb.reshape(1, -1)           # (1, d)

    # 用 L2 距离选取 query 最近的 topk 个 chunk
    k = min(topk, len(all_chunk_embs))
    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto")
    nbrs.fit(all_chunk_embs)
    _, idx = nbrs.kneighbors(query_emb)            # (1, k)
    subspace_embs = all_chunk_embs[idx[0]]         # (k, d)

    # 拼入候选 chunk 本身和 query
    subspace_embs = np.vstack([query_emb, chunk_emb, subspace_embs])  # (k+2, d)

    # 去重（按行精确匹配）
    subspace_embs = np.unique(subspace_embs, axis=0)

    # 去除 S 已覆盖方向
    if S_embs is not None and len(S_embs) > 0:
        subspace_embs = _project_away(subspace_embs, S_embs)

    return subspace_embs


def twonn_id(embeddings: np.ndarray) -> float:
    """
    TwoNN 本征维度估计器。

    Parameters
    ----------
    embeddings : np.ndarray  shape (n, d)，要求 n ≥ 3

    Returns
    -------
    float  本征维度估计值（可为非整数）；点数不足时返回 1.0
    """
    n = embeddings.shape[0]
    if n < 3:
        return 1.0

    nbrs = NearestNeighbors(n_neighbors=3, metric="euclidean", algorithm="auto")
    nbrs.fit(embeddings)
    distances, _ = nbrs.kneighbors(embeddings)   # (n, 3)；第 0 列是自身（=0）

    r1 = distances[:, 1]  # 第 1 近邻距离
    r2 = distances[:, 2]  # 第 2 近邻距离

    # 数值稳定性：跳过 r1 过小的点
    valid = r1 > 1e-10
    r1 = r1[valid]
    r2 = r2[valid]

    if len(r1) < 2:
        return 1.0

    mu = r2 / r1                                  # 比值 μ_i
    mu = mu[mu > 1.0]                             # 必须 > 1

    if len(mu) == 0:
        return 1.0

    # TwoNN 最大似然估计：d = n / Σ ln(μ_i)
    d_hat = len(mu) / np.sum(np.log(mu))
    return max(float(d_hat), 0.0)


def compute_id_gain(
    chunk_emb: np.ndarray,
    S_embs: np.ndarray,
    all_chunk_embs: np.ndarray,
    query_emb: np.ndarray,
    topk: int = 20,
) -> float:
    """
    计算加入 chunk_i 后，query 相关子空间的本征维度增益（ID gain）。

    ID_gain = ID(S ∪ {chunk_i}, Q) - ID(S, Q)

    Parameters
    ----------
    chunk_emb      : (d,)
    S_embs         : (k, d)  已选集合，k=0 时传入 shape (0, d) 或 None
    all_chunk_embs : (N, d)
    query_emb      : (d,)
    topk           : int

    Returns
    -------
    float  ID 增益（可为负；但通常 ≥ 0 因为加入新向量不减少空间自由度）
    """
    S_embs = np.array(S_embs) if S_embs is not None else np.empty((0, chunk_emb.shape[-1]))

    # 计算加入 chunk_i 前的子空间 ID
    if len(S_embs) == 0:
        id_before = 0.0
    else:
        # 以 S_embs 本身（去除自身方向后的残差）作为基准子空间
        subspace_before = get_query_relevant_subspace(
            S_embs[0], S_embs[1:] if len(S_embs) > 1 else np.empty((0, S_embs.shape[1])),
            all_chunk_embs, query_emb, topk
        )
        id_before = twonn_id(subspace_before)

    # 计算加入 chunk_i 后的子空间 ID
    subspace_after = get_query_relevant_subspace(
        chunk_emb, S_embs, all_chunk_embs, query_emb, topk
    )
    id_after = twonn_id(subspace_after)

    return id_after - id_before
