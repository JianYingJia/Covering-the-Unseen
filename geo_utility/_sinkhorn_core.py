"""
_sinkhorn_core.py
=================
Log-domain Sinkhorn 完整实现 — 独立模块。

此文件存在的原因：geo_utility/__pycache__/ 中的旧版 .pyc 文件
在 Windows NTFS 文件系统上由于时间戳秒精度问题无法通过正常流程失效。
将关键计算移至本新文件可确保使用最新字节码，不受旧 pyc 干扰。

对外提供：
  sinkhorn_log(a, b, M, reg, numIterMax, eps) -> (cost, T)
  cosine_cost_matrix(P, Q) -> (m, n)
  sinkhorn_wasserstein(P, Q, weights_Q, reg, numIterMax) -> (cost, T)
  compute_delta_w(chunk_emb, S_embs, sub_query_embs, query_emb, ot_reg, numIterMax) -> float
  transport_plan_entropy(T) -> float
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# POT optional
try:
    import ot as _ot_lib
    _HAS_POT = True
except ImportError:
    _HAS_POT = False


def sinkhorn_log(
    a,
    b,
    M,
    reg,
    numIterMax=100,
    eps=1e-9,
):
    """Log-domain Sinkhorn-Knopp (numerically stable)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)

    log_a = np.log(np.clip(a, eps, None))
    log_b = np.log(np.clip(b, eps, None))

    f = np.zeros(len(a), dtype=np.float64)
    g = np.zeros(len(b), dtype=np.float64)

    for _ in range(numIterMax):
        X = (g[None, :] - M) / reg
        X_max = X.max(axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(X - X_max), axis=1)) + X_max.flatten()
        f = reg * log_a - reg * lse

        Y = (f[:, None] - M) / reg
        Y_max = Y.max(axis=0, keepdims=True)
        lse2 = np.log(np.sum(np.exp(Y - Y_max), axis=0)) + Y_max.flatten()
        g = reg * log_b - reg * lse2

    log_T = (f[:, None] + g[None, :] - M) / reg
    T = np.exp(np.clip(log_T, -500, 500))
    cost = float(np.sum(T * M))
    return cost, T


def _run_sinkhorn(a, b, M, reg, numIterMax=100):
    """POT first, fallback to log-domain built-in."""
    if _HAS_POT:
        try:
            T = _ot_lib.sinkhorn(a, b, M, reg=reg, numItermax=numIterMax,
                                  warn=False, stopThr=1e-9)
            cost = float(np.sum(T * M))
            return cost, T
        except Exception as e:
            logger.debug(f"POT sinkhorn failed ({e}), using built-in.")
    return sinkhorn_log(a, b, M, reg=reg, numIterMax=numIterMax)


def cosine_cost_matrix(P, Q):
    """Cosine distance cost matrix: 1 - cos(p_i, q_j). Returns (m, n) in [0, 2]."""
    P_norm = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)
    Q_norm = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-10)
    return np.clip(1.0 - P_norm @ Q_norm.T, 0.0, 2.0).astype(np.float64)


def sinkhorn_wasserstein(P, Q, weights_Q=None, reg=0.01, numIterMax=100):
    """Sinkhorn Wasserstein-1 (cosine cost). P:(m,d) Q:(n,d) -> (cost, T)."""
    m, n = len(P), len(Q)
    if m == 0 or n == 0:
        return 1e6, np.empty((0, 0))

    a = np.ones(m, dtype=np.float64) / m

    if weights_Q is not None and len(weights_Q) == n:
        b = np.clip(np.array(weights_Q, dtype=np.float64), 0.0, None)
        b_sum = b.sum()
        b = b / b_sum if b_sum > 1e-10 else np.ones(n, dtype=np.float64) / n
    else:
        b = np.ones(n, dtype=np.float64) / n

    M = cosine_cost_matrix(P, Q)
    return _run_sinkhorn(a, b, M, reg=reg, numIterMax=numIterMax)


def transport_plan_entropy(T):
    """Shannon entropy of transport plan (for degeneration detection)."""
    if T.size == 0:
        return 0.0
    t = T.flatten()
    t = t[t > 1e-12]
    return float(-np.sum(t * np.log(t)))


def _relevance_weights(embs, query_emb):
    """
    Q_S 权重 = (1 + cos(s_j, Q)) / 2，映射到 [0, 1]，保证非零。

    相比直接裁剪 cos 到 [0,+inf)，加 1 偏移避免了当所有 cos<=0 时权重全为零
    （权重全零会导致归一化失败，新加入的 chunk 无论如何都对 b 无影响）。
    """
    if query_emb is None or len(embs) == 0:
        return None
    q = query_emb.reshape(1, -1).astype(np.float64)
    q_n = q / (np.linalg.norm(q) + 1e-10)
    e = embs.astype(np.float64)
    e_n = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)
    cos = (e_n @ q_n.T).flatten()          # in [-1, 1]
    return (cos + 1.0) / 2.0              # in [0, 1], always > 0 for non-anti-parallel


def compute_delta_w(
    chunk_emb,
    S_embs,
    sub_query_embs,
    query_emb=None,
    ot_reg=0.01,
    numIterMax=100,
):
    """
    DeltaW = W(P_Q, Q_S) - W(P_Q, Q_{S union chunk_i})

    chunk_emb      : (d,)
    S_embs         : (k, d) or empty
    sub_query_embs : (m, d)   P_Q
    query_emb      : (d,) | None  for cosine weights on Q_S
                     weights = (1 + cos(s_j, Q)) / 2  ∈ [0,1], always positive
    """
    chunk_emb = chunk_emb.reshape(1, -1)
    d = chunk_emb.shape[-1]

    if S_embs is None or len(S_embs) == 0:
        S_embs = np.empty((0, d), dtype=np.float32)
    else:
        S_embs = np.array(S_embs, dtype=np.float32)

    P = sub_query_embs

    if len(S_embs) == 0:
        w_before = 1e6
    else:
        w_q = _relevance_weights(S_embs, query_emb)
        w_before, _ = sinkhorn_wasserstein(P, S_embs, w_q,
                                           reg=ot_reg, numIterMax=numIterMax)

    if len(S_embs) == 0:
        S_new = chunk_emb.astype(np.float32)
    else:
        S_new = np.vstack([S_embs, chunk_emb.astype(np.float32)])

    w_q_new = _relevance_weights(S_new, query_emb)
    w_after, _ = sinkhorn_wasserstein(P, S_new, w_q_new,
                                      reg=ot_reg, numIterMax=numIterMax)

    return float(w_before - w_after)
