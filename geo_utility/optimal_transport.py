"""
optimal_transport.py
====================
基于 Sinkhorn 的最优传输（OT）效用计算模块 — v3  [reloaded]

计算加入 chunk_i 后，已选集合向 query 需求分布的 Wasserstein 距离变化量：
    ΔW = W_sinkhorn(P_Q, Q_S) - W_sinkhorn(P_Q, Q_{S∪chunk_i})

正值表示 chunk_i 使集合更接近 query 需求（有益）。

变化（相较于 v1）：
  - 用 Sinkhorn 熵正则化 OT 替代匈牙利算法（避免方形要求）
  - Q_S 权重 ∝ cos(s_j, Q)（非均匀目标分布，越相关的块权重越高）
  - 添加传输计划熵计算，用于 ΔW 支撑退化检测
  - 当 POT 不可用时自动回退到手写 Sinkhorn 迭代
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 尝试导入 POT（Python Optimal Transport）
# ─────────────────────────────────────────────────────────────────────────────
try:
    import ot as _ot_lib
    _HAS_POT = True
except ImportError:
    _HAS_POT = False
    logger.warning(
        "POT (Python Optimal Transport) not installed. "
        "Falling back to built-in Sinkhorn. Install with: pip install pot"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 内置 Sinkhorn（POT 不可用时的 fallback）
# 从独立模块导入以避免旧版 .pyc 缓存干扰
# ─────────────────────────────────────────────────────────────────────────────

def _sinkhorn_builtin(
    a: np.ndarray,
    b: np.ndarray,
    M: np.ndarray,
    reg: float,
    numIterMax: int = 100,
    eps: float = 1e-9,
) -> Tuple[float, np.ndarray]:
    """
    Log-domain Sinkhorn（委托给 _sinkhorn_core.sinkhorn_log）。
    """
    from geo_utility._sinkhorn_core import sinkhorn_log
    return sinkhorn_log(a, b, M, reg=reg, numIterMax=numIterMax, eps=eps)


def _sinkhorn_ot(
    a: np.ndarray,
    b: np.ndarray,
    M: np.ndarray,
    reg: float,
    numIterMax: int = 100,
) -> Tuple[float, np.ndarray]:
    """
    Sinkhorn OT（优先使用 POT，回退到内置实现）。

    Parameters
    ----------
    a  : (m,) 源分布权重（归一化，sum=1）
    b  : (n,) 目标分布权重（归一化，sum=1）
    M  : (m,n) 代价矩阵
    reg: Sinkhorn 正则化系数

    Returns
    -------
    cost, transport_plan
    """
    if _HAS_POT:
        try:
            T = _ot_lib.sinkhorn(a, b, M, reg=reg, numItermax=numIterMax,
                                 warn=False, stopThr=1e-9)
            cost = float(np.sum(T * M))
            return cost, T
        except Exception as e:
            logger.debug(f"POT sinkhorn failed ({e}), falling back to built-in.")

    return _sinkhorn_builtin(a, b, M, reg, numIterMax)


# ─────────────────────────────────────────────────────────────────────────────
# 余弦代价矩阵
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_cost_matrix(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    余弦距离代价矩阵：1 - cos(p_i, q_j)。

    P : (m, d)
    Q : (n, d)
    Returns (m, n)
    """
    P_norm = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)
    Q_norm = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-10)
    cos_sim = P_norm @ Q_norm.T      # (m, n)
    return np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# 核心接口
# ─────────────────────────────────────────────────────────────────────────────

def sinkhorn_wasserstein(
    P: np.ndarray,
    Q: np.ndarray,
    weights_Q: Optional[np.ndarray] = None,
    reg: float = 0.01,
    numIterMax: int = 100,
) -> Tuple[float, np.ndarray]:
    """
    Sinkhorn Wasserstein-1 近似（余弦距离代价）。

    Parameters
    ----------
    P         : (m, d)  源分布（均匀权重，query 子需求分布）
    Q         : (n, d)  目标分布（已选集合 Q_S）
    weights_Q : (n,) | None  Q_S 各点权重（None 则均匀）
    reg       : float   Sinkhorn 正则化系数（建议 0.001~0.1）
    numIterMax: int     最大 Sinkhorn 迭代次数

    Returns
    -------
    cost           : float    Sinkhorn OT 代价（≥0）
    transport_plan : (m, n)   传输计划矩阵
    """
    m, n = len(P), len(Q)
    if m == 0 or n == 0:
        return 1e6, np.empty((0, 0))

    # 源分布：均匀
    a = np.ones(m, dtype=np.float64) / m

    # 目标分布：按权重归一化，权重 ∝ cos(s_j, Q)
    if weights_Q is not None and len(weights_Q) == n:
        b = np.array(weights_Q, dtype=np.float64)
        b = np.clip(b, 0.0, None)            # 非负
        b_sum = b.sum()
        if b_sum < 1e-10:
            b = np.ones(n, dtype=np.float64) / n
        else:
            b = b / b_sum
    else:
        b = np.ones(n, dtype=np.float64) / n

    M = _cosine_cost_matrix(P, Q)             # (m, n)
    cost, T = _sinkhorn_ot(a, b, M, reg=reg, numIterMax=numIterMax)
    return cost, T


def transport_plan_entropy(T: np.ndarray) -> float:
    """
    计算传输计划的香农熵（用于 ΔW 支撑退化检测）。

    低熵 = 集中传输 = 退化为覆盖半径。

    Parameters
    ----------
    T : (m, n) 传输计划矩阵

    Returns
    -------
    float  ≥ 0，越高越均匀
    """
    if T.size == 0:
        return 0.0
    T_flat = T.flatten()
    T_flat = T_flat[T_flat > 1e-12]
    return float(-np.sum(T_flat * np.log(T_flat)))


def compute_delta_wasserstein(
    chunk_emb: np.ndarray,
    S_embs: np.ndarray,
    sub_query_embs: np.ndarray,
    query_emb: Optional[np.ndarray] = None,
    ot_reg: float = 0.01,
    numIterMax: int = 100,
) -> float:
    """
    计算加入 chunk_i 后的 Sinkhorn Wasserstein 距离下降量（ΔW）。

    ΔW = W_sinkhorn(P_Q, Q_S) - W_sinkhorn(P_Q, Q_{S∪chunk_i})

    Parameters
    ----------
    chunk_emb      : (d,)   候选 chunk 的 embedding
    S_embs         : (k, d) 已选集合；k=0 时传入 shape (0,d)
    sub_query_embs : (m, d) query 子需求分布（P_Q）
    query_emb      : (d,) | None  用于计算 Q_S 权重（∝ cos(s_j, Q)）
    ot_reg         : float  Sinkhorn 正则化系数
    numIterMax     : int    Sinkhorn 最大迭代次数

    Returns
    -------
    float  正值有益，负值有害
    """
    chunk_emb = chunk_emb.reshape(1, -1)  # (1, d)
    d = chunk_emb.shape[-1]

    if S_embs is None or len(S_embs) == 0:
        S_embs = np.empty((0, d), dtype=np.float32)
    else:
        S_embs = np.array(S_embs, dtype=np.float32)

    P = sub_query_embs  # query 需求分布

    # ── 计算 Q_S 的余弦权重 ──────────────────────────────────────
    def _cosine_weights(embs: np.ndarray) -> Optional[np.ndarray]:
        """权重 = (1 + cos(s_j, Q)) / 2 ∈ [0,1]，保证非零，避免权重全零导致 ΔW 恒为 0。"""
        if query_emb is None or len(embs) == 0:
            return None
        q = query_emb.reshape(1, -1).astype(np.float64)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        e = embs.astype(np.float64)
        e_norm = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)
        cos = (e_norm @ q_norm.T).flatten()   # (k,) in [-1, 1]
        return (cos + 1.0) / 2.0              # (k,) in [0, 1], always positive

    # W_before：S 为空时用大常数占位
    if len(S_embs) == 0:
        w_before = 1e6
    else:
        w_q = _cosine_weights(S_embs)
        w_before, _ = sinkhorn_wasserstein(P, S_embs, weights_Q=w_q,
                                           reg=ot_reg, numIterMax=numIterMax)

    # W_after：S ∪ {chunk_i}
    if len(S_embs) == 0:
        S_new = chunk_emb.astype(np.float32)
    else:
        S_new = np.vstack([S_embs, chunk_emb.astype(np.float32)])

    w_q_new = _cosine_weights(S_new)
    w_after, _ = sinkhorn_wasserstein(P, S_new, weights_Q=w_q_new,
                                      reg=ot_reg, numIterMax=numIterMax)

    return float(w_before - w_after)


def compute_delta_wasserstein_with_entropy(
    chunk_emb: np.ndarray,
    S_embs: np.ndarray,
    sub_query_embs: np.ndarray,
    query_emb: Optional[np.ndarray] = None,
    ot_reg: float = 0.01,
    numIterMax: int = 100,
) -> Tuple[float, float]:
    """
    compute_delta_wasserstein 的扩展版本，同时返回传输计划熵（用于退化检测）。

    Returns
    -------
    (delta_w, entropy_after)
    """
    chunk_emb = chunk_emb.reshape(1, -1)
    d = chunk_emb.shape[-1]

    if S_embs is None or len(S_embs) == 0:
        S_embs = np.empty((0, d), dtype=np.float32)
    else:
        S_embs = np.array(S_embs, dtype=np.float32)

    P = sub_query_embs

    def _cosine_weights(embs: np.ndarray) -> Optional[np.ndarray]:
        if query_emb is None or len(embs) == 0:
            return None
        q = query_emb.reshape(1, -1).astype(np.float64)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        e = embs.astype(np.float64)
        e_norm = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)
        cos = (e_norm @ q_norm.T).flatten()
        return (cos + 1.0) / 2.0  # shift to [0,1], always positive

    if len(S_embs) == 0:
        w_before = 1e6
    else:
        w_q = _cosine_weights(S_embs)
        w_before, _ = sinkhorn_wasserstein(P, S_embs, weights_Q=w_q,
                                           reg=ot_reg, numIterMax=numIterMax)

    if len(S_embs) == 0:
        S_new = chunk_emb.astype(np.float32)
    else:
        S_new = np.vstack([S_embs, chunk_emb.astype(np.float32)])

    w_q_new = _cosine_weights(S_new)
    w_after, T = sinkhorn_wasserstein(P, S_new, weights_Q=w_q_new,
                                      reg=ot_reg, numIterMax=numIterMax)
    entropy = transport_plan_entropy(T)
    return float(w_before - w_after), entropy
