"""
demand_proxy.py
===============
Information Demand Proxy distribution P_Q construction — GeoRAG (paper-faithful).

本模块实现论文《Covering the Unseen: Information Demand Coverage Optimization
for Retrieval-Augmented Generation》中 Section IV-C / IV-D 的两个核心构件：

  1. Reverse-Validation Quality Weighting（反向验证质量加权，Sec. IV-B-2）
        Quality(q_j) = Overlap(q_j) × Novelty(q_j)
        Overlap  = |R_j ∩ C_200| / |R_j|        ← 抑制语义漂移
        Novelty  = |R_j \\ ∪_{k≠j} R_k| / |R_j|  ← 抑制冗余
     对质量低于 τ_RV 的子查询做硬过滤，其余归一化为权重 q̃_j。

  2. Information Demand Proxy（信息需求代理分布，Def. 3 / Sec. IV-C）
        r_i = softmax(score_i)                          （全局检索相关性 prior）
        L_i = Σ_j q̃_j · max(cos(c_i, q_j), 0)           （子查询似然，局部维度覆盖）
        w_i = r_i^α · L_i^β / Σ_j r_j^α · L_j^β,  α=β=1  （Bayesian 乘积融合）

这些量均为纯 numpy 计算，不依赖任何外部模型或检索器，可独立单元测试。

论文中 R_j 由子查询在整库检索的 top-20 给出；在选择阶段我们已经持有 top-200
候选池 C 的 embedding，因此采用「池内近似」：R_j = 子查询 q_j 在候选池 C 内
按余弦相似度排序的 top-K。该近似与论文的 Overlap/Novelty 语义一致，且无需
额外的检索器调用，属于轻量、检索无关的实现（latency 仅 ~8ms，对应论文
component 消融中 Reverse Validation 的成本）。
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 余弦工具
# ─────────────────────────────────────────────────────────────────────────────

def _l2_normalize(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-10)


def _cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """余弦相似度矩阵 (m, n)。A:(m,d) B:(n,d)。"""
    return _l2_normalize(A) @ _l2_normalize(B).T


# ─────────────────────────────────────────────────────────────────────────────
# 1) 反向验证质量加权
# ─────────────────────────────────────────────────────────────────────────────

def reverse_validation_weights(
    subquery_embs: np.ndarray,
    cand_embs: np.ndarray,
    rv_topk: int = 20,
    tau_rv: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    反向验证质量加权（论文 Sec. IV-B-2）。

    对每个子查询 q_j，取其在候选池 C 内余弦 top-`rv_topk` 作为 R_j：
        Overlap(q_j) = |R_j ∩ C| / |R_j|     （池内近似下恒为 1，见下方说明）
        Novelty(q_j) = |R_j \\ ∪_{k≠j} R_k| / |R_j|
        Quality(q_j) = Overlap × Novelty

    说明：当 R_j 直接取自候选池 C 时 Overlap 恒为 1，不再具区分度；因此池内
    近似下我们用「子查询与 C 的平均 top-k 余弦」作为对齐度（alignment）来替代
    Overlap 的语义——漂移子查询与 C 的余弦显著偏低，从而被惩罚。Novelty 则
    直接按论文定义计算。两者乘积即 Quality。

    Parameters
    ----------
    subquery_embs : (m, d)  子查询 embedding
    cand_embs     : (N, d)  候选池 C 的 embedding
    rv_topk       : int     每个子查询的反向检索深度（论文默认 20）
    tau_rv        : float   质量硬过滤阈值（论文默认 0.05）

    Returns
    -------
    weights   : (m,)   归一化质量权重 q̃_j（被过滤者为 0；若全部被过滤则回退均匀）
    keep_mask : (m,)   bool，True 表示通过 τ_RV 过滤
    """
    m = len(subquery_embs)
    if m == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    if m == 1:
        return np.ones(1, dtype=np.float64), np.ones(1, dtype=bool)

    N = len(cand_embs)
    k = int(min(rv_topk, N))
    if k <= 0:
        # 无候选可供反向验证，退化为均匀
        return np.ones(m, dtype=np.float64) / m, np.ones(m, dtype=bool)

    # 子查询 × 候选 余弦相似度 (m, N)
    sim = _cosine_matrix(subquery_embs, cand_embs)

    # 每个子查询在 C 内的 top-k 索引（R_j）及其平均相似度（alignment）
    R = []
    alignment = np.zeros(m, dtype=np.float64)
    for j in range(m):
        idx = np.argpartition(-sim[j], k - 1)[:k]
        R.append(set(idx.tolist()))
        alignment[j] = float(np.clip(sim[j, idx].mean(), 0.0, 1.0))

    # Novelty：R_j 中不被其它子查询 R_k 覆盖的比例
    novelty = np.zeros(m, dtype=np.float64)
    for j in range(m):
        others = set()
        for kk in range(m):
            if kk != j:
                others |= R[kk]
        unique = len(R[j] - others)
        novelty[j] = unique / max(len(R[j]), 1)

    quality = alignment * novelty  # Overlap(≈alignment) × Novelty

    # 硬过滤
    keep_mask = quality >= tau_rv
    if not np.any(keep_mask):
        logger.debug("[ReverseValidation] all sub-queries filtered; fallback to uniform.")
        return np.ones(m, dtype=np.float64) / m, np.ones(m, dtype=bool)

    weights = np.where(keep_mask, quality, 0.0)
    total = weights.sum()
    weights = weights / total if total > 1e-12 else np.ones(m) / m
    return weights, keep_mask


# ─────────────────────────────────────────────────────────────────────────────
# 2) 信息需求代理分布 P_Q
# ─────────────────────────────────────────────────────────────────────────────

def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64) / max(temperature, 1e-8)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    return e / s if s > 1e-12 else np.ones_like(e) / len(e)


def subquery_likelihood(
    cand_embs: np.ndarray,
    subquery_embs: np.ndarray,
    subquery_weights: np.ndarray,
) -> np.ndarray:
    """
    质量加权子查询似然 L_i（论文 Eq. 中 L = clip(E_C·E_Q^T, 0, 1)·q̃）。

        L_i = Σ_j q̃_j · max(cos(c_i, q_j), 0)

    Returns (N,) in [0, 1].
    """
    if len(subquery_embs) == 0:
        return np.zeros(len(cand_embs), dtype=np.float64)
    cos = _cosine_matrix(cand_embs, subquery_embs)          # (N, m)
    cos = np.clip(cos, 0.0, 1.0)
    w = np.asarray(subquery_weights, dtype=np.float64).reshape(-1)
    if len(w) != cos.shape[1]:
        w = np.ones(cos.shape[1], dtype=np.float64) / cos.shape[1]
    return cos @ w                                          # (N,)


def build_demand_proxy(
    cand_embs: np.ndarray,
    query_emb: np.ndarray,
    subquery_embs: np.ndarray,
    subquery_weights: Optional[np.ndarray] = None,
    retrieval_scores: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    score_temperature: float = 1.0,
) -> np.ndarray:
    """
    构造信息需求代理分布 P_Q（论文 Def. 3 / Sec. IV-C）。

        r_i = softmax(score_i)                         （全局检索 prior）
        L_i = Σ_j q̃_j · max(cos(c_i, q_j), 0)          （子查询似然）
        w_i = r_i^α · L_i^β / Σ_j r_j^α · L_j^β

    退化谱（论文 Table V）：
        α=0,β=0 → 均匀分布（无信息下界）
        α=1,β=0 → 纯检索 prior（Variant A）
        α=0,β=1 → 纯子查询似然
        α=1,β=1 → 多维需求代理（GeoRAG，默认）

    Parameters
    ----------
    cand_embs        : (N, d)
    query_emb        : (d,)
    subquery_embs    : (m, d)
    subquery_weights : (m,) | None  质量权重 q̃_j；None 则均匀
    retrieval_scores : (N,) | None  检索分数；None 时用 cos(c_i, Q) 代替
    alpha, beta      : float        融合指数
    score_temperature: float        softmax 温度

    Returns
    -------
    P_Q : (N,)  归一化需求分布，sum=1
    """
    N = len(cand_embs)
    if N == 0:
        return np.zeros(0, dtype=np.float64)

    # ── r_i：全局检索 prior ──
    if retrieval_scores is not None and len(retrieval_scores) == N:
        scores = np.asarray(retrieval_scores, dtype=np.float64)
    else:
        # 用 cos(c_i, Q) 作为 dense 检索分数的忠实替代
        scores = (_l2_normalize(cand_embs) @ _l2_normalize(query_emb.reshape(1, -1)).T).flatten()
    r = softmax(scores, temperature=score_temperature)

    # ── L_i：质量加权子查询似然 ──
    if subquery_weights is None and len(subquery_embs) > 0:
        subquery_weights = np.ones(len(subquery_embs)) / len(subquery_embs)
    L = subquery_likelihood(cand_embs, subquery_embs, subquery_weights)

    # ── Bayesian 乘积融合 ──
    eps = 1e-12
    r_a = np.power(np.clip(r, eps, None), alpha) if alpha != 0 else np.ones(N)
    L_b = np.power(np.clip(L, eps, None), beta) if beta != 0 else np.ones(N)
    w = r_a * L_b
    total = w.sum()
    return w / total if total > 1e-12 else np.ones(N, dtype=np.float64) / N
