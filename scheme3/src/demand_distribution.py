"""
demand_distribution.py
======================
核心模块：贝叶斯校正后验需求分布 P_Q^post 构建。

三步流程：
  Step 1 — 先验：检索得分 softmax 归一化 → r_i
  Step 2 — 似然：候选块对子查询集合的平均余弦相似度 → L_i
  Step 3 — 后验：r_i^alpha × L_i^beta 归一化 → w_i
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

logger = logging.getLogger(__name__)


@dataclass
class DemandDistributionResult:
    weights: np.ndarray        # shape (K,)，后验概率权重，sum=1
    prior_weights: np.ndarray  # shape (K,)，先验权重（用于消融）
    likelihood: np.ndarray     # shape (K,)，似然值（用于消融）
    support: np.ndarray        # shape (K, d)，支撑点嵌入（即候选块嵌入）


class DemandDistribution:
    """
    贝叶斯校正需求分布构建器。

    后验公式：
        w_i ∝ r_i^alpha × L_i^beta

    其中：
        r_i = softmax(retrieval_scores)[i]        （先验）
        L_i = mean_j clip(cos(c_i, q_j), 0, 1)   （似然）
    """

    def __init__(self, config: dict):
        self.alpha = config.get("prior_weight", 1.0)
        self.beta  = config.get("likelihood_weight", 1.0)

    def build(
        self,
        candidate_embeddings: np.ndarray,   # shape (K, d)
        retrieval_scores: np.ndarray,        # shape (K,)
        subquery_embeddings: np.ndarray,     # shape (m, d)
        alpha: float = None,
        beta: float = None,
        quality_weights: np.ndarray = None, # shape (m,)，子查询质量权重（反向验证输出）
    ) -> DemandDistributionResult:
        """
        三步构建后验需求分布。

        Args:
            candidate_embeddings: L2 归一化的候选块嵌入，shape (K, d)
            retrieval_scores:     余弦相似度检索得分，shape (K,)
            subquery_embeddings:  L2 归一化的子查询嵌入，shape (m, d)
            alpha:                先验权重系数（覆盖 config 值）
            beta:                 似然权重系数（覆盖 config 值）
            quality_weights:      子查询质量权重（来自 SubqueryValidator），shape (m,)，
                                  sum=1；若为 None 则使用均匀平均

        Returns:
            DemandDistributionResult
        """
        alpha = alpha if alpha is not None else self.alpha
        beta  = beta  if beta  is not None else self.beta

        prior      = self._compute_prior(retrieval_scores)
        likelihood = self._compute_likelihood(
            candidate_embeddings, subquery_embeddings, quality_weights
        )
        weights    = self._compute_posterior(prior, likelihood, alpha, beta)

        return DemandDistributionResult(
            weights=weights,
            prior_weights=prior,
            likelihood=likelihood,
            support=candidate_embeddings,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 三步计算
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_prior(self, retrieval_scores: np.ndarray) -> np.ndarray:
        """
        先验：对检索得分做 softmax 归一化。

        r_i = exp(score_i) / sum(exp(score_j))

        使用 scipy.special.softmax（数值稳定，自动减去 max）。

        Returns:
            shape (K,)，sum=1，所有元素 > 0
        """
        return softmax(retrieval_scores.astype(np.float64)).astype(np.float32)

    def _compute_likelihood(
        self,
        candidate_embeddings: np.ndarray,           # shape (K, d)
        subquery_embeddings: np.ndarray,            # shape (m, d)
        quality_weights: np.ndarray = None,         # shape (m,)，sum=1
    ) -> np.ndarray:
        """
        似然：每个候选块对子查询集合的（质量加权）余弦相似度。

        无质量权重时（均匀平均）：
            L_i = mean_j cos(c_i, q_j)

        有质量权重时（质量加权平均，来自反向验证）：
            L_i = Σ_j quality_j × cos(c_i, q_j)   （quality_weights 已归一化 sum=1）

        实现：矩阵乘法（向量已 L2 归一化，内积 = 余弦相似度）
          cos_matrix = candidate_embeddings @ subquery_embeddings.T  # (K, m)

        负余弦 clip 至 0：语义不相关的方向不应获得负似然。

        Returns:
            shape (K,)，range [0, 1]
        """
        cos_matrix = (
            candidate_embeddings.astype(np.float64)
            @ subquery_embeddings.T.astype(np.float64)
        )  # (K, m)

        if quality_weights is not None:
            w = quality_weights.astype(np.float64)
            # 确保归一化
            w_sum = w.sum()
            if w_sum > 1e-12:
                w = w / w_sum
            else:
                w = np.ones(cos_matrix.shape[1]) / cos_matrix.shape[1]
            L = cos_matrix @ w  # (K,)
        else:
            L = cos_matrix.mean(axis=1)  # (K,)

        return np.clip(L, 0.0, 1.0).astype(np.float32)

    def _compute_posterior(
        self,
        prior: np.ndarray,       # shape (K,)
        likelihood: np.ndarray,  # shape (K,)
        alpha: float,
        beta: float,
    ) -> np.ndarray:
        """
        后验：r^alpha × L^beta，归一化为概率分布。

        w_i = (r_i^alpha × L_i^beta) / sum_j(r_j^alpha × L_j^beta)

        数值稳定性处理：
          - nan / inf → 0
          - sum ≈ 0（极端情况）→ 均匀分布

        Returns:
            shape (K,)，sum=1，所有元素 >= 0
        """
        # 防止 0^0 = 1 的语义歧义：alpha=0 时先验退化为 1（均匀）
        prior_term = np.where(alpha == 0, 1.0, np.power(np.clip(prior, 1e-30, None), alpha))
        like_term  = np.where(beta  == 0, 1.0, np.power(np.clip(likelihood, 1e-30, None), beta))

        raw = prior_term * like_term
        raw = np.where(np.isfinite(raw), raw, 0.0)  # nan / inf → 0
        raw = np.clip(raw, 0.0, None)

        total = raw.sum()
        if total < 1e-12:
            logger.warning(
                "[DemandDist] Posterior total ≈ 0; falling back to uniform distribution."
            )
            return np.ones(len(prior), dtype=np.float32) / len(prior)

        return (raw / total).astype(np.float32)
