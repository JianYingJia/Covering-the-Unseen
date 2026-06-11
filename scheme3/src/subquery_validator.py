r"""
subquery_validator.py
=====================
子查询质量反向验证模块。

设计原理
--------
给定初始检索候选集 C_200（含 topk=200 个候选块的 FAISS 全局索引），
以及 m 个子查询的嵌入，对每个子查询 q_j 独立检索 topk_validate=20 个结果 R_j：

  Overlap(q_j) = |R_j ∩ C_200| / topk_validate
  Novelty(q_j) = |R_j \ union_{k!=j} R_k| / |R_j|
  Quality(q_j) = Overlap^alpha * Novelty^beta
  if Quality(q_j) < drop_threshold:  Quality(q_j) = 0

最终返回归一化权重 quality_scores (m,)，供 DemandDistribution._compute_likelihood 使用：
  L_i = sum_j quality_scores_j * cos(c_i, q_j)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Set

import numpy as np

if TYPE_CHECKING:
    from src.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class SubqueryValidationResult:
    quality_scores: np.ndarray    # shape (m,)，归一化后的质量权重，sum=1（若全为 0 则均匀分配）
    overlap_scores: np.ndarray    # shape (m,)，Overlap_j
    novelty_scores: np.ndarray    # shape (m,)，Novelty_j
    raw_quality: np.ndarray       # shape (m,)，未归一化的 Quality_j（drop 前）
    dropped_indices: List[int]    # quality < drop_threshold 的子查询下标


class SubqueryValidator:
    """
    利用检索器对子查询做反向验证，过滤低质量子查询并输出质量权重。

    Parameters
    ----------
    config: dict
        topk_validate:   每个子查询检索的候选数，默认 20
        overlap_threshold: 保留时 Overlap 下界（当前未强制，通过 drop_threshold 控制）
        drop_threshold:  Quality 低于此值则置为 0，默认 0.05
        quality_alpha:   Overlap 指数，默认 1.0
        quality_beta:    Novelty 指数，默认 1.0
    retriever: Retriever
        提供 search_by_embedding() 接口
    """

    def __init__(self, config: dict, retriever: "Retriever"):
        self.topk_validate  = config.get("topk_validate", 20)
        self.drop_threshold = config.get("drop_threshold", 0.05)
        self.alpha          = config.get("quality_alpha", 1.0)
        self.beta           = config.get("quality_beta", 1.0)
        self.retriever      = retriever

    # ─────────────────────────────────────────────────────────────────────────
    # 对外接口
    # ─────────────────────────────────────────────────────────────────────────

    def validate(
        self,
        subquery_embeddings: np.ndarray,
        candidate_faiss_indices: np.ndarray,
    ) -> SubqueryValidationResult:
        """
        对子查询做质量验证。

        Args:
            subquery_embeddings:    shape (m, d)，L2 归一化的子查询嵌入
            candidate_faiss_indices: shape (K,)，初始候选集的 FAISS 全局索引

        Returns:
            SubqueryValidationResult
        """
        m = subquery_embeddings.shape[0]
        candidate_set: Set[int] = set(candidate_faiss_indices.tolist())

        # ── 批量检索每个子查询的 topk_validate 结果 ──────────────────────────
        _, indices_2d = self.retriever.search_by_embedding(
            subquery_embeddings, self.topk_validate
        )
        # indices_2d: (m, topk_validate)

        # ── 计算每个子查询的检索集合 R_j ──────────────────────────────────────
        retrieval_sets: List[Set[int]] = []
        for j in range(m):
            valid_idx = [int(i) for i in indices_2d[j] if i >= 0]
            retrieval_sets.append(set(valid_idx))

        # ── Overlap ───────────────────────────────────────────────────────────
        overlap_scores = np.zeros(m, dtype=np.float32)
        for j in range(m):
            rj = retrieval_sets[j]
            if len(rj) == 0:
                overlap_scores[j] = 0.0
            else:
                overlap_scores[j] = len(rj & candidate_set) / self.topk_validate

        # ── Novelty（每个 R_j 相对于其余所有子查询检索集的并集）────────────────
        novelty_scores = np.zeros(m, dtype=np.float32)
        for j in range(m):
            rj = retrieval_sets[j]
            if len(rj) == 0:
                novelty_scores[j] = 0.0
                continue
            union_others: Set[int] = set()
            for k in range(m):
                if k != j:
                    union_others |= retrieval_sets[k]
            unique = rj - union_others
            novelty_scores[j] = len(unique) / len(rj)

        # ── Quality = Overlap^α × Novelty^β，低于阈值置 0 ───────────────────
        raw_quality = (
            np.power(np.clip(overlap_scores, 0.0, 1.0), self.alpha)
            * np.power(np.clip(novelty_scores, 0.0, 1.0), self.beta)
        )
        quality = raw_quality.copy()
        dropped_indices = [j for j in range(m) if quality[j] < self.drop_threshold]
        for j in dropped_indices:
            quality[j] = 0.0

        # ── 归一化 ────────────────────────────────────────────────────────────
        total = quality.sum()
        if total < 1e-12:
            # 全部被过滤：退化为均匀权重
            logger.warning(
                "[SubqueryValidator] All subqueries dropped (quality < threshold). "
                "Falling back to uniform weights."
            )
            quality_scores = np.full(m, 1.0 / m, dtype=np.float32)
        else:
            quality_scores = (quality / total).astype(np.float32)

        logger.info(
            f"[SubqueryValidator] m={m}, dropped={len(dropped_indices)}, "
            f"overlap_mean={overlap_scores.mean():.3f}, "
            f"novelty_mean={novelty_scores.mean():.3f}"
        )

        return SubqueryValidationResult(
            quality_scores=quality_scores,
            overlap_scores=overlap_scores,
            novelty_scores=novelty_scores,
            raw_quality=raw_quality,
            dropped_indices=dropped_indices,
        )
