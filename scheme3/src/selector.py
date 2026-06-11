"""
selector.py
===========
贪心选择模块：给定后验需求分布和候选集，贪心选出 k 个 chunk。

MU(c_i | S, Q) = NonRedundancy(c_i, S) × ΔW(c_i, S, P_post)

其中：
    NonRedundancy = 1 - max_{s in S} cos(c_i, s)
    ΔW = W1(P_post, Q_S) - W1(P_post, Q_{S ∪ {c_i}})
    W1 由 Sinkhorn 近似（POT 库），距离矩阵用欧氏距离
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import ot

from src.demand_distribution import DemandDistributionResult

logger = logging.getLogger(__name__)


@dataclass
class SelectionResult:
    selected_indices: List[int]         # 选中的候选块索引，长度 = budget
    selected_texts: List[str]           # 选中的候选块文本
    mu_scores: List[float]              # 每轮选中块的 MU 分数（含冷启动）
    per_round_stats: List[Dict] = field(default_factory=list)  # 每轮调试信息


class Selector:
    """
    贪心上下文块选择器。

    第 1 轮（冷启动）：直接选余弦相似度最大的 chunk，跳过 Sinkhorn。
    后续轮次：计算每个候选的 MU = NonRedundancy × ΔW，选 MU 最大者。

    Args:
        config: selector 配置块
    """

    def __init__(self, config: dict):
        self.budget         = config["budget"]
        self.cold_start     = config.get("cold_start", 1)
        self.sinkhorn_reg   = config.get("sinkhorn_reg", 0.01)
        self.sinkhorn_iter  = config.get("sinkhorn_max_iter", 100)
        self.normalize_mu   = config.get("normalize_mu", True)

    # ─────────────────────────────────────────────────────────────────────────
    # 主接口
    # ─────────────────────────────────────────────────────────────────────────

    def select(
        self,
        candidate_texts: List[str],
        candidate_embeddings: np.ndarray,   # shape (K, d)
        query_embedding: np.ndarray,        # shape (d,)
        demand_dist: DemandDistributionResult,
    ) -> SelectionResult:
        """
        贪心选择主流程。

        Args:
            candidate_texts:      候选块文本列表，长度 K
            candidate_embeddings: L2 归一化候选块嵌入，shape (K, d)
            query_embedding:      L2 归一化 Query 嵌入，shape (d,)
            demand_dist:          后验需求分布

        Returns:
            SelectionResult
        """
        K = len(candidate_texts)
        assert K == len(candidate_embeddings), "候选块数量与嵌入数量不一致"
        assert K > 0, "候选集不能为空"

        # 预计算候选间余弦矩阵（避免循环内重复计算）
        cos_matrix   = candidate_embeddings @ candidate_embeddings.T  # (K, K)
        cos_to_query = candidate_embeddings @ query_embedding          # (K,)

        selected_indices: List[int] = []
        mu_scores:        List[float] = []
        per_round_stats:  List[Dict] = []

        # ── 冷启动：直接选余弦最大的 chunk ──────────────────────────────────
        remaining_all = list(range(K))
        for _ in range(min(self.cold_start, self.budget)):
            remaining = [i for i in remaining_all if i not in selected_indices]
            if not remaining:
                break
            best = remaining[int(np.argmax(cos_to_query[remaining]))]
            selected_indices.append(best)
            mu_scores.append(float(cos_to_query[best]))

        # ── 几何贪心选择 ─────────────────────────────────────────────────────
        while len(selected_indices) < self.budget:
            remaining = [i for i in remaining_all if i not in selected_indices]
            if not remaining:
                break

            # 当前 Q_S 的权重和支撑点
            qs_weights, qs_support = self._build_qs(
                selected_indices, cos_to_query, candidate_embeddings
            )

            # 当前 W1(P_post, Q_S)
            w1_current = self._sinkhorn_w1(
                demand_dist.weights, demand_dist.support,
                qs_weights, qs_support,
            )

            # 对每个剩余候选块计算 MU
            mu_values = np.full(K, -np.inf)
            best_w1_new = None

            for idx in remaining:
                non_red = self._compute_nonredundancy(idx, selected_indices, cos_matrix)

                # 加入 chunk_idx 后的 Q_{S ∪ {c_i}}
                new_qs_w, new_qs_s = self._build_qs(
                    selected_indices + [idx], cos_to_query, candidate_embeddings
                )
                w1_new = self._sinkhorn_w1(
                    demand_dist.weights, demand_dist.support,
                    new_qs_w, new_qs_s,
                )
                delta_w = max(w1_current - w1_new, 0.0)
                mu_values[idx] = non_red * delta_w

            # 每轮归一化（排除未参与评分的已选块，只归一化 remaining 中的）
            remaining_arr = np.array(remaining)
            mu_remaining  = mu_values[remaining_arr]
            max_mu = mu_remaining.max()

            if self.normalize_mu and max_mu > 1e-12:
                mu_values[remaining_arr] = mu_remaining / max_mu

            best_local = int(np.argmax(mu_values[remaining_arr]))
            best = remaining[best_local]
            selected_indices.append(best)
            mu_scores.append(float(mu_values[best]))

            per_round_stats.append({
                "round":        len(selected_indices),
                "selected_idx": best,
                "mu_score":     float(mu_values[best]),
                "w1_before":    float(w1_current),
                "non_redundancy": float(
                    self._compute_nonredundancy(best, selected_indices[:-1], cos_matrix)
                ),
            })

        return SelectionResult(
            selected_indices=selected_indices,
            selected_texts=[candidate_texts[i] for i in selected_indices],
            mu_scores=mu_scores,
            per_round_stats=per_round_stats,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 内部辅助
    # ─────────────────────────────────────────────────────────────────────────

    def _build_qs(
        self,
        selected_indices: List[int],
        cos_to_query: np.ndarray,    # shape (K,)
        candidate_embeddings: np.ndarray,  # shape (K, d)
    ):
        """
        构建当前已选集合 Q_S 的权重和支撑点。

        权重 = cos(s_j, Q) 归一化（负值 clip 为 0，sum=0 则均匀）。

        Returns:
            qs_weights: np.ndarray, shape (|S|,)，sum=1
            qs_support: np.ndarray, shape (|S|, d)
        """
        raw_w = np.clip(cos_to_query[selected_indices], 0.0, None)
        s = raw_w.sum()
        if s < 1e-12:
            n = len(selected_indices)
            qs_weights = np.ones(n, dtype=np.float64) / n
        else:
            qs_weights = (raw_w / s).astype(np.float64)

        qs_support = candidate_embeddings[selected_indices].astype(np.float64)
        return qs_weights, qs_support

    def _compute_nonredundancy(
        self,
        candidate_idx: int,
        selected_indices: List[int],
        cos_matrix: np.ndarray,      # shape (K, K)
    ) -> float:
        """
        计算非冗余度：1 - max_{s in S} cos(c_i, s)

        当 S 为空时返回 1.0（无惩罚）。
        """
        if not selected_indices:
            return 1.0
        max_cos = cos_matrix[candidate_idx, selected_indices].max()
        return float(np.clip(1.0 - max_cos, 0.0, 1.0))

    def _sinkhorn_w1(
        self,
        src_weights: np.ndarray,   # shape (n,)，P_post 权重
        src_support: np.ndarray,   # shape (n, d)，P_post 支撑点
        tgt_weights: np.ndarray,   # shape (m,)，Q_S 权重
        tgt_support: np.ndarray,   # shape (m, d)，Q_S 支撑点
    ) -> float:
        """
        调用 POT 库计算 Sinkhorn 近似 W1 距离。

        距离矩阵：欧氏距离（Wasserstein 在度量空间上定义）。
        归一化距离矩阵可提高数值稳定性。

        Returns:
            标量，近似 W1 距离（>= 0）
        """
        try:
            M = ot.dist(
                src_support.astype(np.float64),
                tgt_support.astype(np.float64),
                metric="euclidean",
            )
            m_max = M.max()
            if m_max > 1e-12:
                M /= m_max  # 归一化到 [0, 1]，提高数值稳定性

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w1 = ot.sinkhorn2(
                    src_weights.astype(np.float64),
                    tgt_weights.astype(np.float64),
                    M.astype(np.float64),
                    reg=self.sinkhorn_reg,
                    numItermax=self.sinkhorn_iter,
                    warn=False,
                    stopThr=1e-9,
                )
            result = float(w1)
            if not np.isfinite(result) or result < 0:
                logger.warning(f"[Selector] Sinkhorn returned invalid value {result}, using 0.")
                return 0.0
            return result

        except Exception as e:
            logger.warning(f"[Selector] Sinkhorn failed ({e}), using 0.")
            return 0.0
