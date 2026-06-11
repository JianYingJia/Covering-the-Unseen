"""
geo_scorer.py
=============
几何效用打分接口 — v3

v3 核心变化（相较于 v1）：
  - 完全放弃 ID_gain（MLE 内在维度在 k≤5 时数学上不适用）
  - 用「最大余弦距离」替代 CKA 作为非冗余度分量（S=1 时 CKA 退化为 0）
  - 引入两阶段子查询生成（LLM + 贪心最大最小余弦距离筛选）
  - Sinkhorn 替代匈牙利算法计算 ΔW（支持非均匀 Q_S 权重）
  - 贪心算法：S 为空时直接按余弦选，后续步骤每轮归一化 MU

核心公式：
  方案 A（完整几何方法）：
    MU(c_i | S, Q) = (1 - max_{s∈S} cos(c_i, s)) × ΔW(c_i | S, Q)
    第一步（S=∅）：直接选 argmax cos(c_i, Q)

  方案 B（简化几何方法）：
    Relevance(c_i)    = max(cos(c_i,Q), max_{q∈SubQ*} cos(c_i,q))
    Diversity(c_i, S) = min_{s∈S}(1 - cos(c_i, s))
    MU_simple         = Relevance × Diversity
    第一步（S=∅）：直接选 argmax Relevance(c_i)
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import numpy as np

from geo_utility._sinkhorn_core import (
    compute_delta_w as compute_delta_wasserstein,
    compute_delta_w_coverage,
)
from geo_utility.demand_proxy import (
    reverse_validation_weights,
    build_demand_proxy,
)
from geo_utility.query_decomposer import (
    generate_diverse_subqueries_twostage,
    decompose_query_retrieval,
    SubQueryEmbeddingCache,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 余弦工具
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    余弦相似度：向量 a (d,) 与矩阵 B (n, d)。

    Returns (n,) ∈ [-1, 1]
    """
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return B_norm @ a_norm


def _cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    余弦相似度矩阵 (m, n)。

    A : (m, d)
    B : (n, d)
    """
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return A_norm @ B_norm.T


# ─────────────────────────────────────────────────────────────────────────────
# GeoUtilityScorer v3
# ─────────────────────────────────────────────────────────────────────────────

class GeoUtilityScorer:
    """
    无需训练的几何效用打分器 — v3

    Parameters
    ----------
    embedding_model
        支持 .encode(texts: List[str]) -> np.ndarray (n, d) 的 embedding 模型。
    plan : str
        "A"  完整几何方法（非冗余度 × ΔW，Sinkhorn）
        "B"  简化几何方法（Relevance × Diversity，无 Sinkhorn）
    ot_mode : str
        子查询来源模式："twostage_llm" | "retrieval" | "single_point"
        "twostage_llm" — 两阶段 LLM 生成（推荐，方案 A 使用）
        "retrieval"    — 检索近似（轻量 fallback，无需 LLM）
        "single_point" — query 视为单点（退化对照组）
    llm
        LLM 对象（.generate([prompt]) -> [str]），ot_mode="twostage_llm" 时必须提供。
    n_generate : int
        Stage 1 生成候选数量（方案 A=20，方案 B=6）
    n_keep : int
        Stage 2 保留数量（方案 A=10，方案 B=3）
    dedup_threshold : float
        退化检验阈值（默认 0.95）
    ot_reg : float
        Sinkhorn 正则化系数（方案 A 使用，建议 0.001~0.1）
    ot_iter : int
        Sinkhorn 最大迭代次数
    selection_threshold : float
        贪心停止阈值（0.0 = 只用 k 控制）
    subquery_cache_dir : str
        子查询 embedding 缓存目录
    """

    def __init__(
        self,
        embedding_model=None,
        plan: str = "A",
        ot_mode: str = "twostage_llm",
        llm=None,
        n_generate: int = 20,
        n_keep: int = 10,
        dedup_threshold: float = 0.95,
        ot_reg: float = 0.01,
        ot_iter: int = 100,
        selection_threshold: float = 0.0,
        subquery_cache_dir: str = "cache/subqueries/",
        # ── GeoRAG 信息需求代理 P_Q（论文忠实路径，方案 A 默认开启）──
        demand_proxy: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
        tau_rv: float = 0.05,
        rv_topk: int = 20,
        # ── 兼容旧参数（v1 → v3 迁移用，自动忽略）──
        use_id: bool = False,
        use_cka: bool = False,
        use_ot: bool = True,
        id_topk: int = 20,
        cka_k_neighbors: int = 10,
        ot_n_subqueries: int = 10,
    ):
        self.embedding_model = embedding_model
        self.plan = plan.upper()
        self.ot_mode = ot_mode
        self.llm = llm
        self.n_generate = n_generate
        self.n_keep = n_keep
        self.dedup_threshold = dedup_threshold
        self.ot_reg = ot_reg
        self.ot_iter = ot_iter
        self.selection_threshold = selection_threshold
        self.subquery_cache_dir = subquery_cache_dir
        # GeoRAG 信息需求代理超参
        self.demand_proxy = demand_proxy
        self.alpha = alpha
        self.beta = beta
        self.tau_rv = tau_rv
        self.rv_topk = rv_topk

        # 旧参数提示
        if use_id:
            logger.warning("ID_gain (use_id=True) is disabled in v3. Ignoring.")
        if use_cka:
            logger.warning("CKA (use_cka=True) is replaced by max-cosine in v3. Ignoring.")

        # LLM 子查询缓存
        if ot_mode == "twostage_llm":
            self._sq_cache = SubQueryEmbeddingCache(subquery_cache_dir)
        else:
            self._sq_cache = None

        # 退化统计
        self._degenerate_count = 0
        self._total_queries = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Embedding 工具
    # ─────────────────────────────────────────────────────────────────────────

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None, \
            "embedding_model must be provided when using text inputs"
        embs = self.embedding_model.encode(texts)
        return np.array(embs, dtype=np.float32)

    # ─────────────────────────────────────────────────────────────────────────
    # 子需求分布
    # ─────────────────────────────────────────────────────────────────────────

    def _get_subquery_embs(
        self,
        query: str,
        query_emb: np.ndarray,
        all_chunk_embs: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """
        根据 ot_mode 返回 query 的子需求 embeddings (m, d) 及退化标志。
        """
        self._total_queries += 1

        if self.ot_mode == "single_point":
            return query_emb.reshape(1, -1), False

        elif self.ot_mode == "retrieval":
            embs = decompose_query_retrieval(
                query_emb, all_chunk_embs, topk=self.n_keep
            )
            return embs, False

        elif self.ot_mode == "twostage_llm":
            # 先尝试缓存
            if self._sq_cache is not None and self._sq_cache.exists(query):
                embs, degen = self._sq_cache.load_with_meta(query)
                if embs is not None:
                    if degen:
                        self._degenerate_count += 1
                    return embs, degen

            # LLM 可用时调用两阶段生成
            if self.llm is not None and self.embedding_model is not None:
                embs, degen = generate_diverse_subqueries_twostage(
                    query=query,
                    llm=self.llm,
                    embedding_model=self.embedding_model,
                    n_generate=self.n_generate,
                    n_keep=self.n_keep,
                    dedup_threshold=self.dedup_threshold,
                    cache_dir_emb=self.subquery_cache_dir,
                )
                if degen:
                    self._degenerate_count += 1
                return embs, degen

            # 降级：检索近似
            logger.warning(
                f"LLM not available for twostage_llm mode. "
                f"Falling back to retrieval for '{query[:40]}...'"
            )
            embs = decompose_query_retrieval(query_emb, all_chunk_embs, topk=self.n_keep)
            return embs, False

        else:
            raise ValueError(f"Unknown ot_mode: {self.ot_mode}")

    # ─────────────────────────────────────────────────────────────────────────
    # 信息需求代理 P_Q（论文 Sec. IV-C，方案 A 使用）
    # ─────────────────────────────────────────────────────────────────────────

    def _build_demand_proxy(
        self,
        cand_embs: np.ndarray,
        query_emb: np.ndarray,
        sub_query_embs: np.ndarray,
        retrieval_scores: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        构造 P_Q = r^α · L^β（含反向验证质量加权）。

        Returns
        -------
        (demand_embs, demand_weights)：方案 A 且 demand_proxy 开启时为
        (cand_embs, P_Q)；否则 (None, None) 以触发旧的 sub_query↔S 路径。
        """
        if self.plan != "A" or not self.demand_proxy:
            return None, None
        if sub_query_embs is None or len(sub_query_embs) == 0:
            return None, None

        # 反向验证质量加权 q̃_j
        sq_weights, _ = reverse_validation_weights(
            sub_query_embs, cand_embs,
            rv_topk=self.rv_topk, tau_rv=self.tau_rv,
        )
        # P_Q = r^α · L^β
        p_q = build_demand_proxy(
            cand_embs=cand_embs,
            query_emb=query_emb,
            subquery_embs=sub_query_embs,
            subquery_weights=sq_weights,
            retrieval_scores=retrieval_scores,
            alpha=self.alpha,
            beta=self.beta,
        )
        return cand_embs, p_q

    # ─────────────────────────────────────────────────────────────────────────
    # 方案 A：完整几何方法（核心）
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_mu_plan_a(
        self,
        cand_embs: np.ndarray,
        S_embs: np.ndarray,
        query_emb: np.ndarray,
        cos_cand_q: np.ndarray,
        cos_mat_cand: np.ndarray,
        sub_query_embs: np.ndarray,
        remaining_indices: List[int],
        demand_embs: Optional[np.ndarray] = None,
        demand_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        方案 A：计算候选集的 MU 分数。

        第一步（S 为空）：直接返回 cos(c_i, Q)
        后续步骤：MU_i = (1 - max_{s∈S} cos(c_i, s)) × ΔW_ε(c_i | S)
                  然后每轮归一化：MU_norm = MU / max(MU)

        当 demand_proxy 开启且提供 (demand_embs, demand_weights=P_Q) 时，ΔW_ε
        严格按论文以 W_ε(P_Q, E_S) 计算（需求锚定）；否则回退到旧的
        sub_query_embs ↔ S 传输。

        Parameters
        ----------
        cand_embs       : (N, d)   所有候选 embeddings
        S_embs          : (k, d)   已选集合 embeddings（k=0 时 shape (0, d)）
        query_emb       : (d,)
        cos_cand_q      : (N,)     所有候选与 Q 的余弦相似度（预计算）
        cos_mat_cand    : (N, N)   候选间余弦相似度矩阵（预计算）
        sub_query_embs  : (m, d)   子查询分布
        remaining_indices: List[int] 当前待选候选的索引

        Returns
        -------
        mu : (|remaining|,) 归一化分数，与 remaining_indices 对应
        """
        k = len(S_embs)

        if k == 0:
            # 第一步：直接按余弦选
            return np.array([cos_cand_q[i] for i in remaining_indices], dtype=np.float64)

        # ── 非冗余度 ──
        # cos_mat_cand[i, j] = cos(c_i, c_j)
        # max_{s∈S} cos(c_i, s)  ← S 的索引由调用方维护在 selected_indices 中
        # 为方便计算，传入已选索引使用 cos_mat_cand[:, selected]
        # 这里直接计算 S_embs 与候选的余弦
        S_embs_f = S_embs.astype(np.float32)
        S_norm = S_embs_f / (np.linalg.norm(S_embs_f, axis=1, keepdims=True) + 1e-10)

        mus = np.zeros(len(remaining_indices), dtype=np.float64)
        for idx_local, i in enumerate(remaining_indices):
            c_norm = cand_embs[i] / (np.linalg.norm(cand_embs[i]) + 1e-10)
            max_cos_to_S = float(np.max(S_norm @ c_norm))
            non_red = max(0.0, 1.0 - max_cos_to_S)

            # ── ΔW（reassignment gate × reclaimed demand mass）──
            if self.demand_proxy and demand_embs is not None and demand_weights is not None:
                # 论文忠实路径：W_ε(P_Q, E_S)
                delta_w = compute_delta_w_coverage(
                    chunk_emb=cand_embs[i],
                    S_embs=S_embs,
                    demand_embs=demand_embs,
                    demand_weights=demand_weights,
                    ot_reg=self.ot_reg,
                    numIterMax=self.ot_iter,
                )
            else:
                # 旧路径：sub_query_embs ↔ S 传输（向后兼容）
                delta_w = compute_delta_wasserstein(
                    chunk_emb=cand_embs[i],
                    S_embs=S_embs,
                    sub_query_embs=sub_query_embs,
                    query_emb=query_emb,
                    ot_reg=self.ot_reg,
                    numIterMax=self.ot_iter,
                )

            mus[idx_local] = non_red * delta_w

        # ── 每轮归一化（按绝对值最大值，保持相对顺序）──
        # 目的：不同轮次分数可比，无需依赖量纲
        abs_max = np.max(np.abs(mus))
        if abs_max > 1e-12:
            mus = mus / abs_max
        return mus

    # ─────────────────────────────────────────────────────────────────────────
    # 方案 B：简化几何方法（核心）
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_mu_plan_b(
        self,
        cand_embs: np.ndarray,
        S_embs: np.ndarray,
        query_emb: np.ndarray,
        cos_cand_q: np.ndarray,
        sub_query_embs: np.ndarray,
        remaining_indices: List[int],
    ) -> np.ndarray:
        """
        方案 B：
          Relevance(c_i) = max(cos(c_i,Q), max_{q∈SubQ*} cos(c_i,q))
          Diversity(c_i, S) = min_{s∈S}(1 - cos(c_i, s))
          MU_simple = Relevance × Diversity
          第一步（S=∅）：只返回 Relevance
        """
        # cos(c_i, subquery) 矩阵
        if len(sub_query_embs) > 0:
            cos_subq = _cosine_matrix(cand_embs, sub_query_embs)  # (N, m)
            max_cos_subq = cos_subq.max(axis=1)   # (N,)
        else:
            max_cos_subq = np.zeros(len(cand_embs))

        # Relevance
        relevance = np.maximum(cos_cand_q, max_cos_subq)   # (N,)

        k = len(S_embs)

        if k == 0:
            return np.array([relevance[i] for i in remaining_indices], dtype=np.float64)

        # Diversity
        S_norm = S_embs / (np.linalg.norm(S_embs, axis=1, keepdims=True) + 1e-10)

        mus = np.zeros(len(remaining_indices), dtype=np.float64)
        for idx_local, i in enumerate(remaining_indices):
            c_norm = cand_embs[i] / (np.linalg.norm(cand_embs[i]) + 1e-10)
            min_dist = float(np.min(1.0 - S_norm @ c_norm))
            diversity = max(0.0, min_dist)
            mus[idx_local] = relevance[i] * diversity

        return mus

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口：贪心选择（embedding 输入版）
    # ─────────────────────────────────────────────────────────────────────────

    def greedy_select_from_embs(
        self,
        query: str,
        candidate_chunks: List[str],
        cand_embs: np.ndarray,
        all_chunk_embs: np.ndarray,
        query_emb: np.ndarray,
        k: Optional[int] = None,
        threshold: float = 0.0,
        retrieval_scores: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        使用预计算 embeddings 的贪心选择版本（Pipeline 中推荐使用）。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        cand_embs        : (N, d)
        all_chunk_embs   : (M, d)
        query_emb        : (d,)
        k                : int | None
        threshold        : float
        retrieval_scores : (N,) | None  候选检索分数，用于 P_Q 的 r_i；
                           None 时退化为 cos(c_i, Q) 的 softmax

        Returns
        -------
        List[str]  按加入顺序的已选 chunk
        """
        if not candidate_chunks:
            return []
        if k is not None and k <= 0:
            return []

        N = len(cand_embs)

        # ── 预计算 ──
        # cos(c_i, Q)
        cos_cand_q = _cosine_sim(query_emb, cand_embs)   # (N,)
        # cos(c_i, c_j)（方案 A 用到，此处预计算以备用）
        # 注意：方案 A 中非冗余度在循环内计算（用 S_embs 与候选的点积）
        # 预计算矩阵不在内层循环里用，仅做文档说明

        # ── 子查询 embedding ──
        sub_query_embs, degenerate = self._get_subquery_embs(
            query, query_emb, all_chunk_embs
        )

        # ── 信息需求代理 P_Q（论文忠实路径，方案 A）──
        demand_embs, demand_weights = self._build_demand_proxy(
            cand_embs, query_emb, sub_query_embs, retrieval_scores
        )

        remaining_indices = list(range(N))
        selected_indices: List[int] = []
        S_embs = np.empty((0, query_emb.shape[-1]), dtype=np.float32)

        while remaining_indices:
            if k is not None and len(selected_indices) >= k:
                break

            # ── 计算当前轮 MU ──
            if self.plan == "A":
                mus = self._compute_mu_plan_a(
                    cand_embs, S_embs, query_emb,
                    cos_cand_q, None, sub_query_embs, remaining_indices,
                    demand_embs=demand_embs, demand_weights=demand_weights,
                )
            else:  # Plan B
                mus = self._compute_mu_plan_b(
                    cand_embs, S_embs, query_emb,
                    cos_cand_q, sub_query_embs, remaining_indices
                )

            best_local = int(np.argmax(mus))
            best_score = float(mus[best_local])
            best_global = remaining_indices[best_local]

            # 仅在 threshold > 0 时才提前停止（方案 A 建议 threshold=0.0）
            if threshold > 1e-12 and best_score < threshold:
                break

            selected_indices.append(best_global)
            remaining_indices.remove(best_global)
            S_embs = cand_embs[selected_indices]

        return [candidate_chunks[i] for i in selected_indices]

    def greedy_select(
        self,
        query: str,
        candidate_chunks: List[str],
        k: Optional[int] = None,
        threshold: float = 0.0,
        retrieval_scores: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        贪心选择（文本输入版）。

        内部自动编码，适合调试；Pipeline 中请使用 greedy_select_from_embs。
        retrieval_scores 可选，用于构造 P_Q 的检索 prior r_i。
        """
        if not candidate_chunks:
            return []

        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        all_chunk_embs = cand_embs

        return self.greedy_select_from_embs(
            query=query,
            candidate_chunks=candidate_chunks,
            cand_embs=cand_embs,
            all_chunk_embs=all_chunk_embs,
            query_emb=query_emb,
            k=k,
            threshold=threshold,
            retrieval_scores=retrieval_scores,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口：批量打分（与 CSM 接口兼容）
    # ─────────────────────────────────────────────────────────────────────────

    def score_chunks_from_embs(
        self,
        query: str,
        query_emb: np.ndarray,
        cand_embs: np.ndarray,
        all_chunk_embs: np.ndarray,
        S_embs: Optional[np.ndarray] = None,
        retrieval_scores: Optional[np.ndarray] = None,
    ) -> List[float]:
        """
        使用预计算 embeddings 对所有候选打分（一次性，非贪心）。
        """
        if S_embs is None:
            S_embs = np.empty((0, query_emb.shape[-1]), dtype=np.float32)

        sub_query_embs, _ = self._get_subquery_embs(query, query_emb, all_chunk_embs)
        cos_cand_q = _cosine_sim(query_emb, cand_embs)
        remaining = list(range(len(cand_embs)))

        if self.plan == "A":
            demand_embs, demand_weights = self._build_demand_proxy(
                cand_embs, query_emb, sub_query_embs, retrieval_scores
            )
            mus = self._compute_mu_plan_a(
                cand_embs, S_embs, query_emb,
                cos_cand_q, None, sub_query_embs, remaining,
                demand_embs=demand_embs, demand_weights=demand_weights,
            )
        else:
            mus = self._compute_mu_plan_b(
                cand_embs, S_embs, query_emb,
                cos_cand_q, sub_query_embs, remaining
            )

        return mus.tolist()

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        selected_chunks: Optional[List[str]] = None,
    ) -> List[float]:
        """文本输入版批量打分（接口兼容）。"""
        if selected_chunks is None:
            selected_chunks = []

        query_emb = self._encode([query])[0]
        cand_embs = self._encode(candidate_chunks)
        S_embs = (self._encode(selected_chunks)
                  if selected_chunks
                  else np.empty((0, query_emb.shape[-1]), dtype=np.float32))

        return self.score_chunks_from_embs(
            query=query,
            query_emb=query_emb,
            cand_embs=cand_embs,
            all_chunk_embs=cand_embs,
            S_embs=S_embs,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 统计报告
    # ─────────────────────────────────────────────────────────────────────────

    def degenerate_rate(self) -> float:
        """返回子查询分布退化率（退化 query 数 / 总 query 数）。"""
        if self._total_queries == 0:
            return 0.0
        return self._degenerate_count / self._total_queries

    def reset_stats(self) -> None:
        self._degenerate_count = 0
        self._total_queries = 0
