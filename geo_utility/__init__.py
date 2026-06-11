"""
geo_utility — Training-free geometric chunk utility scoring for RAG-CSM — v3

v3 核心公式：
  方案 A（完整几何方法）：
    MU(chunk_i | S, Q) = (1 - max_{s∈S} cos(c_i, s)) × ΔW_sinkhorn(c_i | S, Q)
    第一步（S=∅）：直接选 argmax cos(c_i, Q)

  方案 B（简化几何方法）：
    MU_simple = max(cos(c_i,Q), max_{q∈SubQ*} cos(c_i,q)) × min_{s∈S}(1-cos(c_i,s))

v3 变化：
  - 完全放弃 ID_gain（k≤5 时数学上不满足 MLE 条件）
  - CKA → max-cosine（S=1 时 CKA 退化为 0）
  - 两阶段子查询生成（LLM 生成 2m + 贪心筛选 m）
  - Sinkhorn OT + 余弦权重 Q_S
"""

from geo_utility.optimal_transport import compute_delta_wasserstein, sinkhorn_wasserstein
from geo_utility._sinkhorn_core import compute_delta_w_coverage
from geo_utility.geo_scorer import GeoUtilityScorer
from geo_utility.demand_proxy import (
    reverse_validation_weights,
    build_demand_proxy,
    subquery_likelihood,
)
from geo_utility.query_decomposer import (
    generate_diverse_subqueries_twostage,
    decompose_query_retrieval,
    SubQueryEmbeddingCache,
)

# 论文命名别名：代码包名 geo_utility 对应论文中的 GeoRAG。
# GeoRAGScorer 与 GeoUtilityScorer 为同一实现。
GeoRAGScorer = GeoUtilityScorer

__all__ = [
    "GeoUtilityScorer",
    "GeoRAGScorer",
    "compute_delta_wasserstein",
    "compute_delta_w_coverage",
    "sinkhorn_wasserstein",
    "reverse_validation_weights",
    "build_demand_proxy",
    "subquery_likelihood",
    "generate_diverse_subqueries_twostage",
    "decompose_query_retrieval",
    "SubQueryEmbeddingCache",
]
