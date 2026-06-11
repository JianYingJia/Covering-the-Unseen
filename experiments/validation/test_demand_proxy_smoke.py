"""
test_demand_proxy_smoke.py
==========================
纯 numpy 冒烟测试：验证 GeoRAG 论文忠实路径的三个核心构件可正常运行，
且在合成的「双峰需求」场景下表现出预期的覆盖行为。不依赖任何模型/检索器/GPU。

运行：
    python experiments/validation/test_demand_proxy_smoke.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geo_utility.demand_proxy import (
    reverse_validation_weights,
    build_demand_proxy,
    subquery_likelihood,
)
from geo_utility._sinkhorn_core import compute_delta_w_coverage
from geo_utility.geo_scorer import GeoUtilityScorer


def _make_bimodal(d=16, n_per_peak=8, seed=0):
    """构造一个双峰候选池：Peak A 靠近 query，Peak B 远离 query。"""
    rng = np.random.default_rng(seed)
    qa = np.zeros(d); qa[0] = 1.0           # query 方向
    pb = np.zeros(d); pb[1] = 1.0           # 与 query 正交的 Peak B 方向
    A = qa + 0.05 * rng.standard_normal((n_per_peak, d))   # Peak A 簇
    B = pb + 0.05 * rng.standard_normal((n_per_peak, d))   # Peak B 簇
    cand = np.vstack([A, B]).astype(np.float32)
    query = qa.astype(np.float32)
    # 子查询：一个指向 A、一个指向 B（多维需求）
    subq = np.vstack([qa, pb]).astype(np.float32)
    return query, cand, subq, n_per_peak


def test_reverse_validation():
    query, cand, subq, _ = _make_bimodal()
    w, mask = reverse_validation_weights(subq, cand, rv_topk=5, tau_rv=0.05)
    assert w.shape == (2,)
    assert abs(w.sum() - 1.0) < 1e-6, f"weights must sum to 1, got {w.sum()}"
    assert np.all(w >= 0)
    print(f"[OK] reverse_validation_weights -> {w}, mask={mask}")


def test_demand_proxy():
    query, cand, subq, _ = _make_bimodal()
    w, _ = reverse_validation_weights(subq, cand, rv_topk=5)
    pq = build_demand_proxy(cand, query, subq, subquery_weights=w, alpha=1.0, beta=1.0)
    assert pq.shape == (len(cand),)
    assert abs(pq.sum() - 1.0) < 1e-6
    # α=β=1 的 P_Q 应在两个峰上都有显著质量（多维），而非全压在 Peak A
    half = len(cand) // 2
    mass_b = pq[half:].sum()
    assert mass_b > 0.15, f"Peak B demand mass too low: {mass_b:.3f}"
    print(f"[OK] build_demand_proxy -> Peak B mass={mass_b:.3f}")

    # 退化谱：β=0 应退化为纯检索 prior（几乎只覆盖 Peak A）
    pq_prior = build_demand_proxy(cand, query, subq, subquery_weights=w, alpha=1.0, beta=0.0)
    mass_b_prior = pq_prior[half:].sum()
    assert mass_b_prior < mass_b, "β=0 should concentrate more on Peak A than β=1"
    print(f"[OK] degradation spectrum -> β=0 Peak B mass={mass_b_prior:.3f} < β=1 {mass_b:.3f}")


def test_delta_w_coverage():
    query, cand, subq, npp = _make_bimodal()
    w, _ = reverse_validation_weights(subq, cand, rv_topk=5)
    pq = build_demand_proxy(cand, query, subq, subquery_weights=w)

    # 已选一个 Peak A chunk；加入一个 Peak B chunk 的 ΔW 应高于再加一个 Peak A chunk
    S = cand[0:1]
    chunk_a = cand[1]           # 另一个 Peak A
    chunk_b = cand[npp]         # 一个 Peak B
    dwa = compute_delta_w_coverage(chunk_a, S, cand, pq, ot_reg=0.01)
    dwb = compute_delta_w_coverage(chunk_b, S, cand, pq, ot_reg=0.01)
    assert dwb > dwa, f"covering Peak B should reclaim more demand: dwb={dwb:.4f} dwa={dwa:.4f}"
    print(f"[OK] compute_delta_w_coverage -> ΔW(PeakB)={dwb:.4f} > ΔW(PeakA)={dwa:.4f}")


def test_greedy_end_to_end():
    """端到端贪心：GeoRAG 应同时覆盖两个峰，而纯余弦只覆盖 Peak A。"""
    query, cand, subq, npp = _make_bimodal()

    class _DummyEmb:
        def encode(self, texts):
            # 测试里不会用到文本编码（直接走 from_embs）
            return np.zeros((len(texts), cand.shape[1]), dtype=np.float32)

    scorer = GeoUtilityScorer(
        embedding_model=_DummyEmb(), plan="A", ot_mode="retrieval",
        n_keep=2, demand_proxy=True, ot_reg=0.01,
    )
    # 注入双峰子查询，隔离「覆盖选择」机制（论文中由两阶段 LLM 提供 Peak B 方向）。
    scorer._get_subquery_embs = lambda q, qe, ace: (subq, False)
    chunks = [f"chunk_{i}" for i in range(len(cand))]
    selected = scorer.greedy_select_from_embs(
        query="q", candidate_chunks=chunks, cand_embs=cand,
        all_chunk_embs=cand, query_emb=query, k=3,
    )
    sel_idx = [chunks.index(s) for s in selected]
    covers_b = any(i >= npp for i in sel_idx)
    assert covers_b, f"GeoRAG greedy failed to cover Peak B: selected idx={sel_idx}"
    print(f"[OK] greedy_select_from_embs -> selected idx={sel_idx} (covers Peak B)")


if __name__ == "__main__":
    test_reverse_validation()
    test_demand_proxy()
    test_delta_w_coverage()
    test_greedy_end_to_end()
    print("\nAll smoke tests passed.")
