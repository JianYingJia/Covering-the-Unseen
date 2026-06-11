"""
test_selector.py
================
Selector 单元测试。

覆盖：
  - 选出数量 == budget
  - 无重复选择
  - 冷启动选择余弦最高的候选
  - NonRedundancy 计算：S 为空 → 1.0；S 有成员 → 正确值
  - _build_qs：权重归一化，sum=1
  - 全程贪心不崩溃（budget > K 时截断）
  - mu_scores 长度与 selected_indices 一致
  - K=1 边界情况
  - SelectionResult 字段完整
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.demand_distribution import DemandDistribution, DemandDistributionResult
from src.selector import Selector, SelectionResult


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_random_setup(
    K: int = 20,
    d: int = 32,
    m: int = 5,
    budget: int = 5,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
    sq_embs    = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))
    ret_scores = rng.standard_normal(K).astype(np.float32)
    q_emb      = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))[0]
    cand_texts = [f"chunk_{i}" for i in range(K)]

    dd     = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})
    dist   = dd.build(cand_embs, ret_scores, sq_embs)
    config = {"budget": budget, "cold_start": 1, "sinkhorn_reg": 0.05,
              "sinkhorn_max_iter": 50, "normalize_mu": True}
    sel    = Selector(config)

    return sel, cand_texts, cand_embs, q_emb, dist


# ─────────────────────────────────────────────────────────────────────────────
# 基本正确性测试
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectorBasic:

    def test_selected_count_equals_budget(self):
        budget = 5
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(K=20, budget=budget)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert len(result.selected_indices) == budget

    def test_no_duplicate_indices(self):
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(K=20, budget=5)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert len(result.selected_indices) == len(set(result.selected_indices)), \
            "selected_indices 中不应有重复"

    def test_selected_texts_match_indices(self):
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(K=20, budget=5)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        for idx, text in zip(result.selected_indices, result.selected_texts):
            assert text == cand_texts[idx], \
                f"selected_texts[{idx}] 应等于 cand_texts[{idx}]"

    def test_mu_scores_length(self):
        budget = 4
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(K=15, budget=budget)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert len(result.mu_scores) == budget

    def test_result_is_dataclass(self):
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup()
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert isinstance(result, SelectionResult)


class TestSelectorColdStart:
    """冷启动：第一轮应选余弦最大的候选块。"""

    def test_cold_start_selects_top_cosine(self):
        K, d = 10, 16
        budget = 3
        rng = np.random.default_rng(99)
        cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        q_emb      = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))[0]
        ret_scores = rng.standard_normal(K).astype(np.float32)
        sq_embs    = l2_normalize(rng.standard_normal((3, d)).astype(np.float32))
        cand_texts = [f"c{i}" for i in range(K)]

        dd   = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})
        dist = dd.build(cand_embs, ret_scores, sq_embs)

        config = {"budget": budget, "cold_start": 1, "sinkhorn_reg": 0.05,
                  "sinkhorn_max_iter": 30, "normalize_mu": True}
        sel = Selector(config)

        result = sel.select(cand_texts, cand_embs, q_emb, dist)

        expected_first = int(np.argmax(cand_embs @ q_emb))
        assert result.selected_indices[0] == expected_first, \
            f"冷启动应选余弦最大块 {expected_first}，实际为 {result.selected_indices[0]}"

    def test_cold_start_2_no_duplicate(self):
        """cold_start=2 时应选出 2 个不同块。"""
        K, d = 10, 16
        rng = np.random.default_rng(100)
        cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        q_emb      = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))[0]
        ret_scores = rng.standard_normal(K).astype(np.float32)
        sq_embs    = l2_normalize(rng.standard_normal((3, d)).astype(np.float32))
        cand_texts = [f"c{i}" for i in range(K)]

        dd   = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})
        dist = dd.build(cand_embs, ret_scores, sq_embs)

        config = {"budget": 4, "cold_start": 2, "sinkhorn_reg": 0.05,
                  "sinkhorn_max_iter": 30, "normalize_mu": True}
        sel = Selector(config)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert result.selected_indices[0] != result.selected_indices[1]


# ─────────────────────────────────────────────────────────────────────────────
# 内部辅助函数测试
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectorInternals:

    def _make_selector(self, budget=5) -> Selector:
        return Selector({"budget": budget, "cold_start": 1, "sinkhorn_reg": 0.05,
                         "sinkhorn_max_iter": 50, "normalize_mu": True})

    def test_nonredundancy_empty_selected(self):
        sel = self._make_selector()
        K, d = 5, 8
        cos_matrix = np.eye(K)
        nr = sel._compute_nonredundancy(0, [], cos_matrix)
        assert nr == 1.0, "S 为空时非冗余度应为 1.0"

    def test_nonredundancy_identical_candidate(self):
        """候选块与已选块完全相同（cos=1）→ 非冗余度=0。"""
        sel = self._make_selector()
        K = 5
        cos_matrix = np.ones((K, K))
        nr = sel._compute_nonredundancy(0, [1, 2], cos_matrix)
        assert abs(nr) < 1e-6, f"cos=1 时非冗余度应为 0，实际 {nr}"

    def test_nonredundancy_orthogonal(self):
        """候选块与已选块完全正交（cos=0）→ 非冗余度=1。"""
        sel = self._make_selector()
        K = 5
        cos_matrix = np.eye(K)  # 对角线 1，其余 0
        nr = sel._compute_nonredundancy(0, [1, 2, 3], cos_matrix)
        assert abs(nr - 1.0) < 1e-6, f"cos=0 时非冗余度应为 1，实际 {nr}"

    def test_build_qs_weights_sum_to_one(self):
        sel = self._make_selector()
        K, d = 10, 8
        rng = np.random.default_rng(50)
        cand_embs = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        cos_to_query = (cand_embs @ l2_normalize(rng.standard_normal((1, d)).astype(np.float32)).T).flatten()
        selected = [0, 3, 7]
        w, s = sel._build_qs(selected, cos_to_query, cand_embs)
        assert abs(w.sum() - 1.0) < 1e-5, "Q_S 权重之和应为 1"

    def test_build_qs_non_negative_weights(self):
        sel = self._make_selector()
        K, d = 10, 8
        rng = np.random.default_rng(51)
        cand_embs    = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        cos_to_query = np.full(K, -0.5, dtype=np.float32)  # 全部为负值
        selected     = [0, 3]
        w, _ = sel._build_qs(selected, cos_to_query, cand_embs)
        # 负值 clip 到 0，所有权重 ≥ 0，且均匀分配
        assert (w >= 0).all()
        assert abs(w.sum() - 1.0) < 1e-5

    def test_sinkhorn_returns_non_negative(self):
        sel = self._make_selector()
        rng = np.random.default_rng(60)
        d   = 16
        src_w = np.array([0.3, 0.4, 0.3])
        tgt_w = np.array([0.5, 0.5])
        src_s = l2_normalize(rng.standard_normal((3, d)).astype(np.float64))
        tgt_s = l2_normalize(rng.standard_normal((2, d)).astype(np.float64))
        w1 = sel._sinkhorn_w1(src_w, src_s, tgt_w, tgt_s)
        assert w1 >= 0.0

    def test_sinkhorn_same_distribution_near_zero(self):
        """同一分布的 W1 距离应接近 0。"""
        sel = self._make_selector()
        rng = np.random.default_rng(61)
        d   = 8
        embs = l2_normalize(rng.standard_normal((4, d)).astype(np.float64))
        w    = np.array([0.25, 0.25, 0.25, 0.25])
        w1   = sel._sinkhorn_w1(w, embs, w, embs)
        assert w1 < 0.1, f"同一分布 W1 应接近 0，实际 {w1}"


# ─────────────────────────────────────────────────────────────────────────────
# 边界 / 鲁棒性测试
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectorEdgeCases:

    def test_budget_greater_than_k_truncates(self):
        """budget > K 时，只能选 K 个（不崩溃）。"""
        K = 5
        budget = 20
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(
            K=K, budget=budget, seed=77
        )
        result = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert len(result.selected_indices) == K, \
            f"候选块数 {K} < budget {budget}，应最多选 {K} 个"

    def test_k1_single_candidate(self):
        K = 1
        d = 16
        rng = np.random.default_rng(88)
        cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        q_emb      = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))[0]
        ret_scores = np.array([1.0], dtype=np.float32)
        sq_embs    = l2_normalize(rng.standard_normal((3, d)).astype(np.float32))
        cand_texts = ["only_chunk"]

        dd   = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})
        dist = dd.build(cand_embs, ret_scores, sq_embs)

        config = {"budget": 3, "cold_start": 1, "sinkhorn_reg": 0.05,
                  "sinkhorn_max_iter": 30, "normalize_mu": True}
        sel    = Selector(config)
        result = sel.select(cand_texts, cand_embs, q_emb, dist)

        assert result.selected_indices == [0]
        assert result.selected_texts   == ["only_chunk"]

    def test_deterministic_on_same_input(self):
        """相同输入应产生相同结果（无随机性）。"""
        sel, cand_texts, cand_embs, q_emb, dist = make_random_setup(seed=42)
        r1 = sel.select(cand_texts, cand_embs, q_emb, dist)
        r2 = sel.select(cand_texts, cand_embs, q_emb, dist)
        assert r1.selected_indices == r2.selected_indices


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
