"""
test_demand_distribution.py
===========================
DemandDistribution 单元测试。

覆盖：
  - 后验权重归一化（sum=1, all>=0）
  - alpha=0 时先验退化为均匀
  - beta=0  时似然退化为均匀
  - 极端 retrieval scores 的数值稳定性
  - 所有候选相同时（完全冗余）的退化行为
  - 子查询与候选正交时似然=0 的处理
  - K=1 边界情况
  - DemandDistributionResult 字段形状
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.demand_distribution import DemandDistribution, DemandDistributionResult


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_random_data(K: int = 20, m: int = 5, d: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
    sq_embs    = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))
    ret_scores = rng.standard_normal(K).astype(np.float32)
    return cand_embs, sq_embs, ret_scores


# ─────────────────────────────────────────────────────────────────────────────
# 测试类
# ─────────────────────────────────────────────────────────────────────────────

class TestDemandDistributionBasic:
    """基本正确性测试。"""

    def setup_method(self):
        self.dd = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})

    def test_weights_sum_to_one(self):
        cand_embs, sq_embs, ret_scores = make_random_data(K=20, m=5)
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        assert abs(result.weights.sum() - 1.0) < 1e-5, "后验权重之和应为 1"

    def test_weights_non_negative(self):
        cand_embs, sq_embs, ret_scores = make_random_data(K=20, m=5)
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        assert (result.weights >= 0).all(), "后验权重应全部 >= 0"

    def test_prior_weights_sum_to_one(self):
        cand_embs, sq_embs, ret_scores = make_random_data()
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        assert abs(result.prior_weights.sum() - 1.0) < 1e-5

    def test_likelihood_range(self):
        cand_embs, sq_embs, ret_scores = make_random_data()
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        assert (result.likelihood >= 0).all() and (result.likelihood <= 1).all(), \
            "似然值应在 [0, 1]"

    def test_result_fields_shape(self):
        K, m, d = 15, 4, 32
        cand_embs, sq_embs, ret_scores = make_random_data(K=K, m=m, d=d)
        result = self.dd.build(cand_embs, ret_scores, sq_embs)

        assert result.weights.shape == (K,), f"weights shape 应为 ({K},)"
        assert result.prior_weights.shape == (K,)
        assert result.likelihood.shape == (K,)
        assert result.support.shape == (K, d)

    def test_support_equals_candidate_embeddings(self):
        cand_embs, sq_embs, ret_scores = make_random_data()
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        np.testing.assert_array_equal(result.support, cand_embs)


class TestDemandDistributionAblation:
    """消融测试：alpha/beta 参数影响。"""

    def _build(self, alpha: float, beta: float, K=20, m=5, d=32, seed=7) -> DemandDistributionResult:
        dd = DemandDistribution({"prior_weight": alpha, "likelihood_weight": beta})
        cand_embs, sq_embs, ret_scores = make_random_data(K=K, m=m, d=d, seed=seed)
        return dd.build(cand_embs, ret_scores, sq_embs)

    def test_alpha_zero_weights_independent_of_prior(self):
        """alpha=0 时，后验不随 retrieval_scores 变化。"""
        dd0 = DemandDistribution({"prior_weight": 0.0, "likelihood_weight": 1.0})
        rng = np.random.default_rng(10)
        K, m, d = 10, 3, 16
        cand_embs = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        sq_embs   = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))

        scores_1 = rng.standard_normal(K).astype(np.float32)
        scores_2 = scores_1 * 100  # 放大先验得分

        r1 = dd0.build(cand_embs, scores_1, sq_embs)
        r2 = dd0.build(cand_embs, scores_2, sq_embs)
        np.testing.assert_allclose(r1.weights, r2.weights, atol=1e-5,
            err_msg="alpha=0 时后验不应受 retrieval_scores 影响")

    def test_beta_zero_weights_independent_of_likelihood(self):
        """beta=0 时，后验等于先验。"""
        dd0 = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 0.0})
        rng = np.random.default_rng(11)
        K, m, d = 10, 3, 16
        cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        ret_scores = rng.standard_normal(K).astype(np.float32)

        # 两组不同的子查询
        sq_embs_1 = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))
        sq_embs_2 = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))

        r1 = dd0.build(cand_embs, ret_scores, sq_embs_1)
        r2 = dd0.build(cand_embs, ret_scores, sq_embs_2)
        np.testing.assert_allclose(r1.weights, r2.weights, atol=1e-5,
            err_msg="beta=0 时后验不应受子查询影响")

    def test_higher_alpha_amplifies_prior_dominance(self):
        """alpha 越大，高先验得分的候选块权重越大。"""
        rng = np.random.default_rng(12)
        K, m, d = 10, 3, 16
        cand_embs  = l2_normalize(rng.standard_normal((K, d)).astype(np.float32))
        sq_embs    = l2_normalize(rng.standard_normal((m, d)).astype(np.float32))
        ret_scores = rng.standard_normal(K).astype(np.float32)

        dd1 = DemandDistribution({"prior_weight": 0.5, "likelihood_weight": 0.0})
        dd2 = DemandDistribution({"prior_weight": 5.0, "likelihood_weight": 0.0})

        r1 = dd1.build(cand_embs, ret_scores, sq_embs)
        r2 = dd2.build(cand_embs, ret_scores, sq_embs)

        top_idx = int(np.argmax(ret_scores))
        # alpha 更大时，最高先验候选块的权重应更高
        assert r2.weights[top_idx] >= r1.weights[top_idx], \
            "alpha 更大时，最高先验候选块权重应更高"


class TestDemandDistributionEdgeCases:
    """边界 / 数值稳定性测试。"""

    def setup_method(self):
        self.dd = DemandDistribution({"prior_weight": 1.0, "likelihood_weight": 1.0})

    def test_k1_single_candidate(self):
        """K=1 时权重应为 1.0。"""
        rng = np.random.default_rng(20)
        cand_embs  = l2_normalize(rng.standard_normal((1, 16)).astype(np.float32))
        sq_embs    = l2_normalize(rng.standard_normal((3, 16)).astype(np.float32))
        ret_scores = np.array([1.0], dtype=np.float32)
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        np.testing.assert_allclose(result.weights, [1.0], atol=1e-6)

    def test_extreme_retrieval_scores(self):
        """极端 retrieval scores（非常大/小）不应产生 NaN 或 inf。"""
        rng = np.random.default_rng(21)
        K = 10
        cand_embs  = l2_normalize(rng.standard_normal((K, 16)).astype(np.float32))
        sq_embs    = l2_normalize(rng.standard_normal((3, 16)).astype(np.float32))
        ret_scores = np.array([1e10] + [-1e10] * (K - 1), dtype=np.float32)
        result = self.dd.build(cand_embs, ret_scores, sq_embs)

        assert np.all(np.isfinite(result.weights)), "极端得分下权重应全部有限"
        assert abs(result.weights.sum() - 1.0) < 1e-4

    def test_orthogonal_subqueries_likelihood_zero(self):
        """
        当子查询嵌入与候选块完全正交时，似然应 clip 到 0。
        后验退化为纯先验（均匀或 softmax）。
        """
        K, d = 8, 4
        # 构造两组正交的子空间
        # 候选块在前 d//2 维；子查询在后 d//2 维
        half = d // 2
        cand_embs = np.zeros((K, d), dtype=np.float32)
        cand_embs[:, :half] = l2_normalize(
            np.random.default_rng(30).standard_normal((K, half)).astype(np.float32)
        )

        sq_embs = np.zeros((3, d), dtype=np.float32)
        sq_embs[:, half:] = l2_normalize(
            np.random.default_rng(31).standard_normal((3, half)).astype(np.float32)
        )

        # 对候选块和子查询分别做 L2 归一化
        cand_embs = l2_normalize(cand_embs)
        sq_embs   = l2_normalize(sq_embs)

        ret_scores = np.zeros(K, dtype=np.float32)  # 均匀先验
        result = self.dd.build(cand_embs, ret_scores, sq_embs)

        # 似然应接近 0（正交）
        assert result.likelihood.max() < 0.01, "正交子查询的似然应接近 0"
        # 后验权重应仍然归一化
        assert abs(result.weights.sum() - 1.0) < 1e-4

    def test_identical_candidates_uniform_weights(self):
        """所有候选块相同时（完全冗余），权重应均匀分布。"""
        K, d = 6, 8
        rng = np.random.default_rng(40)
        single = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))
        cand_embs  = np.repeat(single, K, axis=0)
        sq_embs    = l2_normalize(rng.standard_normal((3, d)).astype(np.float32))
        ret_scores = np.zeros(K, dtype=np.float32)  # 均匀先验

        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        # 所有权重应相等（因为候选块和似然完全相同）
        expected = np.full(K, 1.0 / K, dtype=np.float32)
        np.testing.assert_allclose(result.weights, expected, atol=1e-5,
            err_msg="相同候选块+均匀先验应产生均匀后验")

    def test_result_is_dataclass(self):
        cand_embs, sq_embs, ret_scores = make_random_data()
        result = self.dd.build(cand_embs, ret_scores, sq_embs)
        assert isinstance(result, DemandDistributionResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
