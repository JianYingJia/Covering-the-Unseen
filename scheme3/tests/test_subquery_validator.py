"""
test_subquery_validator.py
==========================
SubqueryValidator 单元测试。

覆盖：
  - quality_scores 长度 == m，sum ≈ 1
  - 完全重叠（所有子查询检索结果 == 候选集）→ Overlap=1.0
  - 完全不重叠 → Overlap=0.0，quality 被 drop，退化为均匀权重
  - Novelty：单个子查询时无 "其他" → Novelty=1.0
  - quality < drop_threshold → quality_scores[j] 对应权重为 0（若其余非零则归一化）
  - 全量 drop → 退化为均匀分布
  - dropped_indices 列表正确
  - 输入 m=1 边界情况
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Set
from unittest.mock import MagicMock

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.subquery_validator import SubqueryValidator, SubqueryValidationResult


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_validator(
    topk_validate: int = 5,
    drop_threshold: float = 0.05,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> SubqueryValidator:
    """构建 SubqueryValidator，retriever 由测试自行设置。"""
    config = {
        "topk_validate":  topk_validate,
        "drop_threshold": drop_threshold,
        "quality_alpha":  alpha,
        "quality_beta":   beta,
    }
    mock_retriever = MagicMock()
    return SubqueryValidator(config, mock_retriever)


def make_mock_search(indices_2d: np.ndarray):
    """
    创建 retriever.search_by_embedding mock，返回指定的 indices_2d。
    scores_2d 全部设为 0（validator 只用 indices）。
    """
    scores_2d = np.zeros_like(indices_2d, dtype=np.float32)
    return MagicMock(return_value=(scores_2d, indices_2d))


# ─────────────────────────────────────────────────────────────────────────────
# 基本结构测试
# ─────────────────────────────────────────────────────────────────────────────

class TestValidatorBasicStructure:

    def test_quality_scores_length(self):
        m = 4
        val = make_validator()
        # 每个子查询检索出不同的 5 个 FAISS 索引（与候选集有部分重叠）
        candidate_indices = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        # indices_2d: (m, topk_validate=5)，每行取候选集的部分索引 → overlap=1.0
        indices_2d = np.array([
            [0, 1, 2, 3, 4],
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6],
            [3, 4, 5, 6, 7],
        ])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(0).standard_normal((m, 16)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert len(result.quality_scores) == m

    def test_quality_scores_sum_to_one(self):
        m = 5
        val = make_validator()
        candidate_indices = np.arange(20)
        indices_2d = np.stack([np.arange(i, i + 5) % 20 for i in range(m)])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(1).standard_normal((m, 16)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        np.testing.assert_allclose(result.quality_scores.sum(), 1.0, atol=1e-5)

    def test_result_is_dataclass(self):
        val = make_validator()
        candidate_indices = np.arange(10)
        indices_2d = np.array([[0, 1, 2, 3, 4]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(2).standard_normal((1, 16)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert isinstance(result, SubqueryValidationResult)


# ─────────────────────────────────────────────────────────────────────────────
# Overlap 测试
# ─────────────────────────────────────────────────────────────────────────────

class TestOverlapScore:

    def test_full_overlap(self):
        """所有检索结果均在候选集中 → Overlap=1.0。"""
        val = make_validator(topk_validate=5)
        candidate_indices = np.arange(50)
        # 子查询检索结果完全在候选集 [0..49] 内
        indices_2d = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(3).standard_normal((2, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        np.testing.assert_allclose(result.overlap_scores, [1.0, 1.0], atol=1e-5)

    def test_zero_overlap(self):
        """所有检索结果均不在候选集中 → Overlap=0.0。"""
        val = make_validator(topk_validate=5, drop_threshold=0.0)
        candidate_indices = np.arange(0, 10)          # 候选集：[0..9]
        # 子查询检索结果：[100..104]，与候选集无交集
        indices_2d = np.array([[100, 101, 102, 103, 104]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(4).standard_normal((1, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert result.overlap_scores[0] == pytest.approx(0.0)

    def test_partial_overlap(self):
        """3/5 结果在候选集中 → Overlap=0.6。"""
        val = make_validator(topk_validate=5, drop_threshold=0.0)
        candidate_indices = np.array([0, 1, 2, 50, 60])
        indices_2d = np.array([[0, 1, 2, 100, 200]])  # 0,1,2 在候选集，100,200 不在
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(5).standard_normal((1, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert result.overlap_scores[0] == pytest.approx(3 / 5)


# ─────────────────────────────────────────────────────────────────────────────
# Novelty 测试
# ─────────────────────────────────────────────────────────────────────────────

class TestNoveltyScore:

    def test_single_subquery_novelty_one(self):
        """只有 1 个子查询：没有"其他"子查询，Novelty=1.0。"""
        val = make_validator(topk_validate=5, drop_threshold=0.0)
        candidate_indices = np.arange(50)
        indices_2d = np.array([[10, 11, 12, 13, 14]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(6).standard_normal((1, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert result.novelty_scores[0] == pytest.approx(1.0)

    def test_identical_retrieval_sets_novelty_zero(self):
        """所有子查询检索集完全相同 → 每个集对其他集的并集贡献度为 0 → Novelty=0.0。"""
        val = make_validator(topk_validate=4, drop_threshold=0.0)
        candidate_indices = np.arange(50)
        # 两个子查询检索完全相同的集合
        same = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
        val.retriever.search_by_embedding = make_mock_search(same)
        subq_embs = l2_normalize(np.random.default_rng(7).standard_normal((2, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        # R_0 \ R_1 = ∅ → Novelty=0 for both
        np.testing.assert_allclose(result.novelty_scores, [0.0, 0.0], atol=1e-5)

    def test_disjoint_retrieval_sets_novelty_one(self):
        """两个子查询检索集完全不相交 → Novelty=1.0。"""
        val = make_validator(topk_validate=4, drop_threshold=0.0)
        candidate_indices = np.arange(50)
        disjoint = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        val.retriever.search_by_embedding = make_mock_search(disjoint)
        subq_embs = l2_normalize(np.random.default_rng(8).standard_normal((2, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        np.testing.assert_allclose(result.novelty_scores, [1.0, 1.0], atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# Quality 与 drop 机制测试
# ─────────────────────────────────────────────────────────────────────────────

class TestQualityAndDrop:

    def test_low_quality_is_dropped(self):
        """Quality < drop_threshold 的子查询在 quality_scores 中权重为 0。"""
        val = make_validator(topk_validate=5, drop_threshold=0.5)
        candidate_indices = np.arange(50)
        # 子查询 0：Overlap=0.0 → Quality≈0 → 被 drop
        # 子查询 1：Overlap=1.0 + Novelty=1.0 → Quality=1.0 → 保留
        indices_2d = np.array([
            [100, 101, 102, 103, 104],  # 完全不在候选集
            [0, 1, 2, 3, 4],            # 完全在候选集，且与子查询 0 检索集不相交
        ])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(9).standard_normal((2, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert 0 in result.dropped_indices
        assert result.quality_scores[0] == pytest.approx(0.0)
        assert result.quality_scores[1] == pytest.approx(1.0, abs=1e-4)

    def test_all_dropped_fallback_to_uniform(self):
        """所有子查询 quality 相同时，归一化后应为均匀权重。"""
        # 三个子查询检索不同的索引范围，且与候选集不重叠 → Overlap=0 → Quality=0
        val = make_validator(topk_validate=3, drop_threshold=0.01)
        candidate_indices = np.arange(0, 10)          # 候选集：[0..9]
        # 子查询检索结果完全在候选集之外 → Overlap=0 → Quality=0 → 全部 drop → 均匀
        indices_2d = np.array([[100, 101, 102], [200, 201, 202], [300, 301, 302]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(10).standard_normal((3, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        expected = np.full(3, 1.0 / 3, dtype=np.float32)
        np.testing.assert_allclose(result.quality_scores, expected, atol=1e-5)
        # 所有 Quality=0 < 0.01 → 全部被 drop
        assert len(result.dropped_indices) == 3

    def test_dropped_indices_list(self):
        """dropped_indices 正确包含被过滤的下标。"""
        val = make_validator(topk_validate=4, drop_threshold=0.5)
        candidate_indices = np.arange(50)
        # 子查询 0,2：检索集完全不在候选集 → Quality≈0 → drop
        # 子查询 1：检索集完全在候选集，且唯一 → Quality>0 → 保留
        indices_2d = np.array([
            [100, 101, 102, 103],  # drop
            [0, 1, 2, 3],          # keep
            [200, 201, 202, 203],  # drop
        ])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(11).standard_normal((3, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert 0 in result.dropped_indices
        assert 2 in result.dropped_indices
        assert 1 not in result.dropped_indices


# ─────────────────────────────────────────────────────────────────────────────
# 边界情况测试
# ─────────────────────────────────────────────────────────────────────────────

class TestValidatorEdgeCases:

    def test_invalid_faiss_index_minus_one(self):
        """FAISS 返回 -1（不足 topk）时应跳过，不崩溃。"""
        val = make_validator(topk_validate=5, drop_threshold=0.0)
        candidate_indices = np.arange(10)
        # -1 表示不足 topk
        indices_2d = np.array([[0, 1, -1, -1, -1]])
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(np.random.default_rng(12).standard_normal((1, 8)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        # 0,1 在候选集，有效检索数为 2；overlap = 2/5
        assert result.overlap_scores[0] == pytest.approx(2 / 5)

    def test_non_negative_quality_scores(self):
        """quality_scores 所有值应 >= 0。"""
        val = make_validator()
        candidate_indices = np.arange(30)
        rng = np.random.default_rng(13)
        m = 6
        indices_2d = rng.integers(0, 50, size=(m, 5))
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(rng.standard_normal((m, 16)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert (result.quality_scores >= 0).all()

    def test_scores_fields_shape(self):
        """overlap_scores / novelty_scores / raw_quality 形状均为 (m,)。"""
        m = 7
        val = make_validator()
        candidate_indices = np.arange(40)
        rng = np.random.default_rng(14)
        indices_2d = rng.integers(0, 50, size=(m, 5))
        val.retriever.search_by_embedding = make_mock_search(indices_2d)
        subq_embs = l2_normalize(rng.standard_normal((m, 16)).astype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert result.overlap_scores.shape == (m,)
        assert result.novelty_scores.shape == (m,)
        assert result.raw_quality.shape == (m,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
ype(np.float32))

        result = val.validate(subq_embs, candidate_indices)
        assert result.overlap_scores.shape == (m,)
        assert result.novelty_scores.shape == (m,)
        assert result.raw_quality.shape == (m,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
