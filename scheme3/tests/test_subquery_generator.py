"""
test_subquery_generator.py
==========================
SubqueryGenerator 单元测试。

注意：LLM 推理（_llm_generate）通过 Mock 绕过，无需 GPU。
测试对象为不依赖 LLM 的纯数值逻辑：
  - _parse_subqueries：格式解析
  - _greedy_diverse_select：贪心多样性筛选
  - _check_dedup：重复检测
  - generate()：通过 Mock LLM 验证端到端流程
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.subquery_generator import SubqueryGenerator, SubqueryResult


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_mock_retriever(n_texts: int, d: int = 32, seed: int = 0):
    """创建 mock retriever，encode 返回随机 L2 归一化嵌入。"""
    rng = np.random.default_rng(seed)

    def encode(texts: List[str]) -> np.ndarray:
        return l2_normalize(
            rng.standard_normal((len(texts), d)).astype(np.float32)
        )

    mock = MagicMock()
    mock.encode.side_effect = encode
    return mock


def make_subquery_gen(
    n_generate: int = 20,
    n_keep: int = 5,
    d: int = 32,
    seed: int = 0,
) -> "SubqueryGenerator":
    """构造 SubqueryGenerator，跳过真实的 LLM 加载。"""
    config = {
        "n_generate":      n_generate,
        "n_keep":          n_keep,
        "temperature":     0.7,
        "max_new_tokens":  64,
        "dedup_threshold": 0.95,
        "model":           "mock_model",
    }
    retriever = make_mock_retriever(n_generate, d=d, seed=seed)

    # Patch LLM 加载，避免真实模型下载
    with patch("src.subquery_generator.AutoTokenizer") as MockTok, \
         patch("src.subquery_generator.AutoModelForCausalLM") as MockModel:
        MockTok.from_pretrained.return_value  = MagicMock()
        MockModel.from_pretrained.return_value = MagicMock()
        gen = SubqueryGenerator(config, retriever)

    gen.retriever = retriever
    return gen


# ─────────────────────────────────────────────────────────────────────────────
# _parse_subqueries
# ─────────────────────────────────────────────────────────────────────────────

class TestParseSubqueries:

    def setup_method(self):
        self.gen = make_subquery_gen()

    def test_basic_newline_split(self):
        text = "这是子问题一内容\n这是子问题二内容\n这是子问题三内容"
        result = self.gen._parse_subqueries(text)
        assert len(result) == 3
        assert result[0] == "这是子问题一内容"

    def test_strips_numbered_prefix_dot(self):
        text = "1. 这是第一个问题\n2. 这是第二个问题\n3. 这是第三个问题"
        result = self.gen._parse_subqueries(text)
        assert all(not r[0].isdigit() for r in result), "编号前缀应被去除"

    def test_strips_numbered_prefix_paren(self):
        text = "1) 这是第一个问题内容\n2) 这是第二个问题内容"
        result = self.gen._parse_subqueries(text)
        assert result[0] == "这是第一个问题内容"
        assert result[1] == "这是第二个问题内容"

    def test_strips_bullet_dash(self):
        text = "- 这是第一个问题\n- 这是第二个问题\n* 这是第三个问题\n• 这是第四个问题"
        result = self.gen._parse_subqueries(text)
        assert all(not r.startswith("-") and not r.startswith("*") for r in result)

    def test_filters_short_strings(self):
        """长度 <= 5 的字符串应被过滤。"""
        text = "ok\n\n这是一个足够长的问题"
        result = self.gen._parse_subqueries(text)
        assert len(result) == 1
        assert result[0] == "这是一个足够长的问题"

    def test_empty_input_returns_empty(self):
        result = self.gen._parse_subqueries("")
        assert result == []

    def test_blank_lines_skipped(self):
        text = "\n\n这是足够长的问题一\n\n\n这是足够长的问题二\n\n"
        result = self.gen._parse_subqueries(text)
        assert len(result) == 2


# ─────────────────────────────────────────────────────────────────────────────
# _greedy_diverse_select
# ─────────────────────────────────────────────────────────────────────────────

class TestGreedyDiverseSelect:

    def setup_method(self):
        self.gen = make_subquery_gen(n_keep=5)

    def test_returns_correct_count(self):
        rng = np.random.default_rng(1)
        embs  = l2_normalize(rng.standard_normal((20, 32)).astype(np.float32))
        q_emb = l2_normalize(rng.standard_normal((1, 32)).astype(np.float32))[0]
        selected = self.gen._greedy_diverse_select(embs, q_emb, n_keep=5)
        assert len(selected) == 5

    def test_no_duplicates(self):
        rng = np.random.default_rng(2)
        embs  = l2_normalize(rng.standard_normal((20, 32)).astype(np.float32))
        q_emb = l2_normalize(rng.standard_normal((1, 32)).astype(np.float32))[0]
        selected = self.gen._greedy_diverse_select(embs, q_emb, n_keep=8)
        assert len(selected) == len(set(selected)), "贪心选择不应有重复"

    def test_first_is_most_similar_to_query(self):
        """第一个被选的应是与 query 余弦相似度最高的。"""
        rng = np.random.default_rng(3)
        embs  = l2_normalize(rng.standard_normal((15, 16)).astype(np.float32))
        q_emb = l2_normalize(rng.standard_normal((1, 16)).astype(np.float32))[0]
        selected = self.gen._greedy_diverse_select(embs, q_emb, n_keep=3)
        expected_first = int(np.argmax(embs @ q_emb))
        assert selected[0] == expected_first

    def test_n_keep_equals_n_gen(self):
        """n_keep == n_gen 时，应选出所有候选。"""
        rng = np.random.default_rng(4)
        N = 6
        embs  = l2_normalize(rng.standard_normal((N, 8)).astype(np.float32))
        q_emb = l2_normalize(rng.standard_normal((1, 8)).astype(np.float32))[0]
        selected = self.gen._greedy_diverse_select(embs, q_emb, n_keep=N)
        assert len(selected) == N
        assert sorted(selected) == list(range(N))

    def test_diversity_property(self):
        """
        验证多样性：构造两组向量（一组相似、一组与第一个正交），
        贪心应偏好正交组。
        """
        d = 64
        # 第 0 个：与 query 最相似（cos=1）
        q_emb = np.zeros(d, dtype=np.float32)
        q_emb[0] = 1.0

        # 第 1-4：与 q_emb 高度相似（cos≈0.99）
        rng = np.random.default_rng(5)
        similar_group = np.zeros((4, d), dtype=np.float32)
        similar_group[:, 0] = 0.99
        similar_group[:, 1:] = rng.standard_normal((4, d - 1)).astype(np.float32) * 0.01
        similar_group = l2_normalize(similar_group)

        # 第 5-8：与 q_emb 完全正交（cos=0）
        ortho_group = np.zeros((4, d), dtype=np.float32)
        ortho_group[:, 1] = 1.0
        ortho_group[:, 2:] = rng.standard_normal((4, d - 2)).astype(np.float32) * 0.001
        ortho_group = l2_normalize(ortho_group)

        embs = np.vstack([q_emb[None], similar_group, ortho_group])  # (9, d)
        embs = l2_normalize(embs)

        selected = self.gen._greedy_diverse_select(embs, q_emb, n_keep=3)
        # 第 0 个是 q_emb 自身（cos=1），第 1 个应来自正交组（indices 5-8）
        assert selected[0] == 0
        assert selected[1] >= 5, "第二个选择应来自正交组（多样性更高）"


# ─────────────────────────────────────────────────────────────────────────────
# _check_dedup
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckDedup:

    def setup_method(self):
        self.gen = make_subquery_gen()

    def test_identical_embeddings_triggers_dedup(self):
        embs = np.ones((3, 16), dtype=np.float32)
        embs = l2_normalize(embs)
        assert self.gen._check_dedup(embs, threshold=0.95) is True

    def test_orthogonal_embeddings_no_dedup(self):
        d = 4
        embs = np.eye(d, dtype=np.float32)
        assert self.gen._check_dedup(embs, threshold=0.95) is False

    def test_single_embedding_no_dedup(self):
        embs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        assert self.gen._check_dedup(embs, threshold=0.95) is False

    def test_threshold_boundary(self):
        """cos=0.96 > threshold=0.95 → 触发 dedup。"""
        d = 16
        rng = np.random.default_rng(10)
        base = l2_normalize(rng.standard_normal((1, d)).astype(np.float32))
        # 构造与 base 余弦 ≈ 0.96 的向量（扰动 base）
        noise = rng.standard_normal((1, d)).astype(np.float32) * 0.1
        close = l2_normalize(base + noise)
        cos = float((base @ close.T)[0, 0])
        embs = np.vstack([base, close])
        triggered = self.gen._check_dedup(embs, threshold=0.95)
        if cos > 0.95:
            assert triggered is True
        else:
            assert triggered is False  # 若噪声太大导致 cos < 0.95，则不触发


# ─────────────────────────────────────────────────────────────────────────────
# generate() 端到端（Mock LLM）
# ─────────────────────────────────────────────────────────────────────────────

class TestSubqueryGeneratorEndToEnd:
    """
    通过 Mock LLM 验证 generate() 的端到端行为：
    LLM 返回固定文本，检验 SubqueryResult 的结构正确性。
    """

    def _make_gen_with_mock_llm(self, llm_output: str, n_keep: int = 5):
        """创建 SubqueryGenerator，LLM generate 返回 llm_output。"""
        d = 32
        n_generate = 15

        config = {
            "n_generate":      n_generate,
            "n_keep":          n_keep,
            "temperature":     0.7,
            "max_new_tokens":  64,
            "dedup_threshold": 0.95,
            "model":           "mock",
        }

        retriever = make_mock_retriever(n_generate, d=d)

        with patch("src.subquery_generator.AutoTokenizer") as MockTok, \
             patch("src.subquery_generator.AutoModelForCausalLM") as MockModel:

            mock_tok   = MagicMock()
            mock_model = MagicMock()
            MockTok.from_pretrained.return_value   = mock_tok
            MockModel.from_pretrained.return_value = mock_model

            gen = SubqueryGenerator(config, retriever)

        gen.retriever = retriever

        # Mock _llm_generate 直接返回解析好的子查询列表
        parsed = gen._parse_subqueries(llm_output)
        if not parsed:
            parsed = [f"subquery_{i}" for i in range(n_keep)]
        gen._llm_generate = MagicMock(return_value=parsed)

        return gen

    def test_result_has_correct_n_keep(self):
        llm_output = "\n".join([f"子查询 {i}，这是一个测试问题" for i in range(20)])
        gen = self._make_gen_with_mock_llm(llm_output, n_keep=5)
        result = gen.generate("测试查询")
        assert len(result.subqueries) == 5

    def test_result_embeddings_shape(self):
        n_keep = 4
        llm_output = "\n".join([f"子查询 {i}，这是一个测试问题" for i in range(20)])
        gen = self._make_gen_with_mock_llm(llm_output, n_keep=n_keep)
        result = gen.generate("测试查询")
        assert result.embeddings.shape == (n_keep, 32)

    def test_result_cos_matrix_shape(self):
        n_keep = 4
        llm_output = "\n".join([f"子查询 {i}，这是一个测试问题" for i in range(20)])
        gen = self._make_gen_with_mock_llm(llm_output, n_keep=n_keep)
        result = gen.generate("测试查询")
        assert result.cos_matrix.shape == (n_keep, n_keep)

    def test_cos_matrix_diagonal_near_one(self):
        """余弦矩阵对角线应为 1（自相似度）。"""
        llm_output = "\n".join([f"子查询 {i}，这是一个测试问题" for i in range(20)])
        gen = self._make_gen_with_mock_llm(llm_output, n_keep=4)
        result = gen.generate("测试查询")
        np.testing.assert_allclose(
            np.diag(result.cos_matrix), np.ones(4), atol=0.01
        )

    def test_llm_failure_fallback(self):
        """LLM 生成失败（返回空列表）时，应使用原始 query 填充。"""
        n_keep = 3
        d = 32
        config = {
            "n_generate":      10,
            "n_keep":          n_keep,
            "temperature":     0.7,
            "max_new_tokens":  64,
            "dedup_threshold": 0.95,
            "model":           "mock",
        }
        retriever = make_mock_retriever(10, d=d)

        with patch("src.subquery_generator.AutoTokenizer") as MockTok, \
             patch("src.subquery_generator.AutoModelForCausalLM") as MockModel:
            MockTok.from_pretrained.return_value   = MagicMock()
            MockModel.from_pretrained.return_value = MagicMock()
            gen = SubqueryGenerator(config, retriever)

        gen.retriever = retriever
        gen._llm_generate = MagicMock(return_value=[])  # 模拟 LLM 失败

        result = gen.generate("这是一个测试查询问题")
        # 退化时应有 n_keep 个子查询（均为原始 query）
        assert len(result.subqueries) == n_keep

    def test_result_is_subquery_result(self):
        llm_output = "\n".join([f"子查询 {i}，这是一个测试问题" for i in range(20)])
        gen = self._make_gen_with_mock_llm(llm_output, n_keep=4)
        result = gen.generate("测试查询")
        assert isinstance(result, SubqueryResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
