"""
graphrag_retriever.py
=====================
GraphRAG-Light：轻量级图增强检索器（无需预构建知识图谱）

设计思路
--------
全量 Microsoft GraphRAG 需要离线实体抽取 → 关系建图 → 社区检测，
代价极高。本实现在每次 query 时动态构建局部图：

  1. Dense 检索取 Top-N 候选（复用已有 FAISS 索引）
  2. 从 N 个候选 chunk 中提取名词短语 / 实体（轻量 NLP）
  3. 构建 chunk-entity 二部图，运行个性化 PageRank（以 query 实体为种子）
  4. 最终得分 = α × cos(chunk, query) + (1-α) × pagerank(chunk)
  5. 按最终得分排序输出 Top-K 或 Top-200

与 GeoUtility 的配合
--------------------
作为初筛检索器（返回 Top-200），后续由 GeoUtility 贪心选 Top-5：
  GraphRAG-Light → top-200 → GeoUtility → top-5

也可直接截取 Top-5 作为基线对比：
  GraphRAG-Light → top-5
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 实体提取工具（轻量版，无需 spacy 模型下载）
# ─────────────────────────────────────────────────────────────────────────────

def _extract_noun_phrases(text: str, max_len: int = 3) -> List[str]:
    """
    基于规则的轻量名词短语提取。
    - 大写词组（专有名词）
    - 引号内容
    - 4~30 字符的连续字母词
    无需外部模型，适合快速实验。
    """
    phrases = set()

    # 专有名词（首字母大写连续词组，长度 1~3 词）
    cap_pattern = r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,' + str(max_len - 1) + r'})\b'
    for m in re.finditer(cap_pattern, text):
        phrases.add(m.group(1).lower().strip())

    # 引号内容（通常是专有名词/术语）
    for m in re.finditer(r'["\']([^"\']{3,40})["\']', text):
        phrases.add(m.group(1).lower().strip())

    # 过滤停用词和过短词
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "need",
        "it", "its", "he", "she", "they", "we", "you", "i", "my",
        "our", "their", "his", "her", "in", "on", "at", "of", "to",
        "for", "from", "with", "by", "as", "and", "or", "but", "not",
        "this", "that", "these", "those", "such", "so", "if", "when",
        "where", "what", "who", "which", "how", "because", "while",
    }
    filtered = {p for p in phrases if p not in stopwords and len(p) >= 3}
    return list(filtered)


# ─────────────────────────────────────────────────────────────────────────────
# GraphRAG-Light 检索器
# ─────────────────────────────────────────────────────────────────────────────

class GraphRAGRetriever:
    """
    轻量级图增强检索器。

    Parameters
    ----------
    embedding_model
        支持 .encode(texts) -> np.ndarray 的 embedding 模型。
    alpha : float
        余弦相似度权重（1-alpha 为 PageRank 权重）。
        alpha=1.0 退化为纯余弦检索；alpha=0.0 退化为纯图检索。
    damping : float
        PageRank 阻尼系数（默认 0.85）。
    pr_iter : int
        PageRank 迭代次数（默认 30）。
    entity_weight : float
        chunk-entity 图构建时实体权重（默认 1.0，可设为 TF-IDF 权重）。
    """

    def __init__(
        self,
        embedding_model=None,
        alpha: float = 0.6,
        damping: float = 0.85,
        pr_iter: int = 30,
        entity_weight: float = 1.0,
    ):
        self.embedding_model = embedding_model
        self.alpha = alpha
        self.damping = damping
        self.pr_iter = pr_iter
        self.entity_weight = entity_weight

    # ─────────────────────────────────────────────────────────────────────────
    # Embedding 工具
    # ─────────────────────────────────────────────────────────────────────────

    def _encode(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_model is not None, \
            "embedding_model must be provided"
        embs = self.embedding_model.encode(texts)
        return np.array(embs, dtype=np.float32)

    def _cosine_sim(self, a: np.ndarray, B: np.ndarray) -> np.ndarray:
        """向量 a (d,) 与矩阵 B (N, d) 的余弦相似度 -> (N,)"""
        a_n = a / (np.linalg.norm(a) + 1e-10)
        B_n = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
        return B_n @ a_n

    # ─────────────────────────────────────────────────────────────────────────
    # 图构建 & PageRank
    # ─────────────────────────────────────────────────────────────────────────

    def _build_graph(
        self,
        chunks: List[str],
        query_entities: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建 chunk-entity 二部图，返回：
          - chunk_entity_mat : (N, E) 二部图邻接矩阵（归一化）
          - seed_vec         : (N,) 个性化 PageRank 种子向量（基于 query 实体覆盖）

        节点投影到 chunk 侧后运行 chunk-chunk 传播。
        """
        N = len(chunks)

        # 抽取每个 chunk 的实体
        chunk_entities: List[List[str]] = [_extract_noun_phrases(c) for c in chunks]

        # 建立实体词汇表
        all_entities: Dict[str, int] = {}
        for ents in chunk_entities:
            for e in ents:
                if e not in all_entities:
                    all_entities[e] = len(all_entities)
        E = len(all_entities)

        if E == 0:
            # 无实体：退化为均匀分布
            return np.zeros((N, 0), dtype=np.float32), np.ones(N, dtype=np.float32) / N

        # chunk-entity 邻接矩阵 (N, E)
        A = np.zeros((N, E), dtype=np.float32)
        for i, ents in enumerate(chunk_entities):
            for e in ents:
                if e in all_entities:
                    A[i, all_entities[e]] += self.entity_weight
        # 行归一化（每个 chunk 的实体权重求和为 1）
        row_sum = A.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        A = A / row_sum

        # chunk-chunk 传播矩阵 M = A × A^T (N, N)
        M = A @ A.T  # (N, N)
        # 列归一化
        col_sum = M.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1
        M = M / col_sum

        # 个性化种子向量：query 实体命中的 chunk 获得更高初始权重
        seed = np.ones(N, dtype=np.float32) / N  # 均匀基底
        if query_entities:
            query_ent_idx = [all_entities[e] for e in query_entities if e in all_entities]
            if query_ent_idx:
                # chunk 中包含 query 实体数量越多，种子权重越高
                bonus = A[:, query_ent_idx].sum(axis=1)  # (N,)
                if bonus.sum() > 1e-10:
                    bonus = bonus / bonus.sum()
                    seed = 0.5 * seed + 0.5 * bonus

        return M, seed

    def _pagerank(
        self,
        M: np.ndarray,
        seed: np.ndarray,
    ) -> np.ndarray:
        """
        个性化 PageRank（Power Iteration）。

        pr = damping × M @ pr + (1 - damping) × seed

        Returns (N,) 归一化后的 PR 分数。
        """
        N = len(seed)
        pr = seed.copy()

        if M.shape[0] == 0 or M.shape[1] == 0:
            return pr

        for _ in range(self.pr_iter):
            pr_new = self.damping * (M @ pr) + (1 - self.damping) * seed
            if np.linalg.norm(pr_new - pr) < 1e-6:
                pr = pr_new
                break
            pr = pr_new

        # 归一化到 [0, 1]
        pr_min, pr_max = pr.min(), pr.max()
        if pr_max > pr_min + 1e-10:
            pr = (pr - pr_min) / (pr_max - pr_min)
        else:
            pr = np.ones(N, dtype=np.float32) / N

        return pr

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ─────────────────────────────────────────────────────────────────────────

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        query_emb: Optional[np.ndarray] = None,
        chunk_embs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        对候选 chunk 打分，返回 (N,) float 数组，越高越好。

        Parameters
        ----------
        query            : 查询文本
        candidate_chunks : 候选 chunk 文本列表
        query_emb        : 预计算的 query embedding（可选）
        chunk_embs       : 预计算的 chunk embeddings（可选）

        Returns
        -------
        scores : (N,) float32
        """
        N = len(candidate_chunks)
        if N == 0:
            return np.array([], dtype=np.float32)

        # ── 余弦相似度 ──
        if query_emb is None:
            query_emb = self._encode([query])[0]
        if chunk_embs is None:
            chunk_embs = self._encode(candidate_chunks)

        cos_scores = self._cosine_sim(query_emb, chunk_embs)  # (N,)
        # 归一化到 [0, 1]
        cos_min, cos_max = cos_scores.min(), cos_scores.max()
        if cos_max > cos_min + 1e-10:
            cos_norm = (cos_scores - cos_min) / (cos_max - cos_min)
        else:
            cos_norm = np.ones(N, dtype=np.float32) * 0.5

        # ── 图 PageRank ──
        if self.alpha < 1.0 - 1e-6:
            query_entities = _extract_noun_phrases(query)
            M, seed = self._build_graph(candidate_chunks, query_entities)
            pr_scores = self._pagerank(M, seed)
        else:
            pr_scores = np.zeros(N, dtype=np.float32)

        # ── 融合 ──
        final_scores = self.alpha * cos_norm + (1.0 - self.alpha) * pr_scores
        return final_scores.astype(np.float32)

    def rerank(
        self,
        query: str,
        candidate_chunks: List[str],
        top_k: int,
        query_emb: Optional[np.ndarray] = None,
        chunk_embs: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        对候选集重排序，返回 Top-K 个 chunk（按分数降序）。

        Parameters
        ----------
        query            : 查询文本
        candidate_chunks : 候选 chunk 列表（已由 Dense 检索初筛）
        top_k            : 返回数量
        query_emb        : 预计算 query embedding（可选）
        chunk_embs       : 预计算 chunk embeddings（可选）

        Returns
        -------
        List[str] 按分数降序排列的 Top-K chunk
        """
        if not candidate_chunks:
            return []

        scores = self.score_chunks(
            query=query,
            candidate_chunks=candidate_chunks,
            query_emb=query_emb,
            chunk_embs=chunk_embs,
        )

        top_k = min(top_k, len(candidate_chunks))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [candidate_chunks[i] for i in top_indices]
