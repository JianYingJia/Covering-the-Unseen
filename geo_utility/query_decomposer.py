"""
query_decomposer.py
===================
Query 子需求分解模块 — v3（两阶段生成）

将单个 query 分解为多个语义分散的子查询，使 query 侧具有分布意义，
供最优传输模块使用。

v3 核心变化：
  - 引入「两阶段子查询生成」以保证经验分布的几何分散性
    Stage 1：LLM 单次生成 2m 个候选子查询（多样性提示）
    Stage 2：贪心最大最小余弦距离筛选保留 m 个
  - 添加退化质量检验（τ=0.95）
  - 保留检索近似作为 LLM 不可用时的 fallback
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _query_hash(query: str) -> str:
    """生成 query 的短 hash，用于缓存 key"""
    return hashlib.md5(query.encode("utf-8")).hexdigest()[:12]


def _cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    计算两组向量的余弦相似度矩阵。

    A : (m, d)
    B : (n, d)
    Returns (m, n)
    """
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return A_norm @ B_norm.T


def _cosine_sim_vec(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    计算向量 a (d,) 与矩阵 B (n, d) 每行的余弦相似度。

    Returns (n,)
    """
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return B_norm @ a_norm


# ─────────────────────────────────────────────────────────────────────────────
# 贪心最大最小余弦距离筛选
# ─────────────────────────────────────────────────────────────────────────────

def greedy_maxmin_cosine_select(
    candidate_embs: np.ndarray,
    query_emb: np.ndarray,
    n_keep: int,
) -> List[int]:
    """
    Stage 2：贪心最大最小余弦距离筛选（max-min cosine diversity）。

    流程：
      1. 第一个选择与 Q 余弦相似度最高的子查询（保证相关性）
      2. 后续每轮选与已选子查询集合中最大余弦相似度最小的候选（最大分散）

    Parameters
    ----------
    candidate_embs : (N, d)  候选子查询 embeddings
    query_emb      : (d,)    原始 query embedding
    n_keep         : int     最终保留数量

    Returns
    -------
    List[int]  选中的候选索引列表（长度 min(n_keep, N)）
    """
    N = len(candidate_embs)
    n_keep = min(n_keep, N)
    if n_keep <= 0:
        return []

    # 所有候选与 Q 的余弦相似度
    sim_to_q = _cosine_sim_vec(query_emb, candidate_embs)  # (N,)

    # 候选间余弦相似度矩阵
    cos_mat = _cosine_sim_matrix(candidate_embs, candidate_embs)  # (N, N)

    selected = []
    remaining = list(range(N))

    # Step 1：选与 Q 最相似的
    first = int(np.argmax(sim_to_q))
    selected.append(first)
    remaining.remove(first)

    # Step 2+：最大最小余弦距离
    while len(selected) < n_keep and remaining:
        # 对每个候选，计算与已选集合的最大余弦相似度
        max_sims = np.max(cos_mat[remaining][:, selected], axis=1)  # (|remaining|,)
        # 选最大余弦距离（即最小最大相似度）最大的候选
        best_local = int(np.argmin(max_sims))
        best_global = remaining[best_local]
        selected.append(best_global)
        remaining.remove(best_global)

    return selected


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1：LLM 多样性提示生成候选子查询
# ─────────────────────────────────────────────────────────────────────────────

_DIVERSITY_PROMPT_EN = (
    "Given the following question: {query}\n\n"
    "Please generate {n_generate} sub-questions that together cover all the "
    "information needed to answer the original question. Requirements:\n"
    "1. Each sub-question should cover a DIFFERENT aspect of information needs\n"
    "2. Sub-questions should span different types: background knowledge, specific "
    "facts, causal reasoning, comparative analysis, etc.\n"
    "3. Adjacent sub-questions must NOT have semantic repetition\n\n"
    "Output ONLY a numbered list of sub-questions, one per line. "
    "Do not include any other text."
)


def _parse_llm_subqueries(raw: str, n_generate: int) -> List[str]:
    """解析 LLM 输出的子查询列表"""
    lines = raw.strip().split("\n")
    subqueries = []
    prefixes = [f"{i}." for i in range(1, n_generate + 5)] + \
               [f"{i})" for i in range(1, n_generate + 5)] + \
               ["- ", "* ", "• "]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        for pref in prefixes:
            if line.startswith(pref):
                line = line[len(pref):].strip()
                break
        if line:
            subqueries.append(line)
    return subqueries


def generate_subqueries_stage1(
    query: str,
    llm,
    n_generate: int = 20,
    cache_dir: Optional[str] = None,
) -> List[str]:
    """
    Stage 1：LLM 单次调用生成 n_generate 个多样性候选子查询。

    Parameters
    ----------
    query      : str   原始问题
    llm        : LLM 对象，需支持 .generate([prompt]) -> [str]
    n_generate : int   目标生成数量
    cache_dir  : str | None  文本级缓存目录

    Returns
    -------
    List[str]  候选子查询列表
    """
    # ── 检查缓存 ──
    cache_file = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = f"{_query_hash(query)}_n{n_generate}"
        cache_file = os.path.join(cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("query") == query and data.get("n_generate") == n_generate:
                    return data["subqueries"]
            except Exception:
                pass

    # ── 构造 prompt ──
    prompt = _DIVERSITY_PROMPT_EN.format(query=query, n_generate=n_generate)

    try:
        responses = llm.generate([prompt])
        raw = responses[0] if responses else ""
    except Exception as e:
        logger.warning(f"LLM subquery generation failed: {e}. Returning query itself.")
        return [query]

    candidates = _parse_llm_subqueries(raw, n_generate)
    if not candidates:
        candidates = [query]

    # ── 写缓存 ──
    if cache_file is not None:
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"query": query, "n_generate": n_generate,
                           "subqueries": candidates}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# 两阶段子查询生成（主接口）
# ─────────────────────────────────────────────────────────────────────────────

def generate_diverse_subqueries_twostage(
    query: str,
    llm,
    embedding_model,
    n_generate: int = 20,
    n_keep: int = 10,
    dedup_threshold: float = 0.95,
    cache_dir_text: Optional[str] = None,
    cache_dir_emb: Optional[str] = None,
) -> Tuple[np.ndarray, bool]:
    """
    两阶段子查询生成：
      Stage 1 — LLM 生成 n_generate 个候选子查询
      Stage 2 — 贪心最大最小余弦距离筛选保留 n_keep 个

    Parameters
    ----------
    query           : str   原始问题
    llm             : LLM 对象（.generate([prompt]) -> [str]）
    embedding_model : embedding 对象（.encode(texts) -> ndarray）
    n_generate      : int   Stage 1 生成总数（建议 2×n_keep）
    n_keep          : int   Stage 2 保留数量
    dedup_threshold : float 退化检验阈值（默认 0.95）
    cache_dir_text  : str | None  Stage 1 文本缓存目录
    cache_dir_emb   : str | None  Stage 2 embedding 缓存目录

    Returns
    -------
    sub_embs     : np.ndarray (n_keep, d)  子查询 embeddings
    degenerate   : bool  True 表示子查询分布退化（任意两点余弦相似度 > threshold）
    """
    # ── 检查 embedding 缓存 ──
    if cache_dir_emb is not None:
        cache_key = f"{_query_hash(query)}_ng{n_generate}_nk{n_keep}"
        emb_path = os.path.join(cache_dir_emb, f"{cache_key}_emb.npy")
        meta_path = os.path.join(cache_dir_emb, f"{cache_key}_meta.json")
        if os.path.exists(emb_path) and os.path.exists(meta_path):
            try:
                embs = np.load(emb_path)
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                return embs, meta.get("degenerate", False)
            except Exception:
                pass
    else:
        emb_path, meta_path = None, None

    # ── Stage 1：LLM 生成候选 ──
    candidates = generate_subqueries_stage1(
        query, llm, n_generate=n_generate, cache_dir=cache_dir_text
    )

    if not candidates:
        # 降级：返回 query 本身
        q_emb = np.array(embedding_model.encode([query]), dtype=np.float32)
        return q_emb, False

    # ── 对候选编码 ──
    try:
        cand_embs = np.array(embedding_model.encode(candidates), dtype=np.float32)
    except Exception as e:
        logger.warning(f"Embedding of subqueries failed: {e}. Using query itself.")
        q_emb = np.array(embedding_model.encode([query]), dtype=np.float32)
        return q_emb, False

    # ── Stage 2：贪心最大最小余弦距离筛选 ──
    query_emb = np.array(embedding_model.encode([query]), dtype=np.float32)[0]
    selected_idx = greedy_maxmin_cosine_select(cand_embs, query_emb, n_keep)
    sub_embs = cand_embs[selected_idx]

    # ── 退化质量检验 ──
    degenerate = False
    if len(sub_embs) >= 2:
        cos_mat = _cosine_sim_matrix(sub_embs, sub_embs)   # (k, k)
        # 取上三角（排除对角线）
        triu = cos_mat[np.triu_indices(len(sub_embs), k=1)]
        if np.any(triu > dedup_threshold):
            degenerate = True
            logger.warning(
                f"[SubQuery] Degeneration detected for query '{query[:60]}': "
                f"max pairwise cosine = {triu.max():.4f} > {dedup_threshold}"
            )

    # ── 写 embedding 缓存 ──
    if cache_dir_emb is not None and emb_path is not None:
        os.makedirs(cache_dir_emb, exist_ok=True)
        try:
            np.save(emb_path, sub_embs)
            with open(meta_path, "w") as f:
                json.dump({"query": query, "degenerate": degenerate}, f)
        except Exception:
            pass

    return sub_embs, degenerate


# ─────────────────────────────────────────────────────────────────────────────
# 检索近似（轻量 fallback，无需 LLM）
# ─────────────────────────────────────────────────────────────────────────────

def decompose_query_retrieval(
    query_emb: np.ndarray,
    all_chunk_embs: np.ndarray,
    topk: int = 10,
) -> np.ndarray:
    """
    无需 LLM 的轻量替代方案：
    用 query 的 Top-K 相关 chunk embeddings 近似子需求分布。

    Parameters
    ----------
    query_emb      : (d,)   query 的 embedding
    all_chunk_embs : (N, d) 所有候选 chunk 的 embeddings
    topk           : int    近似分布大小

    Returns
    -------
    np.ndarray  shape (topk, d)  子需求分布矩阵
    """
    k = min(topk, len(all_chunk_embs))
    if k == 0:
        return query_emb.reshape(1, -1)

    sims = _cosine_sim_vec(query_emb, all_chunk_embs)   # (N,)
    idx = np.argsort(sims)[::-1][:k]
    return all_chunk_embs[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 子需求 Embedding 缓存工具（兼容接口）
# ─────────────────────────────────────────────────────────────────────────────

class SubQueryEmbeddingCache:
    """
    离线预计算子需求 embeddings 并缓存到磁盘，在线推理直接加载。

    用法（离线预计算）：
        cache = SubQueryEmbeddingCache(cache_dir="cache/subqueries/")
        cache.precompute(queries, llm, embedding_model, n_generate=20, n_keep=10)

    用法（在线加载）：
        embs = cache.load(query)   # 返回 (m, d) numpy 数组
    """

    def __init__(self, cache_dir: str = "cache/subqueries/"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _emb_path(self, query: str) -> str:
        return os.path.join(self.cache_dir, f"{_query_hash(query)}_emb.npy")

    def _meta_path(self, query: str) -> str:
        return os.path.join(self.cache_dir, f"{_query_hash(query)}_meta.json")

    def exists(self, query: str) -> bool:
        return os.path.exists(self._emb_path(query))

    def save(self, query: str, subquery_embs: np.ndarray,
             degenerate: bool = False) -> None:
        np.save(self._emb_path(query), subquery_embs)
        with open(self._meta_path(query), "w") as f:
            json.dump({"query": query, "degenerate": degenerate}, f)

    def load(self, query: str) -> Optional[np.ndarray]:
        path = self._emb_path(query)
        if not os.path.exists(path):
            return None
        return np.load(path)

    def load_with_meta(self, query: str) -> Tuple[Optional[np.ndarray], bool]:
        embs = self.load(query)
        if embs is None:
            return None, False
        meta_path = self._meta_path(query)
        degenerate = False
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                degenerate = meta.get("degenerate", False)
            except Exception:
                pass
        return embs, degenerate

    def precompute(
        self,
        queries: List[str],
        llm,
        embedding_model,
        n_generate: int = 20,
        n_keep: int = 10,
        dedup_threshold: float = 0.95,
        cache_dir_text: Optional[str] = None,
    ) -> None:
        """
        离线批量预计算所有 query 的两阶段子查询 embeddings。
        """
        for query in queries:
            if self.exists(query):
                continue
            embs, degenerate = generate_diverse_subqueries_twostage(
                query=query,
                llm=llm,
                embedding_model=embedding_model,
                n_generate=n_generate,
                n_keep=n_keep,
                dedup_threshold=dedup_threshold,
                cache_dir_text=cache_dir_text,
            )
            self.save(query, embs, degenerate=degenerate)
            logger.info(
                f"Precomputed subquery embs for: '{query[:60]}' "
                f"| n_keep={len(embs)} | degenerate={degenerate}"
            )
