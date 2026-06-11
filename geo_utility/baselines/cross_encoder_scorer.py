"""
cross_encoder_scorer.py
=======================
方案 C：跨编码器重排序打分器（Cross-Encoder Reranking）。

与双编码器（Bi-Encoder）相比，跨编码器将 Query 与 Chunk 拼接后联合编码，
可捕捉词级别的交互信号，理论相关性建模能力更强。

支持两种选择策略：
  - pure_score  : 直接按 Cross-Encoder 分数 Top-K 截取（默认）
  - mmr         : 在 CE 分数基础上加入 MMR 多样性惩罚（MMR-CE 变体）

支持模型：
  - BAAI/bge-reranker-v2-m3      （推荐，多语言）
  - cross-encoder/ms-marco-MiniLM-L-6-v2  （轻量英文版）
  - Qwen3-Reranker-0.6B          （同系列，生态一致）
  - 任意 sentence-transformers CrossEncoder 兼容模型
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class CrossEncoderScorer:
    """
    跨编码器重排序打分器。

    Parameters
    ----------
    model_name_or_path : str
        CrossEncoder 模型路径或 HuggingFace Hub 名称。
        默认使用 BAAI/bge-reranker-v2-m3。
    device : str
        推理设备，如 "cuda:0" 或 "cpu"。默认自动检测。
    batch_size : int
        批推理大小，控制显存占用。默认 32。
    max_length : int
        Query + Chunk 拼接后的最大 token 长度。默认 512。
    diversity_mode : str
        多样性模式："none"（纯分数）或 "mmr"（MMR-CE 变体）。
    mmr_lambda : float
        MMR 权衡参数，λ ∈ [0,1]。值越大越重视相关性，值越小越重视多样性。
        仅在 diversity_mode="mmr" 时生效。默认 0.7。
    embedding_model
        用于 MMR 多样性计算的 Bi-Encoder embedding 模型（支持 .encode()）。
        仅在 diversity_mode="mmr" 时需要。
    """

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
        diversity_mode: str = "none",
        mmr_lambda: float = 0.7,
        embedding_model=None,
    ):
        self.model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.max_length = max_length
        self.diversity_mode = diversity_mode
        self.mmr_lambda = mmr_lambda
        self.embedding_model = embedding_model

        # 设备自动检测
        if device is None:
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        self._model = None  # 懒加载

    def _load_model(self):
        """懒加载 CrossEncoder 模型"""
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            logger.info(
                f"Loading CrossEncoder: {self.model_name_or_path} on {self.device}"
            )
            self._model = CrossEncoder(
                self.model_name_or_path,
                max_length=self.max_length,
                device=self.device,
            )
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for CrossEncoderScorer.\n"
                "Install with: pip install sentence-transformers"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CrossEncoder model '{self.model_name_or_path}': {e}\n"
                f"Make sure the model path exists or the HuggingFace Hub model name is correct."
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 核心打分接口
    # ─────────────────────────────────────────────────────────────────────────

    def score_chunks(
        self,
        query: str,
        candidate_chunks: List[str],
        selected_chunks: Optional[List[str]] = None,
    ) -> List[float]:
        """
        对所有候选 chunk 进行 Cross-Encoder 打分。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]   候选 chunk 文本列表
        selected_chunks  : List[str]   已选 chunk（纯分数模式下忽略此参数）

        Returns
        -------
        List[float]  与 candidate_chunks 等长的相关性分数列表
        """
        if not candidate_chunks:
            return []

        self._load_model()

        # 构造 (query, chunk) 对
        pairs = [(query, chunk) for chunk in candidate_chunks]

        # 批量推理
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        return scores.tolist() if hasattr(scores, "tolist") else list(scores)

    # ─────────────────────────────────────────────────────────────────────────
    # 选择接口
    # ─────────────────────────────────────────────────────────────────────────

    def select_topk(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
    ) -> List[str]:
        """
        按 Cross-Encoder 分数选出 Top-K chunks（纯分数模式）。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        k                : int

        Returns
        -------
        List[str]  按相关性降序排列的 Top-K chunk 列表
        """
        if not candidate_chunks:
            return []
        k = min(k, len(candidate_chunks))

        scores = self.score_chunks(query, candidate_chunks)
        sorted_indices = np.argsort(scores)[::-1][:k]
        return [candidate_chunks[i] for i in sorted_indices]

    def select_mmr(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
        lambda_param: Optional[float] = None,
    ) -> List[str]:
        """
        MMR-CE：在 Cross-Encoder 相关性分数基础上加入余弦多样性惩罚。

        公式：
            score_MMR(c_i) = λ · CE(q, c_i) - (1-λ) · max_{s∈S} cos(c_i, s)

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        k                : int
        lambda_param     : float | None  覆盖默认 mmr_lambda

        Returns
        -------
        List[str]
        """
        if not candidate_chunks:
            return []
        k = min(k, len(candidate_chunks))
        lam = lambda_param if lambda_param is not None else self.mmr_lambda

        # Cross-Encoder 相关性分数（归一化到 [0,1]）
        ce_scores = np.array(self.score_chunks(query, candidate_chunks))
        ce_min, ce_max = ce_scores.min(), ce_scores.max()
        ce_range = ce_max - ce_min
        if ce_range > 1e-9:
            ce_scores_norm = (ce_scores - ce_min) / ce_range
        else:
            ce_scores_norm = np.ones_like(ce_scores)

        # 获取 Bi-Encoder embeddings（用于多样性计算）
        if self.embedding_model is not None:
            cand_embs = np.array(self.embedding_model.encode(candidate_chunks), dtype=np.float32)
            # 归一化
            norms = np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-10
            cand_embs = cand_embs / norms
        else:
            # 无 embedding model 时退化为纯 CE 排序
            logger.warning(
                "MMR mode requires embedding_model for diversity computation. "
                "Falling back to pure CE score ranking."
            )
            return self.select_topk(query, candidate_chunks, k)

        remaining = list(range(len(candidate_chunks)))
        selected_indices: List[int] = []
        selected_embs: List[np.ndarray] = []

        for _ in range(k):
            if not remaining:
                break

            best_score = -np.inf
            best_idx = -1

            for i in remaining:
                rel_score = ce_scores_norm[i]
                # 多样性：与已选集合最大余弦相似度
                if selected_embs:
                    S_embs = np.stack(selected_embs)  # (s, d)
                    max_sim = float(np.max(S_embs @ cand_embs[i]))
                else:
                    max_sim = 0.0

                mmr_score = lam * rel_score - (1 - lam) * max_sim
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected_indices.append(best_idx)
            selected_embs.append(cand_embs[best_idx])
            remaining.remove(best_idx)

        return [candidate_chunks[i] for i in selected_indices]

    def greedy_select(
        self,
        query: str,
        candidate_chunks: List[str],
        k: int,
    ) -> List[str]:
        """
        统一选择入口，根据 diversity_mode 分发到对应策略。

        Parameters
        ----------
        query            : str
        candidate_chunks : List[str]
        k                : int

        Returns
        -------
        List[str]
        """
        if self.diversity_mode == "mmr":
            return self.select_mmr(query, candidate_chunks, k)
        else:
            return self.select_topk(query, candidate_chunks, k)
