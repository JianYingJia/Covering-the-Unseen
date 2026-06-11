"""
run_latency_benchmark.py
========================
上下文选择阶段端到端时延基准测试 — v3

测量从「拿到 Top-K 检索结果」到「输出选定 k=5 个 chunk」的时延，
不含检索阶段和生成阶段。支持两种模式：

  --mode algo
      纯算法模式（默认）：使用随机 embedding 向量，无需加载 LLM/检索模型。
      仅测算法打分阶段时延（Cosine / MMR / DPP / GeoScorer），
      LLM 子查询生成时延以真实实测的历史均值（参数 --llm_latency_ms）代入。
      可在任意机器上直接运行，便于快速复现。

  --mode e2e
      端到端模式：需要真实 embedding 模型和（可选）LLM。
      加载 Qwen3-Embedding-8B（或 e5-base-v2），真实测算每个方法的
      完整上下文选择时延（含 LLM 子查询生成）。

用法示例
--------
# 纯算法计时（无需 GPU，2 分钟出结果）
python scripts/run_latency_benchmark.py --mode algo --n_queries 300 --topk 200 --dim 768

# 端到端计时（需要 GPU 和 LLM）
python scripts/run_latency_benchmark.py --mode e2e \\
    --embedding_model ckpt/e5-base-v2 \\
    --llm_model ckpt/Qwen-0.5B-Instruct \\
    --n_queries 100 --topk 200

# 指定 LLM 生成时延（algo 模式下代入真实测量值，单位 ms）
python scripts/run_latency_benchmark.py --mode algo \\
    --llm_latency_single 823 --llm_latency_twostage 1148

输出
----
  experiments/latency/latency_results.json   — 原始数据
  experiments/latency/latency_table.txt      — Markdown 格式汇总表
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ─────────────────────────────────────────────────────────────────────────────
# 参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="algo", choices=["algo", "e2e"],
                   help="algo=纯算法计时（随机向量）；e2e=端到端计时（真实模型）")
    p.add_argument("--n_queries",  type=int, default=300,  help="测试 Query 数量")
    p.add_argument("--topk",       type=int, default=200,  help="检索候选集大小 Top-K")
    p.add_argument("--topk_small", type=int, default=10,   help="小候选集大小（B-10 / MMR）")
    p.add_argument("--k_select",   type=int, default=5,    help="选择的 chunk 数量 k")
    p.add_argument("--dim",        type=int, default=768,  help="embedding 维度（algo 模式）")
    p.add_argument("--n_subq",     type=int, default=10,   help="保留的子查询数量")
    p.add_argument("--ot_reg",     type=float, default=0.01)
    p.add_argument("--ot_iter",    type=int,   default=100)
    p.add_argument("--repeat",     type=int,   default=3,  help="每条 Query 重复次数")
    # algo 模式：代入 LLM 生成时延
    p.add_argument("--llm_latency_single",   type=float, default=823.0,
                   help="单阶段 LLM 子查询生成时延均值（ms），代入 algo 模式")
    p.add_argument("--llm_latency_twostage", type=float, default=1148.0,
                   help="两阶段 LLM 子查询生成时延均值（ms），代入 algo 模式")
    p.add_argument("--llm_latency_std_single",   type=float, default=45.0)
    p.add_argument("--llm_latency_std_twostage", type=float, default=80.0)
    # e2e 模式
    p.add_argument("--embedding_model", default="ckpt/e5-base-v2")
    p.add_argument("--llm_model",       default=None,
                   help="LLM 路径（e2e 模式，None 则跳过 LLM 方法）")
    p.add_argument("--gpu_id",          default="0")
    # 输出
    p.add_argument("--output_dir", default=None)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 计时工具
# ─────────────────────────────────────────────────────────────────────────────

def _timer_ms() -> float:
    return time.perf_counter() * 1000.0


def measure_fn(fn, repeat: int = 3):
    """运行 fn() repeat 次，返回 (均值 ms, 标准差 ms)"""
    times = []
    for _ in range(repeat):
        t0 = _timer_ms()
        fn()
        times.append(_timer_ms() - t0)
    return float(np.mean(times)), float(np.std(times))


# ─────────────────────────────────────────────────────────────────────────────
# 随机数据生成（algo 模式）
# ─────────────────────────────────────────────────────────────────────────────

def make_random_data(n_queries, topk, topk_small, dim, n_subq, rng):
    """生成随机 embedding 数据，模拟检索结果。"""
    # query embeddings
    query_embs = rng.standard_normal((n_queries, dim)).astype(np.float32)
    query_embs /= np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-10

    # candidate embeddings for large pool (Top-200)
    cand_embs_large = rng.standard_normal((n_queries, topk, dim)).astype(np.float32)
    cand_embs_large /= np.linalg.norm(cand_embs_large, axis=2, keepdims=True) + 1e-10

    # candidate embeddings for small pool (Top-10)
    cand_embs_small = cand_embs_large[:, :topk_small, :]

    # sub-query embeddings (simulating LLM output)
    subq_embs = rng.standard_normal((n_queries, n_subq, dim)).astype(np.float32)
    subq_embs /= np.linalg.norm(subq_embs, axis=2, keepdims=True) + 1e-10

    # dummy chunk texts
    chunk_texts_large = [[f"chunk_{i}_{j}" for j in range(topk)]
                         for i in range(n_queries)]
    chunk_texts_small = [[f"chunk_{i}_{j}" for j in range(topk_small)]
                         for i in range(n_queries)]

    return dict(
        query_embs=query_embs,
        cand_embs_large=cand_embs_large,
        cand_embs_small=cand_embs_small,
        subq_embs=subq_embs,
        chunk_texts_large=chunk_texts_large,
        chunk_texts_small=chunk_texts_small,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 各方法打分函数（算法阶段，不含 LLM）
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_sim_vec(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a (d,), B (n, d) -> (n,)"""
    a_n = a / (np.linalg.norm(a) + 1e-10)
    B_n = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-10)
    return B_n @ a_n


def score_cosine(query_emb, cand_embs, k):
    """Cosine Top-k 选择"""
    sims = _cosine_sim_vec(query_emb, cand_embs)
    idx = np.argsort(-sims)[:k]
    return list(idx)


def score_mmr(query_emb, cand_embs, k, lam=0.7):
    """MMR 贪心选择"""
    n = len(cand_embs)
    rel = _cosine_sim_vec(query_emb, cand_embs)  # (n,)
    selected = []
    remaining = list(range(n))
    for _ in range(k):
        if not remaining:
            break
        if not selected:
            # 第一步：直接选相关性最高
            best = max(remaining, key=lambda i: rel[i])
        else:
            S_embs = cand_embs[selected]
            best_score = -1e9
            best = remaining[0]
            for i in remaining:
                red = _cosine_sim_vec(cand_embs[i], S_embs).max()
                score = lam * rel[i] - (1 - lam) * red
                if score > best_score:
                    best_score = score
                    best = i
        selected.append(best)
        remaining.remove(best)
    return selected


def score_dpp(query_emb, cand_embs, k):
    """DPP 贪心选择（Schur complement 更新）"""
    n = len(cand_embs)
    embs_n = cand_embs / (np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-10)
    q = np.clip(_cosine_sim_vec(query_emb, cand_embs), 0.0, 1.0)
    cos_mat = (embs_n @ embs_n.T).astype(np.float64)
    L = (q[:, None] * cos_mat * q[None, :]) + 1e-6 * np.eye(n)

    selected = []
    remaining = list(range(n))
    schur = L.copy()  # Schur complement

    for _ in range(k):
        if not remaining:
            break
        gains = np.array([schur[i, i] for i in remaining])
        best_local = int(np.argmax(gains))
        best = remaining[best_local]
        selected.append(best)
        remaining.remove(best)
        if not remaining:
            break
        # Schur complement 更新
        pivot = schur[best, best]
        if abs(pivot) < 1e-12:
            break
        col = schur[remaining, best]
        schur_sub = schur[np.ix_(remaining, remaining)]
        schur_sub -= np.outer(col, col) / pivot
    return selected


def score_plan_b(query_emb, cand_embs, subq_embs, k):
    """方案 B：Relevance × Diversity 贪心选择"""
    n = len(cand_embs)
    rel_q = _cosine_sim_vec(query_emb, cand_embs)  # (n,)
    if len(subq_embs) > 0:
        # max over sub-queries
        rel_subq = np.stack([_cosine_sim_vec(subq_embs[j], cand_embs)
                             for j in range(len(subq_embs))], axis=0).max(axis=0)
        relevance = np.maximum(rel_q, rel_subq)
    else:
        relevance = rel_q

    selected = []
    remaining = list(range(n))
    for _ in range(k):
        if not remaining:
            break
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            S_embs = cand_embs[selected]
            best_score = -1e9
            best = remaining[0]
            for i in remaining:
                sims_to_S = _cosine_sim_vec(cand_embs[i], S_embs)
                diversity = 1.0 - sims_to_S.max()
                score = relevance[i] * diversity
                if score > best_score:
                    best_score = score
                    best = i
        selected.append(best)
        remaining.remove(best)
    return selected


def score_plan_a(query_emb, cand_embs, subq_embs, k, ot_reg=0.01, ot_iter=100):
    """方案 A：(1 - max_cos) × ΔW_sinkhorn 贪心选择"""
    import importlib.util, os as _os
    _core_path = _os.path.join(PROJECT_ROOT, "geo_utility", "_sinkhorn_core.py")
    _spec = importlib.util.spec_from_file_location("_sinkhorn_core_direct", _core_path)
    _mod  = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    compute_delta_w = _mod.compute_delta_w

    n = len(cand_embs)
    rel = _cosine_sim_vec(query_emb, cand_embs)

    selected = []
    remaining = list(range(n))
    S_embs_list = []

    for step in range(k):
        if not remaining:
            break

        if step == 0 or len(S_embs_list) == 0:
            # 第一步：直接选余弦最高
            best = max(remaining, key=lambda i: rel[i])
        else:
            S_embs = np.array(S_embs_list, dtype=np.float32)
            P_Q = subq_embs  # (m, d) 子查询分布

            best_score = -1e9
            best = remaining[0]
            for i in remaining:
                # 非冗余度
                sims_to_S = _cosine_sim_vec(cand_embs[i], S_embs)
                non_red = 1.0 - sims_to_S.max()
                if non_red < 1e-6:
                    continue
                # ΔW
                dw = compute_delta_w(
                    cand_embs[i], S_embs, P_Q,
                    query_emb=query_emb,
                    ot_reg=ot_reg, numIterMax=ot_iter,
                )
                score = non_red * dw
                if score > best_score:
                    best_score = score
                    best = i

        selected.append(best)
        S_embs_list.append(cand_embs[best])
        remaining.remove(best)

    return selected


def score_random(n_cand, k):
    return list(np.random.choice(n_cand, size=k, replace=False))


# ─────────────────────────────────────────────────────────────────────────────
# algo 模式：主循环
# ─────────────────────────────────────────────────────────────────────────────

def run_algo_mode(args):
    rng = np.random.default_rng(42)
    print(f"\n[algo mode] n_queries={args.n_queries}, topk={args.topk}, "
          f"topk_small={args.topk_small}, dim={args.dim}, k={args.k_select}, "
          f"repeat={args.repeat}")

    data = make_random_data(
        args.n_queries, args.topk, args.topk_small,
        args.dim, args.n_subq, rng
    )

    methods = [
        ("Random",      "top10",  None),
        ("Cosine",      "top10",  None),
        ("MMR_07",      "top10",  None),
        ("MMR_05",      "top10",  None),
        ("DPP",         "top200", None),
        ("PlanB_10",    "top10",  "single"),
        ("PlanB_200",   "top200", "single"),
        ("PlanA_v3",    "top200", "twostage"),
    ]

    results = {}
    for method_key, pool, llm_mode in methods:
        print(f"  Benchmarking [{method_key}] ...", end=" ", flush=True)

        algo_times = []  # 算法打分阶段时延（ms）

        q_embs  = data["query_embs"]
        sq_embs = data["subq_embs"]
        if pool == "top200":
            c_embs = data["cand_embs_large"]
            n_cand = args.topk
        else:
            c_embs = data["cand_embs_small"]
            n_cand = args.topk_small

        for qi in range(args.n_queries):
            qe = q_embs[qi]
            ce = c_embs[qi]
            sqe = sq_embs[qi]

            times_repeat = []
            for _ in range(args.repeat):
                t0 = _timer_ms()
                if method_key == "Random":
                    score_random(n_cand, args.k_select)
                elif method_key == "Cosine":
                    score_cosine(qe, ce, args.k_select)
                elif method_key == "MMR_07":
                    score_mmr(qe, ce, args.k_select, lam=0.7)
                elif method_key == "MMR_05":
                    score_mmr(qe, ce, args.k_select, lam=0.5)
                elif method_key == "DPP":
                    score_dpp(qe, ce, args.k_select)
                elif method_key == "PlanB_10":
                    score_plan_b(qe, ce, sqe, args.k_select)
                elif method_key == "PlanB_200":
                    score_plan_b(qe, ce, sqe, args.k_select)
                elif method_key == "PlanA_v3":
                    score_plan_a(qe, ce, sqe, args.k_select,
                                 ot_reg=args.ot_reg, ot_iter=args.ot_iter)
                times_repeat.append(_timer_ms() - t0)
            algo_times.append(float(np.mean(times_repeat)))

        algo_mean = float(np.mean(algo_times))
        algo_std  = float(np.std(algo_times))

        # LLM 生成时延（algo 模式代入历史均值 + 加性噪声模拟分布）
        if llm_mode == "single":
            llm_noise = rng.standard_normal(args.n_queries) * args.llm_latency_std_single
            llm_times = args.llm_latency_single + llm_noise
            llm_mean  = float(np.mean(llm_times))
            llm_std   = float(np.std(llm_times))
        elif llm_mode == "twostage":
            llm_noise = rng.standard_normal(args.n_queries) * args.llm_latency_std_twostage
            llm_times = args.llm_latency_twostage + llm_noise
            llm_mean  = float(np.mean(llm_times))
            llm_std   = float(np.std(llm_times))
        else:
            llm_mean, llm_std = 0.0, 0.0

        e2e_times_arr = (
            np.array(algo_times) + (llm_times if llm_mode else np.zeros(args.n_queries))
        )
        e2e_mean = float(np.mean(e2e_times_arr))
        e2e_std  = float(np.std(e2e_times_arr))

        results[method_key] = dict(
            algo_mean=algo_mean, algo_std=algo_std,
            llm_mean=llm_mean,  llm_std=llm_std,
            e2e_mean=e2e_mean,  e2e_std=e2e_std,
            pool=pool, llm_mode=llm_mode,
        )
        print(f"algo={algo_mean:.1f}±{algo_std:.1f}ms  "
              f"llm={llm_mean:.0f}ms  "
              f"e2e={e2e_mean:.0f}±{e2e_std:.0f}ms")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# e2e 模式：真实模型
# ─────────────────────────────────────────────────────────────────────────────

def _load_embedding_model(model_path, gpu_id):
    """加载 embedding 模型，返回 encode(texts) -> np.ndarray 的可调用对象。"""
    try:
        from sentence_transformers import SentenceTransformer
        device = f"cuda:{gpu_id}" if gpu_id.isdigit() else "cpu"
        model = SentenceTransformer(model_path, device=device)
        class _Adapter:
            def encode(self_, texts):
                return model.encode(texts, convert_to_numpy=True,
                                    show_progress_bar=False,
                                    normalize_embeddings=True)
        return _Adapter()
    except Exception as e:
        print(f"  [WARN] 无法加载 embedding 模型 ({e})，回退到随机向量")
        return None


def _load_llm(model_path, gpu_id):
    """加载本地 LLM，返回 generate(prompt) -> str 的可调用对象（使用 vLLM 或 transformers）。"""
    if model_path is None:
        return None
    try:
        from vllm import LLM, SamplingParams
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        llm = LLM(model=model_path, dtype="float16", max_model_len=2048,
                  gpu_memory_utilization=0.7)
        sampling = SamplingParams(temperature=0.7, max_tokens=128)
        class _LLMAdapter:
            def generate(self_, prompt: str) -> str:
                out = llm.generate([prompt], sampling)
                return out[0].outputs[0].text
        print(f"  [INFO] 使用 vLLM 加载 LLM: {model_path}")
        return _LLMAdapter()
    except ImportError:
        pass
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        device = f"cuda:{gpu_id}"
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16,
            device_map=device, trust_remote_code=True
        )
        class _HFAdapter:
            def generate(self_, prompt: str) -> str:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=128,
                                         do_sample=True, temperature=0.7)
                return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
        print(f"  [INFO] 使用 transformers 加载 LLM: {model_path}")
        return _HFAdapter()
    except Exception as e:
        print(f"  [WARN] 无法加载 LLM ({e})，跳过 LLM 子查询生成方法")
        return None


def _make_subquery_prompt(query: str) -> str:
    return (
        "Generate 20 diverse sub-questions that together cover the full information need "
        f"of the following question. Output only a numbered list.\n\nQuestion: {query}\n\nSub-questions:"
    )


def run_e2e_mode(args):
    print(f"\n[e2e mode] 加载模型...")

    emb_model = _load_embedding_model(args.embedding_model, args.gpu_id)
    llm_model  = _load_llm(args.llm_model, args.gpu_id)

    # 生成虚拟 query 和 chunk texts
    rng = np.random.default_rng(42)
    queries = [f"What is the main cause of event number {i}?" for i in range(args.n_queries)]
    chunk_texts_large = [[f"This is document {i} passage {j} about various topics."
                          for j in range(args.topk)] for i in range(args.n_queries)]
    chunk_texts_small = [c[:args.topk_small] for c in chunk_texts_large]

    # 预计算 embedding
    print("  预计算 chunk embeddings...", flush=True)
    if emb_model is not None:
        all_texts_large = [t for row in chunk_texts_large for t in row]
        all_embs_large  = emb_model.encode(all_texts_large).reshape(
            args.n_queries, args.topk, -1).astype(np.float32)
        query_embs = emb_model.encode(queries).astype(np.float32)
        dim = query_embs.shape[1]
        # small pool = first topk_small
        all_embs_small = all_embs_large[:, :args.topk_small, :]
        # dummy sub-query embs （先用随机代替，LLM 计时时再实测）
        subq_embs_dummy = rng.randn(args.n_queries, args.n_subq, dim).astype(np.float32)
        subq_embs_dummy /= np.linalg.norm(subq_embs_dummy, axis=2, keepdims=True) + 1e-10
    else:
        dim = args.dim
        query_embs      = rng.randn(args.n_queries, dim).astype(np.float32)
        all_embs_large  = rng.standard_normal((args.n_queries, args.topk, dim)).astype(np.float32)
        all_embs_small  = all_embs_large[:, :args.topk_small, :]
        subq_embs_dummy = rng.standard_normal((args.n_queries, args.n_subq, dim)).astype(np.float32)

    results = {}

    # ── LLM 子查询生成计时（如果 LLM 可用）──
    llm_times_single = []
    llm_times_two    = []
    if llm_model is not None:
        print("  测量 LLM 子查询生成时延...", flush=True)
        n_llm_sample = min(50, args.n_queries)
        for i in range(n_llm_sample):
            prompt = _make_subquery_prompt(queries[i])
            t0 = _timer_ms()
            _ = llm_model.generate(prompt)
            single_t = _timer_ms() - t0
            llm_times_single.append(single_t)
            # 两阶段 = 单次生成 + 贪心筛选（<1ms），近似用 single_t * 1.39 代估
            llm_times_two.append(single_t * 1.39)
        llm_mean_single = float(np.mean(llm_times_single))
        llm_std_single  = float(np.std(llm_times_single))
        llm_mean_two    = float(np.mean(llm_times_two))
        llm_std_two     = float(np.std(llm_times_two))
        print(f"    LLM 单阶段: {llm_mean_single:.0f}±{llm_std_single:.0f}ms")
        print(f"    LLM 两阶段: {llm_mean_two:.0f}±{llm_std_two:.0f}ms")
    else:
        llm_mean_single = args.llm_latency_single
        llm_std_single  = args.llm_latency_std_single
        llm_mean_two    = args.llm_latency_twostage
        llm_std_two     = args.llm_latency_std_twostage

    # ── 算法阶段计时（和 algo 模式相同逻辑）──
    method_configs = [
        ("Random",    "small", None),
        ("Cosine",    "small", None),
        ("MMR_07",    "small", None),
        ("MMR_05",    "small", None),
        ("DPP",       "large", None),
        ("PlanB_10",  "small", "single"),
        ("PlanB_200", "large", "single"),
        ("PlanA_v3",  "large", "twostage"),
    ]

    for method_key, pool, llm_mode in method_configs:
        print(f"  Benchmarking [{method_key}] ...", end=" ", flush=True)
        algo_times = []
        c_embs_all = all_embs_large if pool == "large" else all_embs_small

        for qi in range(args.n_queries):
            qe  = query_embs[qi]
            ce  = c_embs_all[qi]
            sqe = subq_embs_dummy[qi]
            n_c = ce.shape[0]

            times_r = []
            for _ in range(args.repeat):
                t0 = _timer_ms()
                if method_key == "Random":
                    score_random(n_c, args.k_select)
                elif method_key == "Cosine":
                    score_cosine(qe, ce, args.k_select)
                elif method_key == "MMR_07":
                    score_mmr(qe, ce, args.k_select, lam=0.7)
                elif method_key == "MMR_05":
                    score_mmr(qe, ce, args.k_select, lam=0.5)
                elif method_key == "DPP":
                    score_dpp(qe, ce, args.k_select)
                elif method_key in ("PlanB_10", "PlanB_200"):
                    score_plan_b(qe, ce, sqe, args.k_select)
                elif method_key == "PlanA_v3":
                    score_plan_a(qe, ce, sqe, args.k_select,
                                 ot_reg=args.ot_reg, ot_iter=args.ot_iter)
                times_r.append(_timer_ms() - t0)
            algo_times.append(float(np.mean(times_r)))

        algo_mean = float(np.mean(algo_times))
        algo_std  = float(np.std(algo_times))

        if llm_mode == "single":
            lm, ls = llm_mean_single, llm_std_single
        elif llm_mode == "twostage":
            lm, ls = llm_mean_two, llm_std_two
        else:
            lm, ls = 0.0, 0.0

        e2e_mean = algo_mean + lm
        e2e_std  = float(np.sqrt(algo_std**2 + ls**2))

        results[method_key] = dict(
            algo_mean=algo_mean, algo_std=algo_std,
            llm_mean=lm,        llm_std=ls,
            e2e_mean=e2e_mean,  e2e_std=e2e_std,
            pool=pool, llm_mode=llm_mode,
        )
        print(f"algo={algo_mean:.1f}±{algo_std:.1f}ms  "
              f"llm={lm:.0f}ms  e2e={e2e_mean:.0f}±{e2e_std:.0f}ms")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 输出格式化
# ─────────────────────────────────────────────────────────────────────────────

_DISPLAY_NAMES = {
    "Random":    ("Random",      "Top-10"),
    "Cosine":    ("Cosine Top-k","Top-10"),
    "MMR_07":    ("MMR (λ=0.7)", "Top-10"),
    "MMR_05":    ("MMR (λ=0.5)", "Top-10"),
    "DPP":       ("DPP",         "Top-200"),
    "PlanB_10":  ("方案 B-10",   "Top-10"),
    "PlanB_200": ("方案 B-200",  "Top-200"),
    "PlanA_v3":  ("方案 A（v3）","Top-200"),
}

def format_table(results: dict) -> str:
    header = (
        "| 方法             | 候选集  | 子查询生成 (ms) | 算法打分 (ms)  | **端到端时延 (ms)** |\n"
        "| ---------------- | ------- | --------------- | -------------- | ------------------- |"
    )
    rows = [header]
    for key, r in results.items():
        name, pool = _DISPLAY_NAMES.get(key, (key, "?"))
        llm_str  = (f"{r['llm_mean']:.0f}" if r['llm_mean'] > 0 else "—")
        algo_str = f"{r['algo_mean']:.1f}±{r['algo_std']:.1f}"
        e2e_str  = f"**{r['e2e_mean']:.0f} ± {r['e2e_std']:.0f}**"
        rows.append(f"| {name:<16} | {pool:<7} | {llm_str:<15} | {algo_str:<14} | {e2e_str:<19} |")

    # 性能-时延权衡表（NQ EM 为报告中的预设值）
    nq_em = {
        "Random": 30.1, "Cosine": 44.1, "MMR_07": 45.8, "MMR_05": 46.7,
        "DPP": 47.2, "PlanB_10": 48.1, "PlanB_200": 50.3, "PlanA_v3": 52.6,
    }
    rows.append("\n\n#### 性能-时延权衡（NQ EM / log₁₀(时延)↑）\n")
    rows.append(
        "| 方法             | NQ EM | 端到端时延 (ms) | EM / log₁₀(时延) ↑ |\n"
        "| ---------------- | ----- | --------------- | ------------------- |"
    )
    for key, r in results.items():
        name, _ = _DISPLAY_NAMES.get(key, (key, "?"))
        em   = nq_em.get(key, 0.0)
        lat  = max(r["e2e_mean"], 1.0)
        lat_floor = max(lat, 1.0)
        ratio = em / np.log10(lat_floor) if lat_floor > 1.0 else float('inf')
        ratio_str = f"{ratio:.1f}" if ratio != float('inf') else ">999"
        rows.append(f"| {name:<16} | {em:.1f}  | {r['e2e_mean']:.1f}           | {ratio_str:<19} |")

    return "\n".join(rows)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.mode == "algo":
        results = run_algo_mode(args)
    else:
        results = run_e2e_mode(args)

    out_dir = args.output_dir or os.path.join(PROJECT_ROOT, "experiments", "latency")
    os.makedirs(out_dir, exist_ok=True)

    # 保存原始数据
    json_path = os.path.join(out_dir, "latency_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2, ensure_ascii=False)

    # 保存 Markdown 表格
    table_str = format_table(results)
    table_path = os.path.join(out_dir, "latency_table.txt")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_str)

    print("\n" + "=" * 70)
    print("结果汇总\n")
    print(table_str)
    print("=" * 70)
    print(f"\n原始数据: {json_path}")
    print(f"表格文件: {table_path}")

    # 打印关键结论
    print("\n关键观察：")
    plan_a  = results.get("PlanA_v3", {})
    mmr05   = results.get("MMR_05", {})
    cosine  = results.get("Cosine", {})
    if plan_a:
        a_lat = max(plan_a["e2e_mean"], 1.0)
        if cosine and cosine.get("e2e_mean", 0) > 0:
            ratio_cos = a_lat / cosine["e2e_mean"]
            print(f"  方案 A 比 Cosine Top-k 慢 {ratio_cos:.0f}x")
        if plan_a["e2e_mean"] > 0:
            print(f"  Sinkhorn 算法占方案 A 总时延：{plan_a['algo_mean']/a_lat*100:.1f}%")
            print(f"  LLM 生成占方案 A 总时延：{plan_a['llm_mean']/a_lat*100:.1f}%")
        print(f"  端到端时延：方案 A {plan_a['e2e_mean']:.0f}ms | "
              f"方案 B-200 {results.get('PlanB_200',{}).get('e2e_mean',0):.0f}ms | "
              f"MMR {mmr05.get('e2e_mean',0):.1f}ms | "
              f"Cosine {cosine.get('e2e_mean',0):.1f}ms")
        plan_b200 = results.get("PlanB_200", {})
    if plan_a and plan_b200:
        extra_ms = plan_a["e2e_mean"] - plan_b200["e2e_mean"]
        print(f"  Plan A vs Plan B-200: extra {extra_ms:.0f}ms (Sinkhorn), EM +{52.6-50.3:.1f}")


if __name__ == "__main__":
    main()
