"""
compute_correlation.py
======================
验证实验：计算几何效用量（GeoUtility）与 PMI 之间的 Spearman 相关系数。

核心假设：几何量能预测 PMI 度量的 chunk 效用。

流程：
  对每个 query-chunk 对：
    1. 计算 PMI(q, chunk_i)                # 信息论近似"真值"
    2. 计算 MU(chunk_i | S=∅, Q)           # 几何量预测值（S 为空，衡量绝对效用）
    3. 以及各分量：ID_gain, 1-CKA, ΔW
  汇总 Spearman 相关系数，按数据集和指标分组输出。

用法：
  python experiments/validation/compute_correlation.py \
      --root_dir /path/to/root \
      --dataset nq \
      --n_samples 1000 \
      --output experiments/validation/correlation_nq.json

  # 批量运行所有数据集：
  for ds in nq triviaqa hotpotqa; do
    python experiments/validation/compute_correlation.py \
        --root_dir /path/to/root \
        --dataset $ds \
        --output experiments/validation/correlation_${ds}.json
  done
"""

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from scipy.stats import spearmanr
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="GeoUtility vs PMI Spearman 相关性验证")
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="nq",
                        choices=["nq", "triviaqa", "hotpotqa", "2wikimultihopqa",
                                 "asqa", "fever", "truthful_qa"])
    parser.add_argument("--n_samples", type=int, default=1000,
                        help="采样的 query 数量")
    parser.add_argument("--n_chunks_per_query", type=int, default=10,
                        help="每个 query 评估的 chunk 数量")
    parser.add_argument("--retrieval_topk", type=int, default=10)
    parser.add_argument("--retriever", type=str, default="e5")
    parser.add_argument("--generator", type=str, default="llama3-8B-instruct")
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--pmi_approx", action="store_true", default=True,
                        help="使用词频近似 PMI（无需 LLM logprobs）")
    return parser.parse_args()


def build_config(args):
    root_dir = args.root_dir
    data_name = args.dataset

    model2path = {
        args.retriever: f"{root_dir}/ckpt/e5-base-v2",
        args.generator: f"{root_dir}/ckpt/Llama-3.1-8B-Instruct",
        "e5":           f"{root_dir}/ckpt/e5-base-v2",
    }

    from flashrag.prompt.utils import get_generation_config
    _, _, max_new_tokens, metrics, gen_batch_size = get_generation_config(data_name)

    config_dict = {
        "dataset_name": data_name,
        "split": ["test"],
        "gpu_id": args.gpu_id,
        "data_dir": f"{root_dir}/data/csm/base",
        "save_dir": f"{root_dir}/outputs/",
        "model2path": model2path,
        "corpus_path": f"{root_dir}/index/wiki_index/wiki18_100w.jsonl",
        "index_path": f"{root_dir}/index/wiki_index/e5_flat_inner.index",
        "retrieval_method": args.retriever,
        "retrieval_topk": args.retrieval_topk,
        "save_retrieval_cache": False,
        "use_retrieval_cache": True,
        "retrieval_cache_path": f"{root_dir}/data/csm/retrieval_cache/{data_name}_test.json",
        "refiner_name": None,
        "refiner_train": False,
        "refiner_labeling": False,
        "refiner_selector": None,
        "use_selector": False,
        "refiner_topk": args.retrieval_topk,
        "trunc_idx": None,
        "generator_model": args.generator,
        "generator_batch_size": gen_batch_size,
        "generator_max_input_len": 2048,
        "metrics": metrics,
        "max_new_tokens": max_new_tokens,
        "save_intermediate_data": False,
        "test_sample_num": args.n_samples,
    }
    from flashrag.config import Config
    return Config(
        config_file_path=f"{root_dir}/flashrag/config/my_config.yaml"
        if os.path.exists(f"{root_dir}/flashrag/config/my_config.yaml")
        else "./flashrag/config/my_config.yaml",
        config_dict=config_dict,
    )


def compute_geo_scores(query, chunks, query_emb, chunk_embs, all_chunk_embs):
    """
    计算每个 chunk 在 S=∅ 时的各几何量分量。

    Returns
    -------
    dict  key: chunk_idx, value: {"id_gain", "non_redundancy", "delta_w", "geo_utility"}
    """
    from geo_utility.intrinsic_dimension import compute_id_gain
    from geo_utility.cka import compute_cka_redundancy
    from geo_utility.optimal_transport import compute_delta_wasserstein
    from geo_utility.query_decomposer import decompose_query_retrieval

    sub_query_embs = decompose_query_retrieval(query_emb, all_chunk_embs, topk=10)
    empty_S = np.empty((0, query_emb.shape[-1]))

    results = {}
    for i, chunk_emb in enumerate(chunk_embs):
        id_gain = compute_id_gain(chunk_emb, empty_S, all_chunk_embs, query_emb, topk=20)
        cka_val = compute_cka_redundancy(chunk_emb, empty_S, all_chunk_embs, k_neighbors=10)
        delta_w = compute_delta_wasserstein(chunk_emb, empty_S, sub_query_embs)
        geo = id_gain * (1.0 - cka_val) * delta_w

        results[i] = {
            "id_gain":       id_gain,
            "non_redundancy": 1.0 - cka_val,
            "delta_w":       delta_w,
            "geo_utility":   geo,
        }
    return results


def compute_pmi_scores(query, chunks, use_approx=True):
    """计算每个 chunk 的 PMI 分数"""
    from geo_utility.baselines.pmi_scorer import PMIScorer
    scorer = PMIScorer(use_approx=use_approx)
    return scorer.score_chunks(query, chunks)


def main():
    args = parse_args()
    print(f"验证实验: dataset={args.dataset}, n_samples={args.n_samples}")

    config = build_config(args)

    # ── 加载数据 & 检索结果 ──────────────────────────────────
    from flashrag.utils import get_dataset, get_retriever
    all_split = get_dataset(config)
    data = all_split["test"]

    retriever = get_retriever(config)
    questions = data.question[:args.n_samples]
    retrieval_results = retriever.batch_search(questions)

    # ── 获取 encoder ────────────────────────────────────────
    encoder = getattr(retriever, "encoder", None)
    if encoder is None:
        raise RuntimeError("Retriever has no .encoder; cannot compute embeddings.")

    # ── 主循环：对每个 query-chunk 对打分 ────────────────────
    all_pmi_scores = []
    all_geo_scores = []
    all_id_scores = []
    all_cka_scores = []
    all_ot_scores = []

    for query, docs in tqdm(
        zip(questions, retrieval_results),
        total=len(questions),
        desc=f"Computing scores ({args.dataset})"
    ):
        chunks = [doc.get("contents", str(doc)) for doc in docs]
        if not chunks:
            continue

        n_chunks = min(args.n_chunks_per_query, len(chunks))
        chunks = chunks[:n_chunks]

        # Embedding
        try:
            query_emb = np.array(encoder.encode([query], is_query=True)[0], dtype=np.float32)
            chunk_embs = np.array(encoder.encode(chunks, is_query=False), dtype=np.float32)
        except Exception as e:
            print(f"  Embedding failed for query '{query[:40]}': {e}")
            continue

        # PMI 分数
        pmi_scores = compute_pmi_scores(query, chunks, use_approx=args.pmi_approx)

        # 几何量分数
        geo_result = compute_geo_scores(query, chunks, query_emb, chunk_embs, chunk_embs)

        for i in range(n_chunks):
            all_pmi_scores.append(pmi_scores[i])
            all_geo_scores.append(geo_result[i]["geo_utility"])
            all_id_scores.append(geo_result[i]["id_gain"])
            all_cka_scores.append(geo_result[i]["non_redundancy"])
            all_ot_scores.append(geo_result[i]["delta_w"])

    if len(all_pmi_scores) < 2:
        print("Error: Not enough data to compute correlation.")
        return

    # ── 计算 Spearman 相关系数 ────────────────────────────────
    all_pmi_scores = np.array(all_pmi_scores)
    all_geo_scores = np.array(all_geo_scores)
    all_id_scores  = np.array(all_id_scores)
    all_cka_scores = np.array(all_cka_scores)
    all_ot_scores  = np.array(all_ot_scores)

    def safe_spearman(x, y):
        # 过滤 NaN 和 Inf
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 2:
            return {"correlation": 0.0, "pvalue": 1.0, "n_valid": int(mask.sum())}
        corr, pval = spearmanr(x[mask], y[mask])
        return {"correlation": float(corr), "pvalue": float(pval), "n_valid": int(mask.sum())}

    results = {
        "dataset":   args.dataset,
        "n_samples": args.n_samples,
        "n_pairs":   len(all_pmi_scores),
        "pmi_approx": args.pmi_approx,
        "correlations": {
            "geo_utility_vs_pmi": safe_spearman(all_geo_scores, all_pmi_scores),
            "id_gain_vs_pmi":     safe_spearman(all_id_scores,  all_pmi_scores),
            "non_redundancy_vs_pmi": safe_spearman(all_cka_scores, all_pmi_scores),
            "delta_w_vs_pmi":     safe_spearman(all_ot_scores,  all_pmi_scores),
        }
    }

    # ── 打印结果 ─────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Spearman 相关系数 | {args.dataset} | n={results['n_pairs']}")
    print(f"{'='*55}")
    for name, stat in results["correlations"].items():
        print(f"  {name:<30s}: r={stat['correlation']:+.4f}  p={stat['pvalue']:.4e}  n={stat['n_valid']}")
    print(f"{'='*55}")

    # ── 保存结果 ─────────────────────────────────────────────
    output_path = args.output or f"experiments/validation/correlation_{args.dataset}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
