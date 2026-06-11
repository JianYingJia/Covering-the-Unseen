"""
download_resources.py
=====================
自动下载 RAG-CSM + GeoUtility 所需的全部资源到项目目录。

wiki18_100w.jsonl 是 FlashRAG 提供的预分块 Wikipedia 语料库，
每行一个 JSON 对象，包含 id / title / contents 三个字段，
contents 即已切好的 chunk 文本，可直接用于检索和 GeoUtility 打分。

下载内容：
  1. 数据集       — FlashRAG_datasets（NQ、TriviaQA 等）
  2. 检索模型     — intfloat/e5-base-v2
  3. 生成模型     — meta-llama/Llama-3.1-8B-Instruct（需 HF token）
                   或 Qwen/Qwen2.5-7B-Instruct（无需 token，自动备选）
  4. Wiki 语料库  — wiki18_100w.jsonl（预分块，~5GB，可跳过）
  5. FAISS 索引   — e5_flat_inner.index（预构建索引，可跳过后本地构建）
  6. CSM 检查点   — 需从 Google Drive 手动下载（脚本提示链接）

用法：
  # 下载全部（推荐首次运行）
  python scripts/download_resources.py

  # 最小配置（只下载数据集 + 检索模型，跳过 LLM 和 Wiki 语料）
  python scripts/download_resources.py --skip_llm --skip_wiki

  # 使用 HuggingFace token 下载 Llama3
  python scripts/download_resources.py --hf_token hf_xxxxxxxxxxxx

  # 指定自定义根目录
  python scripts/download_resources.py --root_dir /custom/path
"""

import argparse
import os
import sys
import shutil

# 项目根目录 = 本脚本所在目录的上级
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser(description="下载 RAG-CSM + GeoUtility 所需资源")
    parser.add_argument("--root_dir", type=str, default=PROJECT_ROOT,
                        help=f"资源存放根目录（默认：{PROJECT_ROOT}）")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token（下载 Llama 等需授权模型时必填）")
    parser.add_argument("--datasets", type=str,
                        default="nq,triviaqa,hotpotqa,2wikimultihopqa,asqa,fever",
                        help="要下载的数据集（逗号分隔）")
    parser.add_argument("--llm", type=str, default="auto",
                        help="生成模型：auto / llama3 / qwen2.5 / skip")
    parser.add_argument("--skip_llm", action="store_true",
                        help="跳过 LLM 下载")
    parser.add_argument("--skip_wiki", action="store_true",
                        help="跳过 Wiki 语料库下载（~5GB）")
    parser.add_argument("--skip_index", action="store_true",
                        help="跳过 FAISS 索引下载")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def check_hf_hub():
    try:
        import huggingface_hub  # noqa
    except ImportError:
        print("[ERROR] huggingface_hub 未安装，请运行：pip install huggingface_hub")
        sys.exit(1)


def hf_login(token):
    from huggingface_hub import login
    login(token=token)
    print("[OK] HuggingFace 已登录")


def download_hf_model(repo_id, local_dir, token=None):
    from huggingface_hub import snapshot_download
    print(f"  下载中: {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        token=token,
        ignore_patterns=[
            "*.msgpack", "*.h5", "flax_model*",
            "tf_model*", "rust_model*", "coreml*",
        ],
    )
    print(f"  [OK] {repo_id}")


def download_hf_file(repo_id, filename, local_path, repo_type="dataset", token=None):
    """Download a single file from HuggingFace.

    Tries in order:
      1. hf_hub_download (uses HF_ENDPOINT env, e.g. hf-mirror.com)
      2. Direct HTTP to hf-mirror.com  using /tree/main/ path
      3. Direct HTTP to huggingface.co using /resolve/main/ path
    """
    import os as _os
    import urllib.request

    print(f"  下载文件: {repo_id}/{filename}")

    type_prefix = "datasets" if repo_type == "dataset" else "models"
    headers = {"User-Agent": "python-requests/2.28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Strategy 1: hf_hub_download (uses HF_ENDPOINT env at import time)
    try:
        from huggingface_hub import hf_hub_download
        tmp = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            token=token,
        )
        ensure_dir(_os.path.dirname(local_path))
        shutil.copy2(tmp, local_path)
        print(f"  [OK] -> {local_path}")
        return
    except Exception as e:
        print(f"  [WARN] hf_hub_download: {e}")

    # Strategy 2 & 3: direct HTTP
    # hf-mirror.com uses /tree/main/; huggingface.co uses /resolve/main/
    direct_urls = [
        f"https://hf-mirror.com/{type_prefix}/{repo_id}/tree/main/{filename}",
        f"https://huggingface.co/{type_prefix}/{repo_id}/resolve/main/{filename}",
    ]
    for url in direct_urls:
        try:
            print(f"  直接下载: {url}")
            req = urllib.request.Request(url, headers=headers)
            ensure_dir(_os.path.dirname(local_path))
            with urllib.request.urlopen(req, timeout=300) as resp, \
                 open(local_path, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        print(f"\r  进度: {downloaded/total*100:.1f}%  "
                              f"{downloaded>>20}MB/{total>>20}MB",
                              end="", flush=True)
            print()
            print(f"  [OK] -> {local_path}")
            return
        except Exception as e:
            print(f"  [WARN] {url}: {e}")
            if _os.path.exists(local_path):
                _os.remove(local_path)

    raise RuntimeError(f"所有下载方式均失败: {filename}")

# Each entry: list of (remote_path, local_split_name) candidates in priority order.
# First successful download wins; local file saved as {ds}/{split_name}.jsonl
DATASET_FILES = {
    "nq":              [("nq/test.jsonl",              "test"),
                        ("nq/dev.jsonl",               "dev")],
    "triviaqa":        [("triviaqa/test.jsonl",        "test"),
                        ("trivia-qa/test.jsonl",       "test"),
                        ("triviaqa/dev.jsonl",         "dev"),
                        ("trivia-qa/dev.jsonl",        "dev")],
    "hotpotqa":        [("hotpotqa/test.jsonl",        "test"),
                        ("hotpot-qa/test.jsonl",       "test"),
                        ("hotpotqa/dev.jsonl",         "dev"),
                        ("hotpot-qa/dev.jsonl",        "dev")],
    "2wikimultihopqa": [("2wikimultihopqa/test.jsonl", "test"),
                        ("2wikimultihopqa/dev.jsonl",  "dev")],
    "asqa":            [("asqa/test.jsonl",            "test"),
                        ("asqa/dev.jsonl",             "dev")],
    "fever":           [("fever/test.jsonl",           "test"),
                        ("fever/dev.jsonl",            "dev")],
    "truthful_qa":     [("truthful_qa/test.jsonl",     "test"),
                        ("truthful_qa/dev.jsonl",      "dev")],
}

def download_datasets(root_dir, datasets, token=None):
    print("\n── 1. 数据集 ──────────────────────────────────────────")
    data_base = os.path.join(root_dir, "data", "csm", "base")
    ensure_dir(data_base)

    for ds in datasets:
        ds = ds.strip()
        if ds not in DATASET_FILES:
            print(f"  [SKIP] 未知数据集: {ds}")
            continue
        candidates = DATASET_FILES[ds]  # list of (remote_path, split_name)

        # Check if any split already downloaded
        any_exists = any(
            os.path.exists(os.path.join(data_base, ds, f"{split}.jsonl"))
            for _, split in candidates
        )
        if any_exists:
            for _, split in candidates:
                p = os.path.join(data_base, ds, f"{split}.jsonl")
                if os.path.exists(p):
                    print(f"  [SKIP] 已存在: {p}")
                    break
            continue

        ensure_dir(os.path.join(data_base, ds))
        ok = False
        for rel, split in candidates:
            local_path = os.path.join(data_base, ds, f"{split}.jsonl")
            try:
                download_hf_file("RUC-NLPIR/FlashRAG_datasets", rel, local_path, token=token)
                print(f"  [INFO] {ds} 使用 split={split}")
                ok = True
                break
            except Exception as e:
                print(f"  [WARN] 路径 {rel} 下载失败: {e}")
        if not ok:
            print(f"  [WARN] {ds} 所有路径均失败，可手动从以下地址下载:")
            print(f"    https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/tree/main")


# ---------------------------------------------------------------------------
# 2. 检索模型 e5-base-v2
# ---------------------------------------------------------------------------

def download_retriever(root_dir, token=None):
    print("\n── 2. 检索模型 (e5-base-v2) ───────────────────────────")
    local_dir = os.path.join(root_dir, "ckpt", "e5-base-v2")
    if os.path.exists(os.path.join(local_dir, "config.json")):
        print(f"  [SKIP] 已存在: {local_dir}")
        return
    ensure_dir(local_dir)
    try:
        download_hf_model("intfloat/e5-base-v2", local_dir, token=token)
    except Exception as e:
        print(f"  [WARN] e5-base-v2 下载失败: {e}")


# ---------------------------------------------------------------------------
# 3. 生成模型 LLM
# ---------------------------------------------------------------------------

LLM_OPTIONS = {
    "llama3":  ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct",  True),
    "qwen2.5": ("Qwen/Qwen2.5-7B-Instruct",          "Qwen2.5-7B-Instruct",   False),
}


def download_llm(root_dir, llm_choice="auto", token=None):
    print("\n── 3. 生成模型 (LLM) ──────────────────────────────────")

    if llm_choice == "skip":
        print("  [SKIP] --skip_llm 已指定")
        return None

    if llm_choice == "auto":
        llm_choice = "llama3" if token else "qwen2.5"
        print(f"  自动选择: {llm_choice}")

    if llm_choice not in LLM_OPTIONS:
        print(f"  [WARN] 未知选项: {llm_choice}，跳过")
        return None

    hf_repo, folder_name, needs_token = LLM_OPTIONS[llm_choice]
    local_dir = os.path.join(root_dir, "ckpt", folder_name)

    if os.path.exists(os.path.join(local_dir, "config.json")):
        print(f"  [SKIP] 已存在: {local_dir}")
        return folder_name

    if needs_token and not token:
        print(f"  [WARN] {hf_repo} 需要 HuggingFace token 及访问权限。")
        print(f"         申请地址: https://huggingface.co/{hf_repo}")
        print(f"         申请通过后使用: --hf_token hf_xxxx")
        print(f"  -> 自动切换为 Qwen2.5-7B-Instruct（无需 token）")
        hf_repo, folder_name, _ = LLM_OPTIONS["qwen2.5"]
        local_dir = os.path.join(root_dir, "ckpt", folder_name)
        if os.path.exists(os.path.join(local_dir, "config.json")):
            print(f"  [SKIP] 已存在: {local_dir}")
            return folder_name

    ensure_dir(local_dir)
    try:
        download_hf_model(hf_repo, local_dir, token=token)
        return folder_name
    except Exception as e:
        print(f"  [ERROR] LLM 下载失败: {e}")
        return None


# ---------------------------------------------------------------------------
# 4. Wiki 预分块语料库
# ---------------------------------------------------------------------------

def download_wiki_corpus(root_dir, token=None):
    print("\n── 4. Wiki 预分块语料库 (wiki18_100w.jsonl) ───────────")
    print("     格式: 每行 {id, title, contents}，共 100 万个 chunk，~5GB")
    index_dir = os.path.join(root_dir, "index", "wiki_index")
    ensure_dir(index_dir)
    local_path = os.path.join(index_dir, "wiki18_100w.jsonl")

    if os.path.exists(local_path):
        size_gb = os.path.getsize(local_path) / 1e9
        print(f"  [SKIP] 已存在: {local_path} ({size_gb:.1f}GB)")
        return

    print("  此文件约 5GB，下载需要一些时间...")
    wiki_candidates = [
        "retrieval-corpus/wiki18_100w.jsonl",
        "wiki18_100w.jsonl",
    ]
    ok = False
    for cand in wiki_candidates:
        try:
            download_hf_file("RUC-NLPIR/FlashRAG_datasets", cand, local_path, token=token)
            ok = True
            break
        except Exception as e:
            print(f"  [WARN] 路径 {cand} 失败: {e}")
    if not ok:
        print(f"  [ERROR] Wiki 语料库下载失败，请手动下载后放到:")
        print(f"    {local_path}")
        print("  下载地址: https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/tree/main")


# ---------------------------------------------------------------------------
# 5. FAISS 索引
# ---------------------------------------------------------------------------


def _build_faiss_index(root_dir, index_dir, index_path):
    """Build FAISS flat-inner-product index from wiki18_100w.jsonl using e5-base-v2."""
    import subprocess
    corpus_path = os.path.join(index_dir, "wiki18_100w.jsonl")
    model_path  = os.path.join(root_dir, "ckpt", "e5-base-v2")

    if not os.path.exists(corpus_path):
        print(f"  [ERROR] Wiki 语料库不存在: {corpus_path}")
        print("  请先运行: python scripts/download_resources.py  (不加 --skip_wiki)")
        return

    if not os.path.exists(model_path):
        print(f"  [ERROR] e5-base-v2 模型不存在: {model_path}")
        print("  请先运行: python scripts/download_resources.py --skip_llm --skip_wiki")
        return

    print(f"  语料库: {corpus_path}")
    print(f"  模型  : {model_path}")
    print(f"  输出  : {index_dir}")
    print("  开始构建索引（100 万条 chunk，约需 30-60 分钟，取决于 GPU）...")

    import torch
    use_gpu = torch.cuda.is_available()
    cmd = [
        sys.executable, "-m", "flashrag.retriever",
        "--retrieval_method", "e5",
        "--model_path", model_path,
        "--corpus_path", corpus_path,
        "--save_dir", index_dir,
        "--batch_size", "512" if use_gpu else "64",
    ]
    if use_gpu:
        cmd += ["--use_fp16"]
    if not use_gpu:
        print("  [INFO] 未检测到 CUDA，使用 CPU 构建（速度较慢，约需数小时）")
    print("  运行:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=root_dir)
    if result.returncode == 0 and os.path.exists(index_path):
        size_gb = os.path.getsize(index_path) / 1e9
        print(f"  [OK] 索引构建完成: {index_path} ({size_gb:.1f}GB)")
    else:
        print(f"  [ERROR] 索引构建失败（返回码 {result.returncode}）")
        print("  可手动运行以下命令：")
        print("    " + " ".join(cmd))


def download_or_build_index(root_dir, token=None):
    print("\n── 5. FAISS 索引 (e5_flat_inner.index) ───────────────")
    index_dir = os.path.join(root_dir, "index", "wiki_index")
    ensure_dir(index_dir)
    index_path = os.path.join(index_dir, "e5_flat_inner.index")

    if os.path.exists(index_path):
        size_gb = os.path.getsize(index_path) / 1e9
        print(f"  [SKIP] 已存在: {index_path} ({size_gb:.1f}GB)")
        return

    print("  尝试下载预构建 FAISS 索引...")
    faiss_candidates = [
        "retrieval-corpus/e5_flat_inner.index",
        "e5_flat_inner.index",
    ]
    for cand in faiss_candidates:
        try:
            download_hf_file("RUC-NLPIR/FlashRAG_datasets", cand, index_path, token=token)
            return
        except Exception as e:
            print(f"  [WARN] 路径 {cand} 失败: {e}")
    print(f"  [WARN] 预构建索引下载失败，将从本地语料库构建索引...")
    _build_faiss_index(root_dir, index_dir, index_path)


# ---------------------------------------------------------------------------
# 6. CSM 检查点提示
# ---------------------------------------------------------------------------

def check_csm_checkpoint(root_dir):
    print("\n── 6. CSM 检查点 ──────────────────────────────────────")
    csm_dir = os.path.join(root_dir, "ckpt", "csm")
    has_weights = False
    if os.path.exists(csm_dir):
        for _, _, files in os.walk(csm_dir):
            if any(f.endswith(".safetensors") or f.endswith(".bin") for f in files):
                has_weights = True
                break

    if has_weights:
        print(f"  [SKIP] 已存在: {csm_dir}")
        return

    print("  CSM 检查点需从 Google Drive 手动下载：")
    print("  https://drive.google.com/drive/folders/1AlO8olMDF7dTkGdtd8Uv3Hocd-WGSNnZ")
    print(f"  下载后解压到: {csm_dir}")
    print("  （若只使用 GeoUtility 方法，可跳过此步骤）")


# ---------------------------------------------------------------------------
# 7. 生成本地路径配置文件
# ---------------------------------------------------------------------------

def write_local_config(root_dir, llm_folder=None):
    print("\n── 7. 更新本地配置 ────────────────────────────────────")

    # 自动扫描已下载的 LLM
    if llm_folder is None:
        ckpt_dir = os.path.join(root_dir, "ckpt")
        for name in ["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct", "Llama-2-7b-chat-hf"]:
            if os.path.exists(os.path.join(ckpt_dir, name, "config.json")):
                llm_folder = name
                break

    llm_key_map = {
        "Llama-3.1-8B-Instruct": "llama3-8B-instruct",
        "Qwen2.5-7B-Instruct":   "qwen2.5-7B-instruct",
        "Llama-2-7b-chat-hf":    "llama2-7B-chat",
    }
    llm_key = llm_key_map.get(llm_folder, "llama3-8B-instruct") if llm_folder else None

    e5_path      = os.path.join(root_dir, "ckpt", "e5-base-v2")
    llm_path     = os.path.join(root_dir, "ckpt", llm_folder) if llm_folder else None
    data_dir     = os.path.join(root_dir, "data", "csm", "base")
    corpus_path  = os.path.join(root_dir, "index", "wiki_index", "wiki18_100w.jsonl")
    index_path   = os.path.join(root_dir, "index", "wiki_index", "e5_flat_inner.index")
    save_dir     = os.path.join(root_dir, "outputs")

    llm_line = (f'  {llm_key}: "{llm_path}"' if llm_key and llm_path
                else "  # llm: 未下载，请运行 download_resources.py")

    config_content = f"""# ── 本地路径配置（由 download_resources.py 自动生成）────────────
# 请勿手动编辑 model2path 的路径格式

root_dir: "{root_dir}"

model2path:
  e5: "{e5_path}"
{llm_line}

data_dir: "{data_dir}"
save_dir: "{save_dir}"
corpus_path: "{corpus_path}"
index_path: "{index_path}"
"""

    cfg_dir  = os.path.join(PROJECT_ROOT, "configs")
    cfg_path = os.path.join(cfg_dir, "local_paths.yaml")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"  [OK] 路径配置已写入: {cfg_path}")
    return cfg_path


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    root_dir = os.path.abspath(args.root_dir)

    print("=" * 60)
    print("  RAG-CSM 资源下载器")
    print(f"  根目录: {root_dir}")
    print("=" * 60)

    check_hf_hub()
    if args.hf_token:
        hf_login(args.hf_token)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    download_datasets(root_dir, datasets, token=args.hf_token)
    download_retriever(root_dir, token=args.hf_token)

    llm_folder = None
    if not args.skip_llm:
        llm_folder = download_llm(
            root_dir,
            llm_choice=args.llm,
            token=args.hf_token,
        )

    if not args.skip_wiki:
        download_wiki_corpus(root_dir, token=args.hf_token)

    if not args.skip_index:
        download_or_build_index(root_dir, token=args.hf_token)

    check_csm_checkpoint(root_dir)
    write_local_config(root_dir, llm_folder)

    print("\n" + "=" * 60)
    print("  下载完成！现在可以运行实验：")
    print()
    print("  # Windows PowerShell")
    print(f'  $env:PYTHONPATH = "{PROJECT_ROOT}"')
    print("  python scripts/run_geo_utility.py --dataset nq --method geo_utility --test_sample_num 100")
    print()
    print("  # Linux / macOS")
    print(f"  export PYTHONPATH={PROJECT_ROOT}:$PYTHONPATH")
    print("  python scripts/run_geo_utility.py --dataset nq --method geo_utility --test_sample_num 100")
    print("=" * 60)


if __name__ == "__main__":
    main()
