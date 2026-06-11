"""
conftest.py
===========
pytest 配置：对重型依赖（torch / transformers / faiss）注入 stub，
使不依赖 GPU 的纯数值测试可以在无 GPU 环境下运行。
"""

import sys
import types
from unittest.mock import MagicMock


def _make_stub(name: str) -> types.ModuleType:
    """创建一个名为 name 的空 stub 模块，属性访问返回 MagicMock。"""
    mod = types.ModuleType(name)
    mod.__spec__ = None  # suppress pkgutil warnings

    class _AutoAttr:
        def __getattr__(self, item):
            val = MagicMock()
            setattr(self, item, val)
            return val

    stub = _AutoAttr()

    # 允许 stub 作为模块的 __getattr__
    mod.__class__ = type(
        name,
        (types.ModuleType,),
        {"__getattr__": lambda self, item: MagicMock()},
    )
    return mod


def _install_torch_stub():
    """安装轻量级 torch stub，满足 subquery_generator / generator / retriever 的顶层导入。"""
    if "torch" not in sys.modules:
        torch_mod = _make_stub("torch")
        # cuda.is_available() → False
        cuda_stub = MagicMock()
        cuda_stub.is_available.return_value = False
        torch_mod.cuda = cuda_stub
        torch_mod.float16 = MagicMock()
        torch_mod.float32 = MagicMock()
        torch_mod.no_grad = MagicMock(return_value=MagicMock(
            __enter__=MagicMock(return_value=None),
            __exit__=MagicMock(return_value=False),
        ))
        sys.modules["torch"] = torch_mod

    if "transformers" not in sys.modules:
        trans = _make_stub("transformers")
        sys.modules["transformers"] = trans
        for submod in [
            "transformers.models",
            "transformers.tokenization_utils_base",
        ]:
            sys.modules[submod] = _make_stub(submod)


def _install_faiss_stub():
    if "faiss" not in sys.modules:
        sys.modules["faiss"] = _make_stub("faiss")


# ── 在 pytest 收集测试前注入 stub ─────────────────────────────────────────────
_install_torch_stub()
_install_faiss_stub()
