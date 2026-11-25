"""统一管理一次训练/推理运行产生的所有文件。

所有产物都落在同一个 run 目录下（默认 ``log/<git 分支名>/``）::

    log/<branch>/
    ├── run.log                 # 聚合运行日志（所有 logger 的消息）
    ├── console.log             # 启动脚本重定向的原始 stdout/stderr
    ├── summary.log             # 每次运行结束后追加的训练总结
    ├── engine/
    │   ├── train.log           # 训练细节
    │   └── eval.log            # 评估细节
    └── output/                 # 原 cfg.output_dir 的内容
        ├── loss_history.json
        ├── loss_curve_*.pdf/png
        ├── vis_sparse_patches/
        └── checkpoint/

目录解析优先级：

1. ``QUADDEC_RUN_DIR``：完整覆盖 run 目录（可以是相对当前工作目录的路径）。
   批量脚本用它为每个任务指定独立目录。
2. ``QUADDEC_LOG_ROOT`` / 默认 ``<repo>/log`` + git 分支名
   + 可选 ``QUADDEC_RUN_SUBDIR`` + 可选 ``QUADDEC_RUN_TASK``。

该模块只依赖标准库，可被启动脚本直接调用，也便于被复制到临时目录后在
其它分支上运行。
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_ROOT = PROJECT_ROOT / "log"

_ENV_RUN_DIR = "QUADDEC_RUN_DIR"
_ENV_LOG_ROOT = "QUADDEC_LOG_ROOT"
_ENV_SUBDIR = "QUADDEC_RUN_SUBDIR"
_ENV_TASK = "QUADDEC_RUN_TASK"
_ENV_RUN_ID = "QUADDEC_RUN_ID"

# 允许的目录字符（保留 "/" 以便 feat/xxx 之类的分支自然形成子目录）
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._/-]+")


@dataclass(frozen=True)
class RunPaths:
    """一次运行使用的全部路径。"""

    root: Path
    run_log: Path
    console_log: Path
    summary_log: Path
    engine_dir: Path
    output_dir: Path

    @property
    def engine_train_log(self) -> Path:
        return self.engine_dir / "train.log"

    @property
    def engine_eval_log(self) -> Path:
        return self.engine_dir / "eval.log"

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def _sanitize_relative(value: str) -> str:
    """把环境变量里的相对路径清理成安全的目录片段。"""
    value = value.strip().replace("\\", "/").strip("/")
    value = _UNSAFE_CHARS.sub("_", value)
    value = re.sub(r"/+", "/", value)
    parts = [p for p in value.split("/") if p and p not in (".", "..")]
    return "/".join(parts)


def _sanitize_branch(branch: str) -> str:
    branch = _sanitize_relative(branch)
    return branch or "unknown"


@lru_cache(maxsize=1)
def get_branch_name() -> str:
    """当前 git 分支名；detached HEAD 时用短 commit hash。"""
    override = os.environ.get("QUADDEC_BRANCH", "").strip()
    if override:
        return _sanitize_branch(override)
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        branch = result.stdout.strip() if result.returncode == 0 else ""
        if branch and branch != "HEAD":
            return _sanitize_branch(branch)
        if branch == "HEAD":
            sha = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            if sha:
                return _sanitize_branch(f"detached-{sha}")
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    return "unknown"


@lru_cache(maxsize=1)
def get_run_paths() -> RunPaths:
    """解析本次运行的目录。结果按进程缓存；子进程会继承环境变量后重新解析。"""
    override = os.environ.get(_ENV_RUN_DIR, "").strip()
    if override:
        root = Path(override).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
    else:
        log_root = os.environ.get(_ENV_LOG_ROOT, "").strip()
        base = Path(log_root).expanduser() if log_root else DEFAULT_LOG_ROOT
        if not base.is_absolute():
            base = PROJECT_ROOT / base
        root = base / _sanitize_branch(get_branch_name())

        subdir = _sanitize_relative(os.environ.get(_ENV_SUBDIR, ""))
        if subdir:
            root = root / subdir

        task = _sanitize_relative(os.environ.get(_ENV_TASK, ""))
        if task:
            root = root / task

    root = Path(os.path.normpath(root))
    return RunPaths(
        root=root,
        run_log=root / "run.log",
        console_log=root / "console.log",
        summary_log=root / "summary.log",
        engine_dir=root / "engine",
        output_dir=root / "output",
    )


def reset_run_paths_cache() -> None:
    """清空缓存（测试或运行中切换目录时使用）。"""
    get_run_paths.cache_clear()
    get_branch_name.cache_clear()
    get_run_id.cache_clear()


@lru_cache(maxsize=1)
def get_run_id() -> str:
    """本次运行的唯一标识。

    批量脚本会通过 ``QUADDEC_RUN_ID`` 为每个任务指定同一个 id，用于训练结束时
    与启动脚本补写总结时的幂等去重。直接运行 ``python train.py`` 时按启动时间
    自动生成。
    """
    override = os.environ.get(_ENV_RUN_ID, "").strip()
    if override:
        cleaned = _UNSAFE_CHARS.sub("_", override).strip("_")
        return cleaned or "run"
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def prepare_run_dir(paths: RunPaths | None = None) -> RunPaths:
    """创建 run 目录树并返回路径对象。"""
    paths = paths or get_run_paths()
    paths.ensure_dirs()
    return paths


def resolve_output_path(value: str, paths: RunPaths | None = None) -> str:
    """解析配置中的 ``./output/...`` 路径，返回第一个实际存在的候选。

    候选顺序：
    1. 当前 run 的 ``output/``；
    2. 推理任务（``<branch>/test``）自动指向训练 run 的 ``<branch>/output/``；
    3. 仓库根目录下旧版 ``./output/``。

    若都不存在，推理任务回退到同分支训练产物路径，训练任务回退到当前
    ``output/``，方便错误信息指向最可能的位置。
    """
    paths = paths or get_run_paths()
    text = str(value).strip()
    relative = None
    for prefix in ("./output/", "output/"):
        if text.startswith(prefix):
            relative = text[len(prefix):]
            break
    if text in ("./output", "output"):
        relative = ""
    if relative is None:
        return text

    candidates = [paths.output_dir / relative]
    sibling_train_output = paths.root.parent / "output" / relative
    is_inference = paths.root.name in ("test", "infer", "inference")
    if is_inference:
        candidates.append(sibling_train_output)
    candidates.append(PROJECT_ROOT / "output" / relative)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    # 都不存在时，推理任务默认指向同分支训练产物；训练任务指向当前 output
    return str(sibling_train_output if is_inference else candidates[0])
