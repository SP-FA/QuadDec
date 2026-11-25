"""从训练/推理日志中提取关键指标，生成追加式训练总结。

设计目标：

* 只依赖标准库，既可以被 ``train.py`` / ``test.py`` 直接 import，也可以被
  启动脚本复制到临时目录后独立执行（``run_all_branches.sh`` 会切换到其它
  分支，不能依赖当前分支里一定存在本文件）。
* 幂等：以 (run id, 日志绝对路径) 为键，同一次运行重复调用不会重复追加。
* 兼容旧日志：没有 ``run.log`` 时可以直接解析 ``console.log``。

命令行用法::

    python utils/run_summary.py <log_file> \
        --summary-file <run_dir>/summary.log \
        --label <branch-or-config> --status success --exit-code 0
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

MARKER = "# ===== run-summary ====="

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}")
TRAIN_EPOCH_RE = re.compile(r"--- Train Epoch: \[(\d+)\] ---")
STAGE1_EPOCH_RE = re.compile(r"--- Stage 1 Eval Epoch: \[(\d+)/(\d+)\] ---")
BATCH_RE = re.compile(r"\bE: \[\d+\] \[\d+/(\d+)\]")

# 日志里的指标名 -> 展示名。集合故意保持固定，避免把 Memory Bank 等
# 旁路读数误当成主指标。
METRIC_ORDER = [
    "AUC",
    "HM",
    "Seen",
    "Unseen",
    "Attr Acc",
    "Obj Acc",
    "Attr Head Acc",
    "Obj Head Acc",
    "Comp Head Acc",
    "CLS Head Acc",
]

KV_RE = re.compile(
    r"^\s+([A-Za-z][A-Za-z0-9 _%():./+\-]*?):\s*"
    r"(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)\s*$"
)

ERROR_PATTERNS = (
    "Traceback (most recent call last)",
    "RuntimeError",
    "CUDA out of memory",
    "OutOfMemoryError",
    "Segmentation fault",
    "AssertionError",
    "ProcessExitedException",
    "NCCL error",
    "FileNotFoundError",
)

_IGNORE_ERROR_HINTS = ("Warning", "DeprecationWarning", "FutureWarning", "UserWarning")


@dataclass
class EpochRecord:
    epoch: int
    phase: str
    avg_loss: Optional[float] = None
    train_time: Optional[float] = None
    lr: Optional[float] = None
    avg_k: Optional[str] = None


@dataclass
class EvalRecord:
    epoch: Optional[int]
    metrics: dict = field(default_factory=dict)


@dataclass
class Stage1Record:
    epoch: Optional[int]
    total_epochs: Optional[int]
    metrics: dict = field(default_factory=dict)


@dataclass
class ParsedLog:
    evals: list = field(default_factory=list)
    stage1: list = field(default_factory=list)
    epochs: list = field(default_factory=list)
    batch_count: Optional[int] = None
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    errors: list = field(default_factory=list)


def _to_float(value: str) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _parse_kv_block(lines: list[str], start: int) -> tuple[dict, int]:
    """解析从 ``start`` 开始的缩进 ``Key: value`` 续行。

    MultilineAlignFormatter 会把多行消息的续行写成纯缩进文本，下一条带时间戳
    的日志出现即表示块结束。
    """
    values: dict[str, str] = {}
    i = start
    while i < len(lines):
        line = lines[i]
        if TS_RE.match(line):
            break
        if not line.strip():
            i += 1
            continue
        if not line[:1].isspace():
            break
        match = KV_RE.match(line)
        if match:
            values[match.group(1).strip()] = match.group(2)
        i += 1
    return values, i


def parse_log(log_file: Path) -> ParsedLog:
    text = Path(log_file).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # 同一分支目录的日志会跨多次运行追加。train.py / test.py 每次启动都会打印
    # ``Run directory: ...`` 横幅，因此只解析最后一次运行之后的内容。
    run_start = 0
    for index, line in enumerate(lines):
        if "Run directory:" in line:
            run_start = index
    if run_start:
        lines = lines[run_start:]

    parsed = ParsedLog()

    current_epoch: Optional[int] = None
    current_stage1_epoch: Optional[int] = None
    current_stage1_total: Optional[int] = None
    phase = "stage2"

    i = 0
    while i < len(lines):
        line = lines[i]

        ts_match = TS_RE.match(line)
        if ts_match:
            if parsed.first_ts is None:
                parsed.first_ts = ts_match.group(1)
            parsed.last_ts = ts_match.group(1)

        batch_match = BATCH_RE.search(line)
        if batch_match:
            parsed.batch_count = max(parsed.batch_count or 0, int(batch_match.group(1)))

        if "Stage 1:" in line and "Stage 1 Eval" not in line:
            phase = "stage1"
        elif "Stage 2:" in line or "Start training on" in line:
            phase = "stage2"

        epoch_match = TRAIN_EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1)) + 1
            values, i = _parse_kv_block(lines, i + 1)
            parsed.epochs.append(
                EpochRecord(
                    epoch=current_epoch,
                    phase=phase,
                    avg_loss=_to_float(values.get("Avg Loss", "")),
                    train_time=_to_float(values.get("Train time", "")),
                    lr=_to_float(values.get("LR", "")),
                    avg_k=values.get("Avg k"),
                )
            )
            continue

        stage1_match = STAGE1_EPOCH_RE.search(line)
        if stage1_match:
            current_stage1_epoch = int(stage1_match.group(1))
            current_stage1_total = int(stage1_match.group(2))
            values, i = _parse_kv_block(lines, i + 1)
            parsed.stage1.append(
                Stage1Record(
                    epoch=current_stage1_epoch,
                    total_epochs=current_stage1_total,
                    metrics=_normalize_stage1(values),
                )
            )
            continue

        if "--- Stage 1 Evaluation ---" in line:
            values, i = _parse_kv_block(lines, i + 1)
            # 该块由 engine 打印，没有显式 epoch；用最近一次 Train Epoch 推断
            # （Train Epoch [E] 后的评估对应第 E+1 个 epoch），而不是沿用上一轮
            # 的 Stage 1 Eval Epoch，避免 epoch 标签滞后一轮。
            epoch = current_epoch if current_epoch is not None else current_stage1_epoch
            parsed.stage1.append(
                Stage1Record(
                    epoch=epoch,
                    total_epochs=current_stage1_total,
                    metrics=_normalize_stage1(values),
                )
            )
            continue

        if "--- Evaluation ---" in line:
            values, i = _parse_kv_block(lines, i + 1)
            metrics = _normalize_eval(values)
            if metrics:
                parsed.evals.append(EvalRecord(epoch=current_epoch, metrics=metrics))
            continue

        i += 1

    parsed.errors = _extract_errors(lines)
    return parsed


def _normalize_eval(values: dict) -> dict:
    metrics = {}
    for label, value in values.items():
        if label in METRIC_ORDER:
            number = _to_float(value)
            if number is not None:
                metrics[label] = number
    return metrics


def _normalize_stage1(values: dict) -> dict:
    metrics = {}
    aliases = {
        "Obj Head Acc": "o_head_acc",
        "loss_obj": "loss_obj",
        "loss_aux_obj": "loss_aux_obj",
        "total_loss": "total_loss",
    }
    for label, key in aliases.items():
        if label in values:
            number = _to_float(values[label])
            if number is not None:
                metrics[key] = number
    return metrics


def _extract_errors(lines: list[str]) -> list[str]:
    found: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(hint in stripped for hint in _IGNORE_ERROR_HINTS):
            continue
        if any(pattern in stripped for pattern in ERROR_PATTERNS):
            if len(stripped) > 220:
                stripped = stripped[:217] + "..."
            if stripped not in found:
                found.append(stripped)
    return found[-8:]


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "—"
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _fmt_wall_span(first: Optional[str], last: Optional[str]) -> str:
    if not first or not last:
        return "—"
    try:
        start = datetime.strptime(first, "%Y-%m-%d %H:%M:%S")
        end = datetime.strptime(last, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return f"{first} → {last}"
    return f"{first} → {last}  ({_fmt_duration((end - start).total_seconds())})"


def _best_metrics(evals: list[EvalRecord]) -> dict[str, tuple[float, Optional[int]]]:
    best: dict[str, tuple[float, Optional[int]]] = {}
    for record in evals:
        for label, value in record.metrics.items():
            if label not in best or value > best[label][0]:
                best[label] = (value, record.epoch)
    return best


def _loss_summary(epochs: list[EpochRecord]) -> Optional[dict]:
    valid = [e for e in epochs if e.avg_loss is not None]
    if not valid:
        return None
    best = min(valid, key=lambda e: e.avg_loss)
    return {
        "count": len(valid),
        "first": valid[0].avg_loss,
        "first_epoch": valid[0].epoch,
        "last": valid[-1].avg_loss,
        "last_epoch": valid[-1].epoch,
        "best": best.avg_loss,
        "best_epoch": best.epoch,
        "train_seconds": sum(e.train_time for e in valid if e.train_time is not None),
    }


def _status_text(status: Optional[str], exit_code: Optional[int], errors: list[str]) -> str:
    failed = status == "failed" or (exit_code is not None and exit_code != 0)
    if failed:
        label = "❌ 失败"
    elif status == "success" or (exit_code == 0 and not errors):
        label = "✅ 成功"
    elif errors:
        label = "⚠️ 有异常"
    else:
        label = "⚠️ 未知"
    if exit_code is not None:
        label += f" (exit code {exit_code})"
    return label


def build_summary(
    log_file: Path,
    parsed: ParsedLog,
    label: Optional[str] = None,
    status: Optional[str] = None,
    exit_code: Optional[int] = None,
) -> str:
    log_file = Path(log_file).resolve()
    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f"训练总结  [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
    lines.append("=" * 88)
    if label:
        lines.append(f"标签:    {label}")
    lines.append(f"状态:    {_status_text(status, exit_code, parsed.errors)}")
    lines.append(f"日志:    {log_file}")
    lines.append(f"时间:    {_fmt_wall_span(parsed.first_ts, parsed.last_ts)}")

    main_epochs = [e for e in parsed.epochs if e.phase == "stage2"]
    stage1_epochs = [e for e in parsed.epochs if e.phase == "stage1"]
    loss = _loss_summary(main_epochs) or _loss_summary(stage1_epochs)
    if loss:
        scope = "Stage 2" if main_epochs else "Stage 1"
        lines.append(
            f"训练:    {loss['count']} 个 epoch"
            + (f" × {parsed.batch_count} batches" if parsed.batch_count else "")
            + f" ({scope})；Avg Loss {loss['first']:.4f} → {loss['last']:.4f}"
            f"（最佳 {loss['best']:.4f} @ epoch {loss['best_epoch']}）"
        )
        if loss["train_seconds"]:
            lines.append(f"训练耗时: {_fmt_duration(loss['train_seconds'])}（{loss['count']} 个 epoch 累计）")
    elif parsed.batch_count:
        lines.append(f"训练:    每 epoch {parsed.batch_count} batches（未找到 epoch 汇总行）")

    if parsed.evals:
        last = parsed.evals[-1]
        last_epoch = f" @ epoch {last.epoch}" if last.epoch is not None else ""
        lines.append(f"评估:    {len(parsed.evals)} 次；最近一次{last_epoch}")
        lines.append("-" * 88)
        lines.append("最佳指标（取所有评估记录的最大值）:")
        best = _best_metrics(parsed.evals)
        for metric in METRIC_ORDER:
            if metric not in best:
                continue
            value, epoch = best[metric]
            last_value = last.metrics.get(metric)
            epoch_text = f"@ epoch {epoch}" if epoch is not None else ""
            lines.append(
                f"  {metric:<16}: {_fmt(value)}  {epoch_text}"
                f"  (最后 {_fmt(last_value)})"
            )
    else:
        lines.append("评估:    未找到评估记录")

    best_stage1 = None
    for record in parsed.stage1:
        value = record.metrics.get("o_head_acc")
        if value is None:
            continue
        if best_stage1 is None or value > best_stage1[0]:
            best_stage1 = (value, record.epoch, record.metrics)
    if best_stage1 is not None:
        value, epoch, metrics = best_stage1
        epoch_text = f" @ epoch {epoch}" if epoch is not None else ""
        lines.append("-" * 88)
        lines.append(f"Stage 1: 最佳 Obj Head Acc {_fmt(value)}{epoch_text}")
        if "loss_obj" in metrics:
            lines.append(f"         对应 loss_obj {_fmt(metrics['loss_obj'])}")

    if parsed.errors:
        lines.append("-" * 88)
        lines.append("异常摘要:")
        for error in parsed.errors:
            lines.append(f"  - {error}")

    lines.append("=" * 88)
    return "\n".join(lines)


def _log_needle(log_file: Path) -> str:
    return f"# log: {Path(log_file).resolve()}"


def _default_run_id() -> str:
    return os.environ.get("QUADDEC_RUN_ID", "").strip() or datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def find_existing_summary(
    summary_file: Path, log_file: Path, run_id: str
) -> Optional[str]:
    """返回已存在且属于同一 run_id + 日志的总结正文；不存在则返回 None。"""
    summary_file = Path(summary_file)
    if not summary_file.exists():
        return None
    content = summary_file.read_text(encoding="utf-8", errors="replace")
    log_needle = _log_needle(log_file)
    run_needle = f"# run: {run_id}"
    for block in content.split(MARKER)[1:]:
        block_lines = block.strip("\n").splitlines()
        header = {line.strip() for line in block_lines[:3]}
        if run_needle in header and log_needle in header:
            body = [
                line for line in block_lines
                if line.strip() not in (run_needle, log_needle)
            ]
            return "\n".join(body).strip("\n")
    return None


def append_run_summary(
    run_dir: Optional[Path | str] = None,
    log_file: Optional[Path | str] = None,
    summary_file: Optional[Path | str] = None,
    label: Optional[str] = None,
    status: Optional[str] = None,
    exit_code: Optional[int] = None,
    run_id: Optional[str] = None,
    force: bool = False,
    echo: bool = True,
) -> Optional[Path]:
    """生成并追加训练总结，返回 summary 文件路径。

    ``log_file`` 为空时优先选择 ``run_dir/run.log``（统一日志），否则回退到
    ``run_dir/console.log``（旧分支只有重定向输出）。
    """
    run_id = run_id or _default_run_id()
    if run_dir is not None:
        run_dir = Path(run_dir)
    if log_file is None:
        if run_dir is None:
            raise ValueError("run_dir 与 log_file 至少需要提供一个")
        for candidate in ("run.log", "console.log"):
            path = run_dir / candidate
            if path.is_file() and path.stat().st_size > 0:
                log_file = path
                break
        if log_file is None:
            log_file = run_dir / "console.log"
    log_file = Path(log_file)

    if summary_file is None:
        summary_file = (run_dir if run_dir is not None else log_file.parent) / "summary.log"
    summary_file = Path(summary_file)

    if not log_file.is_file() or log_file.stat().st_size == 0:
        if echo:
            print(f"[run-summary] 日志不存在或为空，跳过总结：{log_file}", file=sys.stderr)
        return None

    if not force:
        existing = find_existing_summary(summary_file, log_file, run_id)
        if existing is not None:
            if echo:
                print(existing)
            return summary_file

    parsed = parse_log(log_file)
    text = build_summary(
        log_file,
        parsed,
        label=label,
        status=status,
        exit_code=exit_code,
    )

    summary_file.parent.mkdir(parents=True, exist_ok=True)
    block = f"{MARKER}\n# run: {run_id}\n{_log_needle(log_file)}\n{text}\n\n"
    with summary_file.open("a", encoding="utf-8") as handle:
        handle.write(block)

    if echo:
        print(text)
    return summary_file


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="从训练日志提取关键指标并追加训练总结",
    )
    parser.add_argument("log_file", help="训练日志（run.log 或 console.log）")
    parser.add_argument("--summary-file", help="总结文件路径（默认与日志同目录的 summary.log）")
    parser.add_argument("--run-dir", help="运行目录（用于推导日志/总结路径）")
    parser.add_argument("--label", help="任务标签，如分支名或配置文件名")
    parser.add_argument(
        "--status",
        choices=["success", "failed", "unknown"],
        help="任务状态（未指定时由 --exit-code 推断）",
    )
    parser.add_argument("--exit-code", type=int, help="训练进程退出码")
    parser.add_argument("--run-id", help="本次运行 id（默认取 QUADDEC_RUN_ID 或当前时间）")
    parser.add_argument("--force", action="store_true", help="即使已有总结也重新追加")
    parser.add_argument("--quiet", action="store_true", help="不打印总结正文")
    args = parser.parse_args(argv)

    status = args.status
    if status is None and args.exit_code is not None:
        status = "success" if args.exit_code == 0 else "failed"

    result = append_run_summary(
        run_dir=args.run_dir,
        log_file=args.log_file,
        summary_file=args.summary_file,
        label=args.label,
        status=status,
        exit_code=args.exit_code,
        run_id=args.run_id,
        force=args.force,
        echo=not args.quiet,
    )
    return 0 if result is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
