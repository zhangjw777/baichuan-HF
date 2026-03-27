from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from baichuan_csc_eval.config import RunConfig


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    log_file: Path
    predictions_file: Path
    summary_file: Path


def prepare_run_paths(output_dir: Path, model_name: str) -> RunPaths:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name.split("/")[-1]).strip("-").lower()
    run_dir = output_dir.expanduser().resolve() / f"{timestamp}_{safe_model_name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return RunPaths(
        run_dir=run_dir,
        log_file=run_dir / "run.log",
        predictions_file=run_dir / "predictions.jsonl",
        summary_file=run_dir / "summary.json",
    )


def configure_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("baichuan_csc_eval")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_eval_results(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(content)
        if not content.endswith("\n"):
            file.write("\n")
        file.write("\n")


def format_summary_text(
    config: RunConfig,
    run_paths: RunPaths,
    overall_summary: dict[str, Any],
    dataset_summaries: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append(f"评测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"模型: {config.model_name}")
    lines.append(f"输入路径: {config.input_path}")
    lines.append(f"Prompt 模板: {config.prompt_template_label}")
    lines.append("Prompt 内容:")
    lines.extend(f"  {line}" for line in config.prompt_template.splitlines())
    lines.append(f"max_seq: {config.max_seq}")
    lines.append(f"max_new_tokens: {config.max_new_tokens}")
    lines.append(f"seed: {config.seed}")
    lines.append(f"device_map: {config.device_map}")
    lines.append(f"torch_dtype: {config.torch_dtype}")
    lines.append(f"运行目录: {run_paths.run_dir}")
    lines.append(f"逐样本结果: {run_paths.predictions_file}")
    lines.append("")
    lines.append("[总体汇总]")
    lines.extend(_format_scope_summary(overall_summary))

    for dataset_summary in dataset_summaries:
        lines.append("")
        lines.append(f"[数据集] {dataset_summary['name']}")
        lines.extend(_format_scope_summary(dataset_summary))

    lines.append("=" * 80)
    return "\n".join(lines)


def _format_scope_summary(summary: dict[str, Any]) -> list[str]:
    counts = summary["counts"]
    lines = [
        f"路径: {summary['path']}",
        f"总行数: {counts['total_lines']}",
        f"有效样本: {counts['valid_samples']}",
        f"无效行: {counts['invalid_lines']}",
        f"实际评测: {counts['evaluated_samples']}",
        f"跳过样本: {counts['skipped_samples']}",
        f"告警样本: {counts['warning_samples']}",
        f"回退原句样本: {counts['fallback_samples']}",
        f"跳过原因统计: {counts['skip_reason_counts']}",
    ]

    metrics = summary["metrics"]
    if not metrics:
        lines.append("指标: 没有可评测样本。")
        return lines

    lines.extend(
        [
            _format_metric_line("句子级检测(严格)", metrics["sentence_detect"]),
            _format_metric_line("句子级纠正(严格)", metrics["sentence_correct"]),
            _format_metric_line("字符级检测", metrics["char_detect"]),
            _format_metric_line("字符级纠正", metrics["char_correct"]),
            _format_metric_line("句子级检测(宽松兼容)", metrics["legacy_sentence_detect"]),
            _format_metric_line("句子级纠正(宽松兼容)", metrics["legacy_sentence_correct"]),
        ]
    )
    return lines


def _format_metric_line(title: str, metric: dict[str, Any]) -> str:
    return (
        f"{title}: "
        f"P={metric['p']:.4f} "
        f"R={metric['r']:.4f} "
        f"F1={metric['f1']:.4f} "
        f"FPR={metric['fpr']:.4f}"
    )
