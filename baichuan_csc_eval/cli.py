from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from baichuan_csc_eval.config import DEFAULT_MODEL_NAME, RunConfig, load_prompt_template, resolve_hf_token
from baichuan_csc_eval.data import discover_dataset_files, load_dataset
from baichuan_csc_eval.evaluator import summarize_all, summarize_dataset
from baichuan_csc_eval.inference import BaichuanPredictor
from baichuan_csc_eval.reporting import (
    append_eval_results,
    append_jsonl,
    configure_logger,
    format_summary_text,
    prepare_run_paths,
    write_json,
)
from baichuan_csc_eval.schema import PredictionRecord


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="使用 Hugging Face Baichuan2 模型评测中文拼写纠错数据集。")
    parser.add_argument("--input", required=True, help="一个 `.txt` 文件，或包含多个 `.txt` 的目录。")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Hugging Face 模型名称。")
    parser.add_argument("--hf-token", default=None, help="可选的 Hugging Face Token。默认读取环境变量 `HF_TOKEN`。")
    parser.add_argument("--prompt-template", default=None, help="直接传入 prompt 模板文本，必须包含 `{source}`。")
    parser.add_argument("--prompt-template-file", default=None, help="从文件读取 prompt 模板，必须包含 `{source}`。")
    parser.add_argument("--max-seq", type=int, default=256, help="恢复后的源句最大字符长度，超过则跳过。")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="生成时允许的最大新 token 数。")
    parser.add_argument("--output-dir", default="outputs", help="运行产物输出目录。")
    parser.add_argument("--eval-results-file", default="eval_results.txt", help="汇总结果追加写入的文件。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    parser.add_argument("--device-map", default="auto", help="传给 Transformers 的 `device_map`。")
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="加载模型时使用的 dtype。",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用 `trust_remote_code`。",
    )
    parser.add_argument(
        "--use-fast-tokenizer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否启用 fast tokenizer。",
    )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    prompt_template, prompt_template_label = load_prompt_template(
        inline_template=args.prompt_template,
        template_file=args.prompt_template_file,
    )
    return RunConfig(
        input_path=Path(args.input).expanduser().resolve(),
        model_name=args.model_name,
        prompt_template=prompt_template,
        prompt_template_label=prompt_template_label,
        output_dir=Path(args.output_dir).expanduser(),
        eval_results_file=Path(args.eval_results_file).expanduser(),
        max_seq=args.max_seq,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        hf_token=resolve_hf_token(args.hf_token),
        trust_remote_code=args.trust_remote_code,
        use_fast_tokenizer=args.use_fast_tokenizer,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)

    run_paths = prepare_run_paths(config.output_dir, config.model_name)
    logger = configure_logger(run_paths.log_file)
    logger.info("开始准备评测。")
    logger.info("本次配置：%s", config.to_dict())

    dataset_files = discover_dataset_files(config.input_path)
    logger.info("共发现 %s 个数据集文件。", len(dataset_files))

    datasets = [load_dataset(dataset_file) for dataset_file in dataset_files]
    for dataset in datasets:
        logger.info(
            "加载数据集完成：%s，有效样本=%s，无效行=%s。",
            dataset.path,
            len(dataset.samples),
            len(dataset.invalid_lines),
        )
        for invalid_line in dataset.invalid_lines:
            logger.warning(
                "发现无效样本：dataset=%s line=%s reason=%s",
                dataset.name,
                invalid_line["line_number"],
                invalid_line["reason"],
            )
            append_jsonl(run_paths.predictions_file, invalid_line)

    predictor = BaichuanPredictor(config=config, logger=logger)
    all_records: list[PredictionRecord] = []
    dataset_summaries: list[dict[str, object]] = []

    for dataset in datasets:
        logger.info("开始评测数据集：%s", dataset.path)
        dataset_records: list[PredictionRecord] = []
        progress = tqdm(dataset.samples, desc=f"评测 {dataset.name}", unit="sample")
        for sample in progress:
            record = predictor.predict(sample)
            dataset_records.append(record)
            all_records.append(record)
            append_jsonl(run_paths.predictions_file, record.to_json())

        dataset_summary = summarize_dataset(dataset, dataset_records)
        dataset_summaries.append(dataset_summary)
        logger.info(
            "数据集评测完成：%s，实际评测=%s，跳过=%s。",
            dataset.path,
            dataset_summary["counts"]["evaluated_samples"],
            dataset_summary["counts"]["skipped_samples"],
        )

    overall_summary = summarize_all(datasets, all_records)
    summary_payload = {
        "config": config.to_dict(),
        "run_paths": {
            "run_dir": str(run_paths.run_dir),
            "log_file": str(run_paths.log_file),
            "predictions_file": str(run_paths.predictions_file),
            "summary_file": str(run_paths.summary_file),
        },
        "overall": overall_summary,
        "datasets": dataset_summaries,
    }
    write_json(run_paths.summary_file, summary_payload)

    summary_text = format_summary_text(
        config=config,
        run_paths=run_paths,
        overall_summary=overall_summary,
        dataset_summaries=dataset_summaries,
    )
    append_eval_results(config.eval_results_file, summary_text)
    print(summary_text)
    logger.info("评测结束，摘要已写入：%s", config.eval_results_file)
    return 0

