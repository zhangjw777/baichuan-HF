from __future__ import annotations

from collections import Counter
from typing import Any

from Metrics import Metrics

from baichuan_csc_eval.schema import LoadedDataset, PredictionRecord


def _metric_dict(metric_values: tuple[float, float, float, float]) -> dict[str, float]:
    precision, recall, f1, fpr = metric_values
    return {
        "p": float(precision),
        "r": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def _legacy_correct_dict(metric_values: tuple[float, float, float, float, list[str], list[str], list[str]]) -> dict[str, Any]:
    precision, recall, f1, fpr, true_positive, false_positive, false_negative = metric_values
    return {
        "p": float(precision),
        "r": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "tp_count": len(true_positive),
        "fp_count": len(false_positive),
        "fn_count": len(false_negative),
    }


def summarize_dataset(dataset: LoadedDataset, records: list[PredictionRecord]) -> dict[str, Any]:
    return summarize_records(
        scope_name=dataset.name,
        scope_path=str(dataset.path),
        total_lines=dataset.total_lines,
        valid_samples=len(dataset.samples),
        invalid_lines=len(dataset.invalid_lines),
        records=records,
    )


def summarize_all(datasets: list[LoadedDataset], all_records: list[PredictionRecord]) -> dict[str, Any]:
    total_lines = sum(dataset.total_lines for dataset in datasets)
    valid_samples = sum(len(dataset.samples) for dataset in datasets)
    invalid_lines = sum(len(dataset.invalid_lines) for dataset in datasets)
    return summarize_records(
        scope_name="ALL",
        scope_path="ALL",
        total_lines=total_lines,
        valid_samples=valid_samples,
        invalid_lines=invalid_lines,
        records=all_records,
    )


def summarize_records(
    scope_name: str,
    scope_path: str,
    total_lines: int,
    valid_samples: int,
    invalid_lines: int,
    records: list[PredictionRecord],
) -> dict[str, Any]:
    evaluated_records = [record for record in records if not record.skipped]
    skipped_records = [record for record in records if record.skipped]
    warning_samples = sum(1 for record in evaluated_records if record.warnings)
    fallback_samples = sum(1 for record in evaluated_records if record.strategy.startswith("fallback"))
    skip_reasons = Counter(record.issue_type or "unknown_skip" for record in skipped_records)

    summary: dict[str, Any] = {
        "name": scope_name,
        "path": scope_path,
        "counts": {
            "total_lines": total_lines,
            "valid_samples": valid_samples,
            "invalid_lines": invalid_lines,
            "evaluated_samples": len(evaluated_records),
            "skipped_samples": len(skipped_records),
            "warning_samples": warning_samples,
            "fallback_samples": fallback_samples,
            "skip_reason_counts": dict(skip_reasons),
        },
        "metrics": None,
    }

    if not evaluated_records:
        return summary

    source_sentences = [record.sample.source for record in evaluated_records]
    target_sentences = [record.sample.target for record in evaluated_records]
    prediction_sentences = [record.prediction for record in evaluated_records]

    legacy_detect = Metrics.compute_detect(source_sentences, target_sentences, prediction_sentences)
    legacy_correct = Metrics.compute(source_sentences, target_sentences, prediction_sentences)
    sentence_detect = Metrics.compute_sentence_detect(source_sentences, target_sentences, prediction_sentences)
    sentence_correct = Metrics.compute_sentence_correct(source_sentences, target_sentences, prediction_sentences)
    char_detect = Metrics.compute_char_detect(source_sentences, target_sentences, prediction_sentences)
    char_correct = Metrics.compute_char_correct(source_sentences, target_sentences, prediction_sentences)

    summary["metrics"] = {
        "sentence_detect": _metric_dict(sentence_detect),
        "sentence_correct": _metric_dict(sentence_correct),
        "char_detect": _metric_dict(char_detect),
        "char_correct": _metric_dict(char_correct),
        "legacy_sentence_detect": _metric_dict(legacy_detect),
        "legacy_sentence_correct": _legacy_correct_dict(legacy_correct),
    }
    return summary

