from __future__ import annotations

import difflib
import logging
import random
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baichuan_csc_eval.config import RunConfig, render_prompt
from baichuan_csc_eval.schema import EvalSample, PredictionRecord

_SPECIAL_TOKEN_PATTERNS = (
    re.compile(r"<\|[^>]+\|>"),
    re.compile(r"</?s>"),
    re.compile(r"<pad>"),
    re.compile(r"\[/?INST\]"),
    re.compile(r"<reserved_\d+>"),
)

_MARKER_PATTERNS = (
    re.compile(
        r"(?:纠正后(?:的句子)?|更正后(?:的句子)?|改正后(?:的句子)?|修正后(?:的句子)?|输出|答案|结果|最终答案|纠错结果)\s*(?:是|为|:|：)\s*(.+)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:corrected(?:sentence)?|answer|output|result)\s*(?:is|:)\s*(.+)", re.IGNORECASE),
)

_MARKER_PREFIX_PATTERN = re.compile(
    r"^(?:纠正后(?:的句子)?|更正后(?:的句子)?|改正后(?:的句子)?|修正后(?:的句子)?|输出|答案|结果|最终答案|纠错结果|corrected(?:sentence)?|answer|output|result)\s*(?:是|为|:|：)\s*",
    re.IGNORECASE,
)

_EXPLANATION_SEPARATORS = ("原因", "解释", "说明", "分析", "备注", "注释", "because", "reason")
_OFF_TOPIC_HINTS = (
    "纠错",
    "解释",
    "说明",
    "原因",
    "assistant",
    "system",
    "用户",
    "prompt",
    "输出如下",
    "答案如下",
)


@dataclass
class ExtractionResult:
    prediction: str
    cleaned_output: str
    strategy: str
    warnings: list[str]


@dataclass
class _Candidate:
    text: str
    strategy: str
    score: float


class PredictionExtractor:
    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    def extract(self, source: str, prompt: str, raw_output: str) -> ExtractionResult:
        warnings: list[str] = []
        cleaned_output = self._clean_raw_output(raw_output)
        cleaned_output = self._strip_prompt_echo(cleaned_output, prompt, source)

        if not cleaned_output:
            warnings.append("模型输出为空，已回退为原句。")
            return ExtractionResult(
                prediction=source,
                cleaned_output="",
                strategy="fallback_empty",
                warnings=warnings,
            )

        candidates = self._build_candidates(cleaned_output, source)
        if not candidates:
            warnings.append("无法从模型输出中抽取有效句子，已回退为原句。")
            return ExtractionResult(
                prediction=source,
                cleaned_output=cleaned_output,
                strategy="fallback_no_candidate",
                warnings=warnings,
            )

        best_candidate = max(candidates, key=lambda candidate: candidate.score)
        length_gap = abs(len(best_candidate.text) - len(source))
        if length_gap > 0:
            warnings.append(f"预测长度与源句不完全一致：src={len(source)}，pred={len(best_candidate.text)}。")

        if self._looks_off_topic(best_candidate.text, source, best_candidate.score):
            warnings.append("模型输出疑似答非所问，已回退为原句。")
            return ExtractionResult(
                prediction=source,
                cleaned_output=cleaned_output,
                strategy="fallback_off_topic",
                warnings=warnings,
            )

        if length_gap > 4:
            warnings.append("模型输出长度异常，已回退为原句。")
            return ExtractionResult(
                prediction=source,
                cleaned_output=cleaned_output,
                strategy="fallback_length_gap",
                warnings=warnings,
            )

        return ExtractionResult(
            prediction=best_candidate.text,
            cleaned_output=cleaned_output,
            strategy=best_candidate.strategy,
            warnings=warnings,
        )

    def _build_candidates(self, cleaned_output: str, source: str) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        seen: set[str] = set()

        def add_candidate(candidate_text: str, strategy: str) -> None:
            normalized = self._normalize_candidate(candidate_text, len(source))
            if not normalized or normalized in seen:
                return

            seen.add(normalized)
            candidates.append(
                _Candidate(
                    text=normalized,
                    strategy=strategy,
                    score=self._score_candidate(normalized, source),
                )
            )

        add_candidate(cleaned_output, "full_text")

        lines = [line.strip() for line in cleaned_output.splitlines() if line.strip()]
        for line in lines:
            add_candidate(line, "line")
            for pattern in _MARKER_PATTERNS:
                match = pattern.search(line)
                if match:
                    add_candidate(match.group(1), "marker_line")

        for pattern in _MARKER_PATTERNS:
            match = pattern.search(cleaned_output)
            if match:
                add_candidate(match.group(1), "marker_full")

        recovered = self._recover_best_window(cleaned_output, source)
        if recovered:
            add_candidate(recovered, "window_recovery")

        return candidates

    def _clean_raw_output(self, text: str) -> str:
        cleaned = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n").strip()
        for pattern in _SPECIAL_TOKEN_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
        return cleaned.strip()

    def _strip_prompt_echo(self, text: str, prompt: str, source: str) -> str:
        stripped = text.strip()
        if prompt and stripped.startswith(prompt):
            stripped = stripped[len(prompt) :].lstrip()

        source_patterns = (
            re.compile(rf"^(?:原句|输入|源句|句子)\s*[:：]\s*{re.escape(source)}\s*", re.IGNORECASE),
            re.compile(rf"^(?:source|input)\s*[:：]\s*{re.escape(source)}\s*", re.IGNORECASE),
        )
        for pattern in source_patterns:
            stripped = pattern.sub("", stripped, count=1).lstrip()

        return stripped

    def _normalize_candidate(self, text: str, source_length: int) -> str:
        candidate = text.strip()
        candidate = re.sub(r"^[>\-\*\d\.\)\(（）一二三四五六七八九十、\s]+", "", candidate)
        candidate = _MARKER_PREFIX_PATTERN.sub("", candidate).strip()
        candidate = self._strip_wrapping_pairs(candidate)
        candidate = re.sub(r"\s+", "", candidate)
        candidate = self._trim_explanation_tail(candidate, source_length)
        candidate = candidate.strip("：:，,;； \n\t")
        return candidate

    def _strip_wrapping_pairs(self, text: str) -> str:
        pairs = (('"', '"'), ("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"))
        candidate = text
        changed = True
        while changed and len(candidate) >= 2:
            changed = False
            for left, right in pairs:
                if candidate.startswith(left) and candidate.endswith(right):
                    candidate = candidate[1:-1].strip()
                    changed = True
                    break
        return candidate

    def _trim_explanation_tail(self, text: str, source_length: int) -> str:
        candidate = text
        if len(candidate) <= source_length + 2:
            return candidate

        min_prefix_length = max(1, source_length - 2)
        for separator in _EXPLANATION_SEPARATORS:
            index = candidate.lower().find(separator.lower())
            if index >= min_prefix_length:
                prefix = candidate[:index].rstrip("，,;；:： ")
                if prefix:
                    return prefix
        return candidate

    def _recover_best_window(self, cleaned_output: str, source: str) -> str | None:
        compact_text = re.sub(r"\s+", "", cleaned_output)
        if len(compact_text) <= len(source) + 4:
            return None

        best_text: str | None = None
        best_score = float("-inf")
        candidate_lengths = sorted(
            {
                max(1, len(source) - 2),
                max(1, len(source) - 1),
                len(source),
                len(source) + 1,
                len(source) + 2,
            }
        )

        for window_length in candidate_lengths:
            if window_length > len(compact_text):
                continue
            for start_index in range(0, len(compact_text) - window_length + 1):
                window = compact_text[start_index : start_index + window_length]
                score = self._score_candidate(window, source)
                if score > best_score:
                    best_score = score
                    best_text = window

        if best_text is None or best_score < 0.55:
            return None
        return best_text

    def _score_candidate(self, candidate: str, source: str) -> float:
        if not candidate:
            return float("-inf")

        sequence_ratio = difflib.SequenceMatcher(a=source, b=candidate).ratio()
        matched_positions = sum(1 for src_char, prd_char in zip(source, candidate) if src_char == prd_char)
        position_ratio = matched_positions / max(len(source), len(candidate), 1)
        length_gap = abs(len(candidate) - len(source))
        marker_hits = self._count_off_topic_hints(candidate)

        score = 0.75 * sequence_ratio + 0.75 * position_ratio
        score -= 0.12 * length_gap
        score -= 0.35 * marker_hits
        if length_gap == 0:
            score += 0.8
        elif length_gap <= 2:
            score += 0.2
        return score

    def _count_off_topic_hints(self, candidate: str) -> int:
        lower_candidate = candidate.lower()
        return sum(1 for hint in _OFF_TOPIC_HINTS if hint.lower() in lower_candidate)

    def _looks_off_topic(self, candidate: str, source: str, score: float) -> bool:
        length_gap = abs(len(candidate) - len(source))
        marker_hits = self._count_off_topic_hints(candidate)
        if not candidate:
            return True
        if score < 0.2:
            return True
        if marker_hits >= 2 and length_gap > 2:
            return True
        if len(candidate) > max(len(source) + 6, len(source) * 2):
            return True
        return False


class BaichuanPredictor:
    def __init__(self, config: RunConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.extractor = PredictionExtractor(logger)
        self._set_seed(config.seed)

        self.logger.info("开始加载 tokenizer：%s", config.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code,
            use_fast=config.use_fast_tokenizer,
            token=config.hf_token,
        )

        self.logger.info("开始加载模型：%s", config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code,
            torch_dtype=self._resolve_torch_dtype(config.torch_dtype),
            device_map=config.device_map,
            token=config.hf_token,
        )
        self.model.eval()

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        tokenizer_max_length = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_max_length, int) and 0 < tokenizer_max_length < 100000:
            self.model_max_length: int | None = tokenizer_max_length
        else:
            self.model_max_length = None

    def predict(self, sample: EvalSample) -> PredictionRecord:
        if len(sample.source) > self.config.max_seq:
            reason = f"源句长度超过 max_seq：src={len(sample.source)}，max_seq={self.config.max_seq}。"
            return self._build_skipped_record(sample, reason, "max_seq_exceeded")

        prompt = render_prompt(self.config.prompt_template, sample.source)
        tokenized_prompt = self.tokenizer(prompt, return_tensors="pt")
        input_token_count = int(tokenized_prompt["input_ids"].shape[-1])
        if self.model_max_length is not None and input_token_count > self.model_max_length:
            reason = f"Prompt token 长度超过模型上限：tokens={input_token_count}，limit={self.model_max_length}。"
            return self._build_skipped_record(sample, reason, "prompt_too_long", prompt, input_token_count)

        try:
            model_inputs = {
                key: value.to(self._get_input_device())
                for key, value in tokenized_prompt.items()
            }
            generation_max_new_tokens = max(16, min(self.config.max_new_tokens, len(sample.source) * 2 + 8))

            with torch.inference_mode():
                output_ids = self.model.generate(
                    **model_inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=generation_max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )

            generated_ids = output_ids[0, input_token_count:]
            raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            extraction = self.extractor.extract(
                source=sample.source,
                prompt=prompt,
                raw_output=raw_output,
            )
            if extraction.warnings:
                self.logger.warning(
                    "样本出现输出告警：dataset=%s line=%s warnings=%s",
                    sample.dataset_name,
                    sample.line_number,
                    " | ".join(extraction.warnings),
                )

            return PredictionRecord(
                sample=sample,
                prompt=prompt,
                input_token_count=input_token_count,
                raw_output=raw_output,
                cleaned_output=extraction.cleaned_output,
                prediction=extraction.prediction,
                strategy=extraction.strategy,
                warnings=extraction.warnings,
                skipped=False,
                issue_type="fallback" if extraction.strategy.startswith("fallback") else None,
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.exception(
                "样本推理失败：dataset=%s line=%s error=%s",
                sample.dataset_name,
                sample.line_number,
                exc,
            )
            return self._build_skipped_record(
                sample=sample,
                reason=f"推理异常：{exc}",
                issue_type="inference_error",
                prompt=prompt,
                input_token_count=input_token_count,
            )

    def _build_skipped_record(
        self,
        sample: EvalSample,
        reason: str,
        issue_type: str,
        prompt: str = "",
        input_token_count: int | None = None,
    ) -> PredictionRecord:
        self.logger.warning(
            "跳过样本：dataset=%s line=%s reason=%s",
            sample.dataset_name,
            sample.line_number,
            reason,
        )
        return PredictionRecord(
            sample=sample,
            prompt=prompt,
            input_token_count=input_token_count,
            prediction=sample.source,
            strategy="skipped",
            warnings=[reason],
            skipped=True,
            skip_reason=reason,
            issue_type=issue_type,
        )

    def _get_input_device(self) -> torch.device:
        try:
            first_parameter = next(self.model.parameters())
            return first_parameter.device
        except StopIteration:
            return torch.device("cpu")

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _resolve_torch_dtype(self, torch_dtype: str) -> torch.dtype | str:
        mapping: dict[str, torch.dtype | str] = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if torch_dtype not in mapping:
            raise ValueError(f"不支持的 torch dtype：{torch_dtype}")
        return mapping[torch_dtype]
