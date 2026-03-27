from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalSample:
    dataset_name: str
    dataset_path: Path
    line_number: int
    source: str
    target: str


@dataclass
class LoadedDataset:
    name: str
    path: Path
    total_lines: int
    samples: list[EvalSample]
    invalid_lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PredictionRecord:
    sample: EvalSample
    prompt: str = ""
    input_token_count: int | None = None
    raw_output: str = ""
    cleaned_output: str = ""
    prediction: str = ""
    strategy: str = ""
    warnings: list[str] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str | None = None
    issue_type: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "type": "prediction",
            "dataset_name": self.sample.dataset_name,
            "dataset_path": str(self.sample.dataset_path),
            "line_number": self.sample.line_number,
            "source": self.sample.source,
            "target": self.sample.target,
            "prompt": self.prompt,
            "input_token_count": self.input_token_count,
            "raw_output": self.raw_output,
            "cleaned_output": self.cleaned_output,
            "prediction": self.prediction,
            "strategy": self.strategy,
            "warnings": self.warnings,
            "status": "skipped" if self.skipped else "evaluated",
            "skip_reason": self.skip_reason,
            "issue_type": self.issue_type,
        }

