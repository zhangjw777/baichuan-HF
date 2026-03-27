from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

DEFAULT_MODEL_NAME = "baichuan-inc/Baichuan2-7B-Base"


@dataclass(frozen=True)
class RunConfig:
    input_path: Path
    model_name: str
    prompt_template: str
    prompt_template_label: str
    output_dir: Path
    eval_results_file: Path
    max_seq: int
    max_new_tokens: int
    seed: int
    device_map: str
    torch_dtype: str
    hf_token: str | None
    trust_remote_code: bool
    use_fast_tokenizer: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "input_path": str(self.input_path),
            "model_name": self.model_name,
            "prompt_template": self.prompt_template,
            "prompt_template_label": self.prompt_template_label,
            "output_dir": str(self.output_dir),
            "eval_results_file": str(self.eval_results_file),
            "max_seq": self.max_seq,
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
            "device_map": self.device_map,
            "torch_dtype": self.torch_dtype,
            "trust_remote_code": self.trust_remote_code,
            "use_fast_tokenizer": self.use_fast_tokenizer,
            "hf_token_provided": bool(self.hf_token),
        }


def resolve_hf_token(explicit_token: str | None) -> str | None:
    if explicit_token:
        return explicit_token
    return os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")


def load_prompt_template(inline_template: str | None, template_file: str | None) -> tuple[str, str]:
    if inline_template and template_file:
        raise ValueError("`--prompt-template` 和 `--prompt-template-file` 不能同时使用。")

    if inline_template:
        template = inline_template
        label = "命令行内联模板"
    elif template_file:
        template_path = Path(template_file).expanduser().resolve()
        template = template_path.read_text(encoding="utf-8")
        label = str(template_path)
    else:
        template = files("baichuan_csc_eval").joinpath("templates/default_prompt.txt").read_text(encoding="utf-8")
        label = "内置默认模板"

    template = template.strip()
    if "{source}" not in template:
        raise ValueError("Prompt 模板必须包含 `{source}` 占位符。")

    return template, label


def render_prompt(template: str, source: str) -> str:
    return template.format(source=source)
