from __future__ import annotations

from pathlib import Path

from baichuan_csc_eval.schema import EvalSample, LoadedDataset


def discover_dataset_files(input_path: Path) -> list[Path]:
    path = input_path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"输入路径不存在：{path}")

    if path.is_file():
        if path.suffix.lower() != ".txt":
            raise ValueError(f"当前仅支持 `.txt` 文件，收到：{path}")
        return [path.resolve()]

    dataset_files = sorted(file.resolve() for file in path.glob("*.txt") if file.is_file())
    if not dataset_files:
        raise ValueError(f"目录下没有找到 `.txt` 文件：{path}")
    return dataset_files


def restore_text(field: str) -> str:
    return "".join(field.strip().split())


def load_dataset(dataset_path: Path) -> LoadedDataset:
    samples: list[EvalSample] = []
    invalid_lines: list[dict[str, object]] = []
    total_lines = 0

    with dataset_path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            stripped_line = raw_line.rstrip("\n")
            if not stripped_line.strip():
                continue

            total_lines += 1
            parts = stripped_line.split("\t")
            if len(parts) != 2:
                invalid_lines.append(
                    {
                        "type": "invalid_line",
                        "dataset_name": dataset_path.name,
                        "dataset_path": str(dataset_path),
                        "line_number": line_number,
                        "reason": "字段数不是 2，无法按 `src\\ttrg` 解析。",
                        "raw_line": stripped_line,
                    }
                )
                continue

            source = restore_text(parts[0])
            target = restore_text(parts[1])
            if not source or not target:
                invalid_lines.append(
                    {
                        "type": "invalid_line",
                        "dataset_name": dataset_path.name,
                        "dataset_path": str(dataset_path),
                        "line_number": line_number,
                        "reason": "源句或目标句为空。",
                        "raw_line": stripped_line,
                    }
                )
                continue

            if len(source) != len(target):
                invalid_lines.append(
                    {
                        "type": "invalid_line",
                        "dataset_name": dataset_path.name,
                        "dataset_path": str(dataset_path),
                        "line_number": line_number,
                        "reason": f"源句和目标句长度不一致：src={len(source)}，trg={len(target)}。",
                        "raw_line": stripped_line,
                        "source": source,
                        "target": target,
                    }
                )
                continue

            samples.append(
                EvalSample(
                    dataset_name=dataset_path.name,
                    dataset_path=dataset_path,
                    line_number=line_number,
                    source=source,
                    target=target,
                )
            )

    return LoadedDataset(
        name=dataset_path.name,
        path=dataset_path,
        total_lines=total_lines,
        samples=samples,
        invalid_lines=invalid_lines,
    )

