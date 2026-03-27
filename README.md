# Baichuan2 中文拼写纠错评测

这个项目用于直接调用 Hugging Face 上的 Baichuan2 模型，对中文拼写纠错 `.txt` 数据集做稳定、可复现的推理评测。项目不包含微调逻辑，默认模型为 `baichuan-inc/Baichuan2-7B-Base`，但支持命令行切换。

## 支持的数据格式

每一行必须是两列，使用 `\t` 分隔：

```text
<以空格分开的源句字符>\t<以空格分开的目标句字符>
```

例如：

```text
小 孩 有 多 大 ? 发 张 昭 片 看 看 。	小 孩 有 多 大 ? 发 张 照 片 看 看 。
```

读取时会先按 `\t` 切分，再去掉字符之间的空格，还原成正常句子后做推理与评测。

支持的输入：

- 单个 `.txt` 文件，例如 `OD-CSC.txt`
- 一个目录，自动扫描目录下全部 `.txt` 文件，例如 `lemon_v2`、`sighan_ecspell`

## 安装依赖

建议在服务器上使用 Python 3.10+：

```bash
pip install -e .
```

如果模型仓库需要认证，请提前设置：

```bash
export HF_TOKEN=你的_Hugging_Face_Token
```

## 运行方式

直接从仓库根目录运行：

```bash
python run_eval.py --input lemon_v2
```

也可以运行单个文件：

```bash
python run_eval.py --input OD-CSC.txt
```

常见参数示例：

```bash
python run_eval.py \
  --input sighan_ecspell \
  --model-name baichuan-inc/Baichuan2-7B-Base \
  --max-seq 256 \
  --max-new-tokens 128 \
  --output-dir outputs
```

自定义 prompt 模板：

```bash
python run_eval.py \
  --input OD-CSC.txt \
  --prompt-template-file custom_prompt.txt
```

模板必须包含 `{source}` 占位符，例如：

```text
你是中文拼写纠错助手。请纠正句子中的错别字，保持原意，尽量不要改变句子长度。
如果句子没有错误，直接输出原句。
只输出纠正后的句子，不要解释。
原句：{source}
纠正后：
```

## `max_seq` 说明

`max_seq` 按恢复后的源句字符长度判断。若样本长度超过该值，会跳过该样本并写入日志，不参与本次评测。

## 输出文件

每次运行会创建一个新的输出目录，例如：

```text
outputs/20260327_193000_baichuan2-7b-base/
```

目录内包含：

- `run.log`：本次运行日志
- `predictions.jsonl`：逐样本预测、跳过原因、异常告警、原始输出
- `summary.json`：结构化评测摘要

仓库根目录还会追加写入：

- `eval_results.txt`：每次评测的人类可读摘要

## 指标说明

评测语义对齐当前仓库中的 `Metrics.py`，会输出：

- 句子级检测（严格）
- 句子级纠正（严格）
- 字符级检测
- 字符级纠正
- 兼容旧接口的宽松句子级检测
- 兼容旧接口的宽松句子级纠正

## 设计取舍

- 推理默认使用贪心解码：`do_sample=False`，保证结果更稳定。
- 不做长句分块；超过 `max_seq` 的样本直接跳过并记录原因。
- 输出抽取会清理多余换行、前后缀、prompt echo，并优先选择与源句长度接近的候选。
- 如果模型输出为空、长度明显异常或疑似答非所问，会记录告警，必要时回退为原句，而不是静默吞掉。

## 入口

- `python run_eval.py ...`
- `python -m baichuan_csc_eval ...`
- 安装后可用 `baichuan-csc-eval ...`

