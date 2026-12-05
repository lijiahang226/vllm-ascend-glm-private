# GLM-5.4 AISBench accuracy

Run the GSM8K test split, AIME 2026 I and II, and GPQA Diamond with the
same zero-shot prompts, answer extraction, and evaluators used in the
December 5 CATLASS PD run. The runner uses AISBench 3.1.20260630 in one
Python process and requires Python 3.12, that AISBench release, and `aiohttp`.

Prepare these files under the directory supplied to `--data-dir`.

| Path | Source |
| --- | --- |
| `gsm8k/train.jsonl` and `gsm8k/test.jsonl` | [OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data). The AISBench loader reads both files and the runner uses the test split. |
| `aime2026/aime2026.jsonl` | [MathArena AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026/tree/d61f486805306e6e6b5913504c07763a99e1b112), exported in problem order as JSONL with `problem`, `answer`, and `problem_idx`. |
| `gpqa/gpqa_diamond.csv` | [OpenAI simple-evals GPQA Diamond export](https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv). |

To reproduce the AIME file hash, download `data/train-00000-of-00001.parquet`
from the pinned revision and export it as UTF-8 with LF line endings.

```python
import json
from pathlib import Path

from pyarrow.parquet import read_table

rows = sorted(read_table("train-00000-of-00001.parquet").to_pylist(), key=lambda row: row["problem_idx"])
target = Path("data/aime2026/aime2026.jsonl")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8", newline="\n")
```

`run-config.json` records the evaluation file hashes, case counts, concurrency,
and sampling settings. The endpoint argument is the base URL of a service that
exposes `/v1/chat/completions`. Optional repeated `--model-endpoint` arguments
check the workers' model metadata before and after generation.

```sh
python run_aisbench_single_process.py --endpoint http://localhost:8080 --model glm54 --data-dir ./data --output ./results
python verify_aisbench_results.py --data-dir ./data --output ./results --report ./results/summary.json
```

Use the same output directory and launch settings to resume an interrupted run.
Keep one runner per output directory. The verifier reads the saved predictions,
checks their coverage and token limits, and recalculates each AISBench score.
