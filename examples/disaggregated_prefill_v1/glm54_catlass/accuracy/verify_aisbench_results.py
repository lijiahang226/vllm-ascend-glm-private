"""Independently check all saved requests, dataset revisions and AISBench scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

from run_aisbench_single_process import (
    DATASETS,
    ROOT,
    build,
    prepare,
    process,
    read_records,
    write_json,
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(args):
    manifest = load(ROOT / "run-config.json")
    if args.recorded_run:
        deployment = {"endpoint": "http://localhost", "model": args.model, "context_limit": args.context_limit}
    else:
        settings = load(args.output / "run-config.json")
        if settings["datasets"] != manifest:
            raise ValueError("Saved run settings differ from the benchmark manifest")
        deployment = settings["deployment"]
    finished = load(args.output / "finished.json")
    seen = set()
    checks = {}
    for name in DATASETS:
        spec = manifest[name]
        model, prompts, references, model_postprocessor, eval_cfg = prepare(name, spec, args.data_dir, deployment)
        records = read_records(args.output / f"{name}-predictions.jsonl")
        assert len(prompts) == len(references) == spec["questions"]
        assert set(records) == set(range(spec["questions"]))
        assert finished["datasets"][name]["state"] == "finished"
        assert finished["datasets"][name]["failed_ids"] == []
        assert model.generation_kwargs | {"max_tokens": model.max_out_len} == spec["sampling"]
        ordered = [records[key] for key in sorted(records)]
        for record in ordered:
            rid = record["response_id"]
            assert rid and rid not in seen
            seen.add(rid)
            assert 0 < record["completion_tokens"] <= model.max_out_len
            assert 0 < record["prompt_tokens"] <= deployment["context_limit"] - model.max_out_len
            assert record["finish_reason"] in {"stop", "length"}
        assert [row["gold"] for row in ordered] == references
        extracted = [
            process(process(row["prediction"], model_postprocessor), eval_cfg.get("pred_postprocessor"))
            for row in ordered
        ]
        score = build(eval_cfg["evaluator"]).score(predictions=extracted, references=references)
        saved = load(args.output / f"{name}-result.json")
        reasons = dict(Counter(row["finish_reason"] for row in ordered))
        correct = sum(item["correct"] for item in score["details"])
        lengths = [row["completion_tokens"] for row in ordered]
        assert saved["details"] == score["details"] and saved["accuracy"] == score["accuracy"]
        assert saved["sampling"] == spec["sampling"]
        assert saved["correct"] == correct and saved["total"] == len(ordered)
        assert saved["finish_reasons"] == reasons
        assert saved["completion_tokens"] == sum(lengths) and saved["max_completion_tokens"] == max(lengths)
        checks[name] = {
            "score": saved["accuracy"],
            "correct": correct,
            "total": len(ordered),
            "sampling": saved["sampling"],
            "finish_reasons": reasons,
            "failed_requests": 0,
            "completion_tokens": sum(lengths),
            "max_completion_tokens": max(lengths),
        }
    report = {
        "deployment": deployment,
        "aisbench_version": "3.1.20260630",
        "scoring": "AISBench dataset adapters and evaluators, zero-shot, one answer per question",
        "finished_at": finished["finished_at"],
        "total_responses": len(seen),
        "datasets": checks,
    }
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recorded-run", action="store_true", help="Verify a historical run without saved run settings"
    )
    parser.add_argument("--model", default="glm54", help="Model name for a historical run")
    parser.add_argument("--context-limit", type=int, default=135000, help="Context limit for a historical run")
    parser.add_argument("--report", type=Path, help="Write the report to this path")
    verify(parser.parse_args())
