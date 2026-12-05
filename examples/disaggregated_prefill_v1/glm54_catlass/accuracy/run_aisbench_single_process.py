"""Run the GLM-5.4 AISBench accuracy pipelines against an OpenAI-compatible proxy."""

import argparse
import asyncio
import hashlib
import json
import runpy
import traceback
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

import aiohttp
from ais_bench.benchmark.models.output import RequestOutput

ROOT = Path(__file__).resolve().parent
DATASETS = ("gsm8k", "aime2026", "gpqa")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve(name):
    module, attribute = name.rsplit(".", 1)
    return getattr(import_module(module), attribute)


def build(cfg, **extra):
    args = dict(cfg)
    return resolve(args.pop("type"))(**args, **extra)


def process(value, cfg):
    if not cfg:
        return value
    args = dict(cfg)
    return resolve(args.pop("type"))(value, **args)


def prepare(name, spec, data_dir, deployment):
    cfg = runpy.run_path(str(ROOT / f"{name}_r4.py"))
    data_cfg = dict(cfg["datasets"][0])
    infer_cfg = data_cfg.pop("infer_cfg")
    eval_cfg = data_cfg.pop("eval_cfg")
    data_file = data_dir / spec["data"]
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != spec["data_sha256"]:
        raise ValueError(f"{name} dataset does not match the benchmark revision: {data_file}")
    data_cfg["path"] = str(data_file if name == "aime2026" else data_file.parent)
    dataset = build(data_cfg)
    retriever = build(infer_cfg["retriever"], dataset=dataset, prompt_template=infer_cfg["prompt_template"])
    model_cfg = dict(cfg["models"][0])
    postprocess = model_cfg.pop("pred_postprocessor")
    model_cfg.update(model=deployment["model"], url=deployment["endpoint"])
    model = build(
        {
            key: value
            for key, value in model_cfg.items()
            if key not in ("attr", "abbr", "batch_size", "request_rate", "use_timestamp")
        }
    )
    prompts = [
        model.parse_template(retriever.generate_prompt_for_generate_task(i, retriever.generate_ice(ice)), mode="gen")
        for i, ice in enumerate(retriever.retrieve())
    ]
    references = [process(ans, eval_cfg.get("dataset_postprocessor")) for ans in retriever.get_gold_ans()]
    if len(prompts) != spec["questions"] or len(references) != len(prompts):
        raise ValueError(f"{name} has {len(prompts)} prompts and {len(references)} references")
    return model, prompts, references, postprocess, eval_cfg


class StreamError(RuntimeError):
    pass


async def sample(session, model, prompt, expected):
    output = RequestOutput()
    body = await model.get_request_body(prompt, model.max_out_len, output)
    sampling = {field: body[field] for field in expected}
    if sampling != expected or ("top_k" in body) != ("top_k" in expected):
        raise ValueError(f"Unexpected sampling parameters: {sampling}")
    done = False
    finish = None
    response_id = None
    async with session.post(model.url, json=body, headers=model.headers) as response:
        if response.status != 200:
            error = (await response.text())[:1000]
            raise StreamError(f"HTTP {response.status}: {error}")
        async for raw in model.iter_lines(response.content):
            line = raw.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise StreamError("Expected a data event in the response stream")
            data = line.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise StreamError(str(event["error"]))
            response_id = event.get("id", response_id)
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
            await model.parse_stream_response(event, output)
    if not done or finish not in {"stop", "length"} or not (0 < output.output_tokens <= model.max_out_len):
        raise StreamError(f"Incomplete response: done={done}, finish={finish}, tokens={output.output_tokens}")
    return {
        "response_id": response_id,
        "prediction": output.get_prediction(),
        "finish_reason": finish,
        "prompt_tokens": output.input_tokens,
        "completion_tokens": output.output_tokens,
    }


def read_records(path):
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in records:
                raise ValueError(f"Duplicate record {row['id']} in {path}")
            records[row["id"]] = row
    return records


async def run_dataset(session, name, spec, progress, args, deployment):
    model, prompts, references, model_post, eval_cfg = prepare(name, spec, args.data_dir, deployment)
    destination = args.output / f"{name}-predictions.jsonl"
    records = read_records(destination)
    total = len(prompts)
    if set(records) - set(range(total)):
        raise ValueError(f"Invalid sample indices in {destination}")
    indices = iter(i for i in range(total) if i not in records)
    failures = []
    status = progress[name]
    status.update(state="running", completed=len(records))
    write_json(args.output / "progress.json", progress)
    print(
        f"{name}: {len(records)}/{total}; concurrency={spec['concurrency']}; AISBench model URL={model.url}", flush=True
    )

    async def worker():
        for index in indices:
            for attempt in range(1, 4):
                try:
                    row = await sample(session, model, prompts[index], spec["sampling"])
                    break
                except (aiohttp.ClientError, TimeoutError, StreamError, ValueError) as error:
                    print(f"{name} sample {index}, attempt {attempt}: {error}", flush=True)
                    if attempt == 3:
                        failures.append(index)
                        row = None
                    else:
                        await asyncio.sleep(2**attempt)
            if row is None:
                continue
            row.update(id=index, gold=references[index])
            with destination.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            records[index] = row
            status["completed"] = len(records)
            status["finish_reasons"][row["finish_reason"]] += 1
            write_json(args.output / "progress.json", progress)

    status["finish_reasons"] = {"stop": 0, "length": 0}
    for row in records.values():
        status["finish_reasons"][row["finish_reason"]] += 1
    await asyncio.gather(*(worker() for _ in range(spec["concurrency"])))
    status.update(failed_ids=sorted(failures))
    if len(records) != total:
        status.update(state="incomplete")
        write_json(args.output / "progress.json", progress)
        return

    ordered = [records[i] for i in range(total)]
    if [row["gold"] for row in ordered] != references:
        raise ValueError(f"Saved references differ from the AISBench {name} dataset")
    predictions = [
        process(process(row["prediction"], model_post), eval_cfg.get("pred_postprocessor")) for row in ordered
    ]
    evaluator = build(eval_cfg["evaluator"])
    score = evaluator.score(predictions=predictions, references=references)
    details = score["details"]
    assert len(details) == total
    correct = sum(detail["correct"] for detail in details)
    assert abs(score["accuracy"] - 100 * correct / total) < 1e-9
    result = {
        "dataset": name,
        "accuracy": score["accuracy"],
        "correct": correct,
        "total": total,
        "sampling": spec["sampling"],
        "finish_reasons": dict(Counter(row["finish_reason"] for row in ordered)),
        "completion_tokens": sum(row["completion_tokens"] for row in ordered),
        "max_completion_tokens": max(row["completion_tokens"] for row in ordered),
        "details": details,
    }
    write_json(args.output / f"{name}-result.json", result)
    status.update(state="finished", correct=correct, accuracy=score["accuracy"])
    write_json(args.output / "progress.json", progress)
    print(f"{name}: {correct}/{total} correct, accuracy={score['accuracy']:.4f}%", flush=True)


def model_metadata(model_endpoints, model):
    opener = build_opener(ProxyHandler({}))
    summaries = {}
    for endpoint in model_endpoints:
        with opener.open(endpoint.rstrip("/") + "/v1/models", timeout=10) as response:
            live = next((item for item in json.load(response)["data"] if item["id"] == model), None)
        if live is None:
            raise ValueError(f"{endpoint} does not serve {model}")
        summaries[endpoint] = {key: live[key] for key in ("id", "root", "max_model_len")}
    return summaries


async def main(args):
    manifest = json.loads((ROOT / "run-config.json").read_text(encoding="utf-8"))
    metadata = model_metadata(args.model_endpoint, args.model)
    if any(info["max_model_len"] < args.context_limit for info in metadata.values()):
        raise ValueError("A model endpoint does not support the requested context limit")
    deployment = {
        "endpoint": args.endpoint.rstrip("/"),
        "model": args.model,
        "context_limit": args.context_limit,
        "model_metadata": metadata,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    run_config = {"deployment": deployment, "datasets": manifest}
    path = args.output / "run-config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != run_config:
            raise ValueError(f"Cannot resume a run with different settings: {args.output}")
    elif any(args.output.iterdir()):
        raise ValueError(f"Use a new directory for benchmark results: {args.output}")
    else:
        write_json(path, run_config)
    progress = {name: {"state": "starting", "completed": 0, "total": manifest[name]["questions"]} for name in DATASETS}
    write_json(args.output / "progress.json", progress)
    timeout = aiohttp.ClientTimeout(total=None, connect=20, sock_read=180)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        outcomes = await asyncio.gather(
            *(run_dataset(session, name, manifest[name], progress, args, deployment) for name in DATASETS),
            return_exceptions=True,
        )
    for name, outcome in zip(DATASETS, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            traceback.print_exception(outcome)
            progress[name].update(state="error", error=str(outcome))
    write_json(args.output / "progress.json", progress)
    if model_metadata(args.model_endpoint, args.model) != metadata:
        raise RuntimeError("A model endpoint changed during the run")
    if any(state["state"] != "finished" for state in progress.values()):
        raise SystemExit(1)
    write_json(
        args.output / "finished.json", {"finished_at": datetime.now().astimezone().isoformat(), "datasets": progress}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Base URL before /v1/chat/completions")
    parser.add_argument("--model", default="glm54")
    parser.add_argument("--context-limit", type=int, default=135000)
    parser.add_argument(
        "--model-endpoint", action="append", default=[], help="Optional separate base URL serving /v1/models"
    )
    args = parser.parse_args()
    for endpoint in [args.endpoint, *args.model_endpoint]:
        url = urlsplit(endpoint)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
            parser.error("Endpoints must be HTTP(S) base URLs without user info, query or fragment")
    asyncio.run(main(args))
