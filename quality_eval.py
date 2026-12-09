#!/usr/bin/env python3
"""Run the fixed Branch Q coding and exact-math evaluation set."""

import argparse
import ast
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lab

DEFAULT_DATASET = HERE / "evals" / "branch-q-v1.jsonl"
SAFE_IMPORTS = {
    "__future__",
    "bisect",
    "collections",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "re",
    "statistics",
    "string",
    "typing",
}
SAFE_BUILTINS = {
    "abs",
    "all",
    "any",
    "bool",
    "bytes",
    "chr",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "ord",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "NotImplementedError",
    "OverflowError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
}
FORBIDDEN_NAMES = {
    "__builtins__",
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}

TEST_RUNNER = r'''
import ast
import builtins
import json
import sys

safe_imports = set(sys.argv[4].split(","))
allowed_names = set(sys.argv[5].split(","))
source_path, tests_path, entry_point = sys.argv[1:4]
with open(source_path, encoding="utf-8") as source_file:
    source = source_file.read()
with open(tests_path, encoding="utf-8") as tests_file:
    cases = json.load(tests_file)

tree = ast.parse(source, filename="<submission>", mode="exec")
for node in tree.body:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import) else [node.module.split(".")[0]]
        if isinstance(node, ast.ImportFrom) and node.level:
            raise ValueError("relative imports are not allowed")
        if any(name not in safe_imports for name in names):
            raise ValueError("import is not allowed")
    elif isinstance(node, ast.FunctionDef):
        if node.name.startswith("_"):
            raise ValueError("private top-level definitions are not allowed")
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        value = node.value
        if value is None:
            continue
        ast.literal_eval(value)
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        continue
    else:
        raise ValueError("only imports, definitions, and literal constants are allowed at module scope")

for node in ast.walk(tree):
    if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {
        "breakpoint", "compile", "delattr", "eval", "exec", "getattr", "globals",
        "help", "input", "locals", "open", "setattr", "vars"
    }):
        raise ValueError("restricted name used")
    if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
        raise ValueError("private attributes are not allowed")
    if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
        raise ValueError("private definitions are not allowed")
    if isinstance(node, ast.Import):
        if any(alias.name.split(".")[0] not in safe_imports for alias in node.names):
            raise ValueError("import is not allowed")
    if isinstance(node, ast.ImportFrom):
        if node.level or node.module.split(".")[0] not in safe_imports:
            raise ValueError("import is not allowed")

safe_builtins = {name: getattr(builtins, name) for name in allowed_names}
real_import = builtins.__import__
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in safe_imports:
        raise ImportError("import is not allowed")
    return real_import(name, globals, locals, fromlist, level)
safe_builtins["__import__"] = safe_import
namespace = {"__builtins__": safe_builtins, "__name__": "submission"}
exec(compile(tree, "<submission>", "exec"), namespace, namespace)
function = namespace.get(entry_point)
if not callable(function):
    raise ValueError("required entry point is missing")

def equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal(actual[k], expected[k]) for k in expected)
    return actual == expected

passed = 0
for case in cases:
    actual = function(*case.get("args", []), **case.get("kwargs", {}))
    if not equal(actual, case["expected"]):
        raise AssertionError("case failed")
    passed += 1
print(json.dumps({"passed": passed, "total": len(cases)}))
'''


def load_dataset(path):
    items = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("kind") == "header":
                continue
            if item.get("id") in seen:
                raise ValueError(f"{path}:{line_number}: duplicate item id {item.get('id')!r}")
            seen.add(item.get("id"))
            if item.get("kind") == "code":
                if not item.get("entry_point") or not item.get("tests"):
                    raise ValueError(f"{path}:{line_number}: code item needs an entry point and tests")
            elif item.get("kind") == "math":
                if type(item.get("answer")) is not int:
                    raise ValueError(f"{path}:{line_number}: math answer must be an integer")
            else:
                raise ValueError(f"{path}:{line_number}: unsupported item kind {item.get('kind')!r}")
            if not item.get("source"):
                raise ValueError(f"{path}:{line_number}: source citation is missing")
            items.append(item)
    if not items:
        raise ValueError(f"dataset is empty: {path}")
    return items


def validate_candidate(source):
    if len(source.encode("utf-8")) > 100_000:
        raise ValueError("submission exceeds 100 KB")
    tree = ast.parse(source, filename="<submission>", mode="exec")
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [alias.name.split(".")[0] for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module.split(".")[0]]
            )
            if isinstance(node, ast.ImportFrom) and node.level:
                raise ValueError("relative imports are not allowed")
            if any(module not in SAFE_IMPORTS for module in modules):
                raise ValueError("import is not allowed")
        elif isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                raise ValueError("private top-level definitions are not allowed")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is not None:
                ast.literal_eval(node.value)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        else:
            raise ValueError("only imports, definitions, and literal constants are allowed at module scope")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (
            node.id.startswith("__") or node.id in FORBIDDEN_NAMES
        ):
            raise ValueError("restricted name used")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private attributes are not allowed")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            raise ValueError("private definitions are not allowed")
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] not in SAFE_IMPORTS for alias in node.names
        ):
            raise ValueError("import is not allowed")
        if isinstance(node, ast.ImportFrom) and (
            node.level or node.module.split(".")[0] not in SAFE_IMPORTS
        ):
            raise ValueError("import is not allowed")
    return tree


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()


def run_code_tests(item, response, timeout_s):
    code = extract_code(response)
    try:
        validate_candidate(code)
    except (SyntaxError, ValueError) as exc:
        return False, {"passed": 0, "total": len(item["tests"]), "failure": str(exc)}

    with tempfile.TemporaryDirectory(prefix="branch-q-") as temp_name:
        temp = Path(temp_name)
        source_path = temp / "candidate.py.txt"
        tests_path = temp / "tests.json"
        runner_path = temp / "runner.py"
        source_path.write_text(code, encoding="utf-8")
        tests_path.write_text(json.dumps(item["tests"]), encoding="utf-8")
        runner_path.write_text(TEST_RUNNER, encoding="utf-8")
        command = [
            sys.executable,
            "-I",
            "-S",
            str(runner_path),
            str(source_path),
            str(tests_path),
            item["entry_point"],
            ",".join(sorted(SAFE_IMPORTS)),
            ",".join(sorted(SAFE_BUILTINS)),
        ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=temp,
                env={
                    "PATH": os.environ.get("PATH", str(Path(sys.executable).parent)),
                    "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                    "WINDIR": os.environ.get("WINDIR", ""),
                    "TEMP": os.environ.get("TEMP", str(temp)),
                    "TMP": os.environ.get("TMP", str(temp)),
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, {
                "passed": 0,
                "total": len(item["tests"]),
                "failure": f"test subprocess exceeded {timeout_s}s",
                "check_wall_s": round(time.monotonic() - started, 3),
            }
        details = {
            "check_wall_s": round(time.monotonic() - started, 3),
            "stderr": completed.stderr[-1000:],
        }
        if completed.returncode != 0:
            details.update(
                passed=0,
                total=len(item["tests"]),
                failure="test assertion or runtime error",
            )
            return False, details
        try:
            summary = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            details.update(
                passed=0,
                total=len(item["tests"]),
                failure="test subprocess returned an invalid result",
            )
            return False, details
        details.update(summary)
        return summary.get("passed") == summary.get("total") == len(item["tests"]), details


def extract_integer(text):
    matches = re.findall(r"(?im)^\s*(?:ANSWER\s*:\s*|####\s*)(-?\d+)\s*[.!]?\s*$", text)
    return int(matches[-1]) if matches else None


def build_prompt(item):
    if item["kind"] == "code":
        return (
            f"{item['prompt']}\n\n"
            f"Implement the function `{item['entry_point']}`. Return only Python source "
            "code (one code block is acceptable), with no explanation. The offline checker "
            "uses the standard library and an allowlist of common algorithm modules."
        )
    return (
        f"{item['prompt']}\n\n"
        "Solve the problem and put the exact integer answer on the final line in this form: "
        "ANSWER: <integer>"
    )


def chat(server, model, prompt, max_tokens, timeout_s, extra=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    body.update(extra or {})  # config "eval_body": sampler / reasoning-budget overrides
    request = urllib.request.Request(
        server + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    pieces = []
    usage = {}
    errors = []
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if event.get("error"):
                errors.append(str(event["error"]))
            if event.get("usage"):
                usage.update(event["usage"])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    pieces.append(content)
    return {
        "text": "".join(pieces),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "generation_wall_s": round(time.monotonic() - started, 3),
        "error": "; ".join(errors) or None,
    }


def start_server(cfg):
    name = cfg["name"]
    log_path = HERE / "runs" / f"quality-{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    command = [cfg["exe"], *cfg["args"], "--host", "127.0.0.1", "--port", str(lab.PORT)]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        env=lab.envof(cfg),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    lab.set_owner(child=process.pid)
    deadline = started + cfg.get("health_timeout_s", 1800)
    try:
        while not lab.health_ok():
            if process.poll() is not None:
                raise RuntimeError(f"server exited before health; see {log_path}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"server did not become healthy within {deadline - started:.0f}s")
            time.sleep(1)
        with urllib.request.urlopen(f"http://127.0.0.1:{lab.PORT}/v1/models", timeout=10) as response:
            models = json.loads(response.read() or b"{}").get("data", [])
        if not models:
            raise RuntimeError("server healthy but /v1/models returned no model")
        return process, log_file, round(time.monotonic() - started, 1), models[0].get("id", "default")
    except BaseException:
        stop_server(process)
        log_file.close()
        raise


def stop_server(process):
    if process.poll() is not None:
        return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    except OSError:
        pass
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        killed = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if killed.returncode != 0 and process.poll() is None:
            raise RuntimeError(f"could not stop owned llama-server pid {process.pid}: {killed.stderr}")
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"owned llama-server pid {process.pid} did not exit after taskkill") from exc


def append_result(record):
    output = HERE / "quality.jsonl"
    with output.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_resume(path, cfg, dataset_path):
    if not path.exists():
        raise FileNotFoundError(f"resume file not found: {path}")
    expected_config = cfg["name"]
    expected_dataset = dataset_path.relative_to(HERE).as_posix()
    records = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("name") != expected_config:
                continue
            if record.get("config") not in (expected_config, str(Path(expected_config).as_posix())):
                pass
            if record.get("dataset") == expected_dataset:
                records.append(record)
    if not records:
        raise ValueError(
            f"no completed quality record for config {expected_config} and dataset {expected_dataset}"
        )
    record = records[-1]
    completed = {}
    for item in record.get("items", []):
        if item.get("id") and item.get("error") is None:
            completed[item["id"]] = item
    return record, completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="server config JSON, for example configs/best-r4.json")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--request-timeout-s", type=int, default=7200)
    parser.add_argument("--test-timeout-s", type=float, default=5.0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most this many unfinished items",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="quality.jsonl",
        default=None,
        metavar="QUALITY_JSONL",
        help="resume from the latest matching quality record (default: quality.jsonl)",
    )
    args = parser.parse_args(argv)
    if args.max_tokens < 1 or args.request_timeout_s < 1 or args.test_timeout_s <= 0:
        parser.error("token and timeout limits must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = HERE / config_path
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = HERE / dataset_path
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    items = load_dataset(dataset_path)
    resume_record = None
    completed_items = {}
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = HERE / resume_path
        resume_record, completed_items = load_resume(resume_path, cfg, dataset_path)
    unfinished_items = [
        item for item in items if item["id"] not in completed_items
    ]
    if args.limit is not None:
        unfinished_items = unfinished_items[: args.limit]
    cumulative_items = dict(completed_items)
    result = {
        "name": cfg["name"],
        "config": config_path.relative_to(HERE).as_posix(),
        "dataset": dataset_path.relative_to(HERE).as_posix(),
        "dataset_version": dataset_path.stem,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "thinking": True,
        "temperature": cfg.get("eval_body", {}).get("temperature", 0.0),
        "eval_body": cfg.get("eval_body"),
        "seed": 42,
        "max_tokens": args.max_tokens,
        "total": len(items),
        "processed": len(unfinished_items),
        "resumed": len(completed_items),
        "limit": args.limit,
        "resumed_from": (
            resume_record.get("started_at") if resume_record else None
        ),
        "ok": False,
        "items": [],
    }
    process = None
    log_file = None
    monitor = lab.Monitor()
    monitor_started = False
    service_errors = 0
    fatal_error = None
    try:
        with lab.Lock(f"quality:{cfg['name']}"):
            monitor.start()
            monitor_started = True
            try:
                process, log_file, startup_s, model = start_server(cfg)
                result.update(startup_s=startup_s, model=model)
                base = f"http://127.0.0.1:{lab.PORT}"
                for index, item in enumerate(unfinished_items, start=1):
                    item_started = time.monotonic()
                    item_result = {
                        "id": item["id"],
                        "kind": item["kind"],
                        "correct": False,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "generation_wall_s": None,
                        "wall_s": None,
                    }
                    try:
                        completion = chat(
                            base,
                            model,
                            build_prompt(item),
                            args.max_tokens,
                            args.request_timeout_s,
                            cfg.get("eval_body"),
                        )
                        item_result.update(
                            prompt_tokens=completion["prompt_tokens"],
                            completion_tokens=completion["completion_tokens"],
                            generation_wall_s=completion["generation_wall_s"],
                        )
                        if completion["error"]:
                            raise RuntimeError(completion["error"])
                        if item["kind"] == "code":
                            item_result["correct"], item_result["checker"] = run_code_tests(
                                item, completion["text"], args.test_timeout_s
                            )
                        else:
                            answer = extract_integer(completion["text"])
                            item_result["answer"] = answer
                            item_result["correct"] = answer == item["answer"]
                    except Exception as exc:
                        service_errors += 1
                        item_result["error"] = repr(exc)
                    item_result["wall_s"] = round(time.monotonic() - item_started, 3)
                    cumulative_items[item["id"]] = item_result
                    print(
                        f"{index}/{len(unfinished_items)} {item['id']}: "
                        f"{'correct' if item_result['correct'] else 'incorrect'} "
                        f"tokens={item_result['completion_tokens']} "
                        f"wall_s={item_result['generation_wall_s']} "
                        f"{item_result.get('error', '')}",
                        flush=True,
                    )
            finally:
                if process is not None:
                    stop_server(process)
                    process = None
                if log_file is not None:
                    log_file.close()
                    log_file = None
    except Exception as exc:
        fatal_error = repr(exc)
    finally:
        shutdown_error = None
        if process is not None:
            try:
                stop_server(process)
            except Exception as exc:
                shutdown_error = repr(exc)
        if log_file is not None:
            log_file.close()
        if monitor_started:
            monitor.stop()
            result["vram_ded_gb"] = round(monitor.ded, 2)
            result["vram_shared_gb"] = round(monitor.sh, 2)
            result["other_cpu_pct"] = monitor.other_cpu()
        if fatal_error:
            result["error"] = fatal_error
        if shutdown_error:
            result["shutdown_error"] = shutdown_error
        result["items"] = [
            cumulative_items[item["id"]]
            for item in items
            if item["id"] in cumulative_items
        ]
        result["missing_ids"] = [
            item["id"] for item in items if item["id"] not in cumulative_items
        ]
        completion_tokens = [
            item["completion_tokens"]
            for item in result["items"]
            if isinstance(item.get("completion_tokens"), int)
        ]
        wall_times = [
            item["wall_s"]
            for item in result["items"]
            if isinstance(item.get("wall_s"), (int, float))
        ]
        generation_times = [
            item["generation_wall_s"]
            for item in result["items"]
            if isinstance(item.get("generation_wall_s"), (int, float))
        ]
        correct = sum(bool(item.get("correct")) for item in result["items"])
        result["correct"] = correct
        result["accuracy"] = correct / len(items)
        result["accuracy_by_kind"] = {
            kind: {
                "correct": sum(
                    item.get("kind") == kind and bool(item.get("correct"))
                    for item in result["items"]
                ),
                "total": sum(item["kind"] == kind for item in items),
            }
            for kind in ("code", "math")
        }
        for kind, metrics in result["accuracy_by_kind"].items():
            metrics["accuracy"] = (
                metrics["correct"] / metrics["total"] if metrics["total"] else None
            )
        result["mean_completion_tokens"] = (
            round(statistics.mean(completion_tokens), 2) if completion_tokens else None
        )
        result["median_completion_tokens"] = (
            statistics.median(completion_tokens) if completion_tokens else None
        )
        result["mean_generation_wall_s"] = (
            round(statistics.mean(generation_times), 3) if generation_times else None
        )
        result["median_generation_wall_s"] = (
            round(statistics.median(generation_times), 3) if generation_times else None
        )
        result["mean_wall_s_per_item"] = (
            round(statistics.mean(wall_times), 3) if wall_times else None
        )
        result["median_wall_s_per_item"] = (
            round(statistics.median(wall_times), 3) if wall_times else None
        )
        result["service_errors"] = service_errors
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        result["ok"] = (
            fatal_error is None
            and shutdown_error is None
            and len(result["items"]) == len(items)
            and service_errors == 0
        )
        append_result(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
