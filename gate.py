#!/usr/bin/env python3
"""Qualification gate for a llama.cpp server config.

Usage:
  python gate.py configs/qwen4-base-server.json
  python gate.py configs/candidate.json --compare qwen4-base-server

Runs under lab.py's GPU lock and appends one JSON line to gates.jsonl.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lab
import vendor_bench


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def tokenish(text):
    return re.findall(r"\S+", text)


def first_differing_token(left, right):
    left_tokens = tokenish(left)
    right_tokens = tokenish(right)
    limit = min(len(left_tokens), len(right_tokens))
    for index in range(limit):
        if left_tokens[index] != right_tokens[index]:
            return {"position": index, "left": left_tokens[index], "right": right_tokens[index]}
    if len(left_tokens) != len(right_tokens):
        return {
            "position": limit,
            "left": left_tokens[limit] if limit < len(left_tokens) else None,
            "right": right_tokens[limit] if limit < len(right_tokens) else None,
        }
    return None


def greedy_chat(server, prompt, timeout=7200):
    body = {
        "model": server.cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    extra = dict(server.cfg.get("extra_body", {}))
    extra_seed = extra.pop("seed", None)
    if extra_seed is not None:
        body["seed"] = extra_seed
    body.update(extra)
    body["temperature"] = 0.0
    body["seed"] = 42
    body["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        server.base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    text = []
    usage = {}
    stream_error = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                stream_error = event["error"]
                continue
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("content") or "") + (
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    text.append(piece)
    t_end = time.monotonic()
    if t_first is None:
        t_first = t_end
    completion_tokens = usage.get("completion_tokens")
    decode = None
    if completion_tokens and completion_tokens > 1 and t_end > t_first:
        decode = (completion_tokens - 1) / (t_end - t_first)
    return {
        "text": "".join(text),
        "ttft": t_first - t0,
        "decode": decode,
        "completion_tokens": completion_tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "wall": t_end - t0,
        "error": stream_error,
    }


def stop_server(process):
    if process.poll() is None:
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(60)
        except Exception:
            pass
    if process.poll() is None:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            timeout=30,
        )
        try:
            process.wait(30)
        except Exception:
            pass


def start_server(cfg):
    args = [cfg["exe"], *cfg["args"], "--host", "127.0.0.1", "--port", str(lab.PORT)]
    log_path = HERE / "runs" / f"gate-{cfg['name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    t0 = time.monotonic()
    process = subprocess.Popen(
        args,
        env=lab.envof(cfg),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    lab.set_owner(child=process.pid)

    deadline = t0 + cfg.get("health_timeout_s", 1800)
    try:
        while not lab.health_ok():
            if process.poll() is not None:
                raise RuntimeError(
                    f"server exited before health (see runs/gate-{cfg['name']}.log)"
                )
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"server did not become healthy within {deadline - t0:.0f}s"
                )
            time.sleep(1)
        startup = time.monotonic() - t0
        with urllib.request.urlopen(
            f"http://127.0.0.1:{lab.PORT}/v1/models", timeout=10
        ) as response:
            models = json.loads(response.read() or b"{}")
        if not models.get("data"):
            raise RuntimeError("server healthy but /v1/models returned no model")
        return process, log_file, startup
    except Exception:
        stop_server(process)
        log_file.close()
        raise


def run_greedy(server):
    results = []
    for index, prompt in enumerate(vendor_bench.PROMPTS, start=1):
        result = greedy_chat(server, prompt)
        results.append(
            {
                "index": index,
                "prompt": prompt,
                "text": result["text"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "ttft_s": round(result["ttft"], 6),
                "decode_tok_s": round(result["decode"], 2) if result["decode"] else None,
                "error": result.get("error"),
            }
        )
        log(f"greedy {index}/6 complete, {result['completion_tokens']} output tokens")
    return results


def run_needles(server, nominal_tokens, seed):
    # vendor_bench.document() sizes the filler by words/1.6, while this model
    # uses close to 1.52 characters/bytes per word in prompt_tokens. Calibrate
    # the nominal call so the server reports approximately the requested size.
    document_nominal = round(nominal_tokens / 0.6575)
    prompt, codes = vendor_bench.document(
        document_nominal, seed=seed, needles=3
    )
    result = greedy_chat(server, prompt)
    found = sum(code in result["text"] for code in codes)
    prefill = None
    if result["prompt_tokens"] and result["ttft"]:
        prefill = result["prompt_tokens"] / result["ttft"]
    return {
        "nominal_prompt_tokens": nominal_tokens,
        "prompt_tokens": result["prompt_tokens"],
        "needles": len(codes),
        "found": found,
        "needle_codes": codes,
        "answer": result["text"],
        "prefill_tok_s": round(prefill, 2) if prefill else None,
        "decode_tok_s": round(result["decode"], 2) if result["decode"] else None,
        "ttft_s": round(result["ttft"], 3),
        "error": result.get("error"),
    }


def compare_greedy(name, current, other_name):
    reference_path = HERE / "runs" / f"gate-{other_name}-greedy.json"
    if not reference_path.exists():
        return {
            "other_name": other_name,
            "ok": False,
            "error": f"reference missing: runs/gate-{other_name}-greedy.json",
            "identical": 0,
            "total": len(current),
        }
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_results = reference.get("prompts", [])
    if len(reference_results) != len(current):
        return {
            "other_name": other_name,
            "ok": False,
            "error": "reference prompt count differs",
            "identical": 0,
            "total": len(current),
        }
    differences = []
    identical = 0
    for current_row, reference_row in zip(current, reference_results):
        left = reference_row["text"]
        right = current_row["text"]
        if left == right:
            identical += 1
        else:
            differences.append(
                {
                    "index": current_row["index"],
                    "first_differing_token": first_differing_token(left, right),
                }
            )
    return {
        "other_name": other_name,
        "ok": identical == len(current),
        "identical": identical,
        "total": len(current),
        "differences": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--compare")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = HERE / config_path
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    name = cfg["name"]

    gate_result = {
        "name": name,
        "config": str(config_path.relative_to(HERE)).replace("\\", "/"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "temperature": 0.0,
        "seed": 42,
        "thinking_off": True,
        "max_tokens": 256,
        "ok": False,
    }
    process = None
    log_file = None
    monitor = lab.Monitor() if hasattr(lab, "Monitor") else None
    try:
        with lab.Lock(f"gate:{name}"):
            if monitor:
                monitor.start()
            process, log_file, startup = start_server(cfg)
            gate_result["startup_s"] = round(startup, 1)
            srv_cfg = dict(cfg)
            srv_cfg["model"] = "default"
            srv_cfg["base_url"] = f"http://127.0.0.1:{lab.PORT}"
            srv_cfg["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
                "seed": 42,
            }
            server = vendor_bench.Server(srv_cfg)

            greedy = run_greedy(server)
            greedy_path = HERE / "runs" / f"gate-{name}-greedy.json"
            greedy_path.parent.mkdir(parents=True, exist_ok=True)
            greedy_payload = {
                "name": name,
                "temperature": 0.0,
                "seed": 42,
                "thinking_off": True,
                "max_tokens": 256,
                "prompts": greedy,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            greedy_path.write_text(
                json.dumps(greedy_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            log(f"saved greedy reference: runs/gate-{name}-greedy.json")
            gate_result["greedy"] = greedy_payload

            if args.compare:
                gate_result["greedy_compare"] = compare_greedy(
                    name, greedy, args.compare
                )

            gate_result["long_context"] = [
                run_needles(server, 64000, 64000),
                run_needles(server, 120000, 120000),
            ]
            gate_result["ok"] = all(
                needle["found"] == needle["needles"]
                for needle in gate_result["long_context"]
            )
    except Exception as exc:
        gate_result["error"] = repr(exc)
        gate_result["ok"] = False
    finally:
        if process is not None:
            stop_server(process)
        if log_file is not None:
            log_file.close()
        if monitor:
            monitor.stop()
            gate_result["vram_ded_gb"] = round(monitor.ded, 2)
            gate_result["vram_shared_gb"] = round(monitor.sh, 2)
            gate_result["other_cpu_pct"] = monitor.other_cpu()

        gates_path = HERE / "gates.jsonl"
        with gates_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(gate_result, ensure_ascii=False) + "\n")
        print(json.dumps(gate_result, ensure_ascii=True, indent=2))

    return 0 if gate_result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
