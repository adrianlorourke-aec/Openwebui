#!/usr/bin/env python3
"""
Triple LLM benchmark: vLLM speculative decoding vs Ollama baseline
Designed for RTX 5080 (16GB VRAM, Blackwell / FP8 native)

Usage:
  python llm_bench.py                          # vLLM x2 + gpt-oss:20b
  python llm_bench.py --baseline qwen3.5:27b   # swap baseline model
  python llm_bench.py --skip-vllm              # Ollama only
  python llm_bench.py --skip-ollama            # vLLM only
  python llm_bench.py --prompts 10             # more prompts per run

Requirements:
  pip install requests vllm
  ollama serve  (running in background for baseline)
  HF_TOKEN env var set for gated models (Llama)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

# ── Prompts ───────────────────────────────────────────────────────────────────

DEFAULT_PROMPTS = [
    "Explain quantum entanglement in simple terms.",
    "Write a Python function that finds all primes up to N using the Sieve of Eratosthenes.",
    "What are the key differences between TCP and UDP?",
    "Summarize the main causes of World War I in three paragraphs.",
    "Explain how attention mechanisms work in transformer models.",
    "Write a SQL query to find the top 5 customers by total spend, with ties broken by name.",
    "What is the difference between a mutex and a semaphore?",
    "Describe how gradient descent works and why learning rate matters.",
    "Write a regex to validate an email address and explain each part.",
    "What are the SOLID principles in software design?",
]

MAX_TOKENS = 256
WARMUP_PROMPTS = 1
VLLM_PORT = 8000
OLLAMA_PORT = 11434
VLLM_STARTUP_TIMEOUT = 240  # seconds

# ── Configs ───────────────────────────────────────────────────────────────────

VLLM_CONFIGS = [
    {
        "id": "vllm_qwen",
        "name": "vLLM  Qwen2.5-7B (FP8) + Qwen2.5-0.5B spec",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "num_speculative_tokens": 5,
        "dtype": "fp8",
    },
    {
        "id": "vllm_llama",
        "name": "vLLM  Llama-3.1-8B (FP8) + Llama-3.2-1B spec",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "draft_model": "meta-llama/Llama-3.2-1B-Instruct",
        "num_speculative_tokens": 5,
        "dtype": "fp8",
    },
]

# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class RunResult:
    prompt_index: int
    ttft_ms: float
    total_ms: float
    output_tokens: int
    tokens_per_sec: float
    vram_gb: float


@dataclass
class BenchResult:
    config_id: str
    name: str
    runs: list = field(default_factory=list)

    def median_tps(self) -> float:
        return statistics.median(r.tokens_per_sec for r in self.runs)

    def median_ttft(self) -> float:
        return statistics.median(r.ttft_ms for r in self.runs)

    def peak_vram(self) -> float:
        return max((r.vram_gb for r in self.runs), default=0.0)

# ── VRAM ──────────────────────────────────────────────────────────────────────

def get_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().split("\n")[0]
        return float(out) / 1024
    except Exception:
        return 0.0

# ── vLLM server ───────────────────────────────────────────────────────────────

def start_vllm(cfg: dict) -> subprocess.Popen:
    env = os.environ.copy()
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", cfg["model"],
        "--speculative-model", cfg["draft_model"],
        "--num-speculative-tokens", str(cfg["num_speculative_tokens"]),
        "--dtype", cfg["dtype"],
        "--port", str(VLLM_PORT),
        "--gpu-memory-utilization", "0.90",
        "--max-model-len", "4096",
        "--trust-remote-code",
    ]
    print(f"    Launching vLLM ({cfg['model']})...")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + VLLM_STARTUP_TIMEOUT
    while time.time() < deadline:
        time.sleep(3)
        try:
            r = requests.get(f"http://localhost:{VLLM_PORT}/health", timeout=2)
            if r.status_code == 200:
                print("    vLLM ready.\n")
                return proc
        except requests.exceptions.ConnectionError:
            pass
        if proc.poll() is not None:
            err = proc.stderr.read().decode()[-2000:]
            raise RuntimeError(f"vLLM exited early.\n{err}")
    raise RuntimeError("vLLM did not start within timeout.")


def stop_vllm(proc: subprocess.Popen):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(3)


def run_vllm_prompt(prompt: str, model: str) -> RunResult:
    """Uses streaming so TTFT is the real first-token latency."""
    url = f"http://localhost:{VLLM_PORT}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "stream": True,
    }
    vram_before = get_vram_gb()
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    output_tokens = 0

    with requests.post(url, json=payload, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw or raw == b"data: [DONE]":
                continue
            line = raw.decode().removeprefix("data: ")
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            if delta:
                output_tokens += 1

    total_ms = (time.perf_counter() - t0) * 1000
    tps = output_tokens / max(total_ms / 1000, 1e-6)
    return RunResult(
        prompt_index=0,
        ttft_ms=ttft_ms or total_ms,
        total_ms=total_ms,
        output_tokens=output_tokens,
        tokens_per_sec=tps,
        vram_gb=max(get_vram_gb(), vram_before),
    )

# ── Ollama backend ────────────────────────────────────────────────────────────

def check_ollama() -> bool:
    try:
        return requests.get(
            f"http://localhost:{OLLAMA_PORT}/api/tags", timeout=3
        ).status_code == 200
    except Exception:
        return False


def pull_ollama_model(model: str):
    print(f"    Pulling {model} (skips if cached)...")
    subprocess.run(["ollama", "pull", model], check=True)


def run_ollama_prompt(prompt: str, model: str) -> RunResult:
    url = f"http://localhost:{OLLAMA_PORT}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "options": {"num_predict": MAX_TOKENS},
        "stream": True,
    }
    vram_before = get_vram_gb()
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    output_tokens = 0

    with requests.post(url, json=payload, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw:
                continue
            data = json.loads(raw)
            if data.get("response") and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            if data.get("done"):
                output_tokens = data.get("eval_count", output_tokens)
                break
            output_tokens += 1

    total_ms = (time.perf_counter() - t0) * 1000
    tps = output_tokens / max(total_ms / 1000, 1e-6)
    return RunResult(
        prompt_index=0,
        ttft_ms=ttft_ms or total_ms,
        total_ms=total_ms,
        output_tokens=output_tokens,
        tokens_per_sec=tps,
        vram_gb=max(get_vram_gb(), vram_before),
    )

# ── Runners ───────────────────────────────────────────────────────────────────

def bench_vllm(cfg: dict, prompts: list[str]) -> BenchResult:
    result = BenchResult(cfg["id"], cfg["name"])
    proc = start_vllm(cfg)
    try:
        print(f"    Warmup...", end=" ", flush=True)
        run_vllm_prompt(prompts[0], cfg["model"])
        print("done")
        for i, prompt in enumerate(prompts):
            print(f"    [{i+1}/{len(prompts)}]", end=" ", flush=True)
            run = run_vllm_prompt(prompt, cfg["model"])
            run.prompt_index = i
            result.runs.append(run)
            print(f"{run.tokens_per_sec:6.1f} tok/s  TTFT {run.ttft_ms:5.0f}ms  VRAM {run.vram_gb:.1f}GB")
    finally:
        stop_vllm(proc)
    return result


def bench_ollama(model: str, prompts: list[str]) -> BenchResult:
    if not check_ollama():
        raise RuntimeError("Ollama not running — start it with: ollama serve")
    pull_ollama_model(model)
    result = BenchResult("ollama_baseline", f"Ollama {model} (baseline)")
    print(f"    Warmup...", end=" ", flush=True)
    run_ollama_prompt(prompts[0], model)
    print("done")
    for i, prompt in enumerate(prompts):
        print(f"    [{i+1}/{len(prompts)}]", end=" ", flush=True)
        run = run_ollama_prompt(prompt, model)
        run.prompt_index = i
        result.runs.append(run)
        print(f"{run.tokens_per_sec:6.1f} tok/s  TTFT {run.ttft_ms:5.0f}ms  VRAM {run.vram_gb:.1f}GB")
    return result

# ── Output ────────────────────────────────────────────────────────────────────

def print_table(results: list[BenchResult]):
    w = 50
    sep = "─" * (w + 42)
    print(f"\n{sep}")
    print(f"  {'Configuration':<{w}} {'tok/s':>8}  {'TTFT ms':>8}  {'VRAM GB':>8}  {'vs #1':>7}")
    print(sep)

    baseline_tps = results[0].median_tps() if results else 1.0
    for i, r in enumerate(results):
        tps = r.median_tps()
        ttft = r.median_ttft()
        vram = r.peak_vram()
        speedup = f"{tps / baseline_tps:.2f}x" if i > 0 else "  —"
        print(f"  {r.name:<{w}} {tps:>8.1f}  {ttft:>8.0f}  {vram:>8.1f}  {speedup:>7}")
    print(sep)

    out_path = "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(
            [
                {
                    "config": r.name,
                    "median_tokens_per_sec": round(r.median_tps(), 2),
                    "median_ttft_ms": round(r.median_ttft(), 1),
                    "peak_vram_gb": round(r.peak_vram(), 2),
                    "runs": [
                        {
                            "prompt_index": run.prompt_index,
                            "ttft_ms": round(run.ttft_ms, 1),
                            "total_ms": round(run.total_ms, 1),
                            "output_tokens": run.output_tokens,
                            "tokens_per_sec": round(run.tokens_per_sec, 2),
                            "vram_gb": round(run.vram_gb, 2),
                        }
                        for run in r.runs
                    ],
                }
                for r in results
            ],
            indent=2,
        )
    print(f"\n  Full results → {out_path}\n")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM speculative decoding vs Ollama on RTX 5080"
    )
    parser.add_argument(
        "--baseline",
        default="gpt-oss:20b",
        metavar="MODEL",
        help="Ollama model tag for the baseline (default: gpt-oss:20b). "
             "Use 'qwen3.5:27b-q4_K_M' to swap.",
    )
    parser.add_argument(
        "--prompts",
        type=int,
        default=5,
        metavar="N",
        help="Number of prompts per config (max 10, default 5)",
    )
    parser.add_argument("--skip-vllm", action="store_true", help="Skip vLLM runs")
    parser.add_argument("--skip-ollama", action="store_true", help="Skip Ollama run")
    args = parser.parse_args()

    n = min(max(args.prompts, 1), len(DEFAULT_PROMPTS))
    prompts = DEFAULT_PROMPTS[:n]
    results: list[BenchResult] = []

    print(f"\n{'='*60}")
    print(f"  RTX 5080 LLM Benchmark  |  {n} prompts  |  {MAX_TOKENS} max tokens")
    print(f"{'='*60}\n")

    if not args.skip_vllm:
        for cfg in VLLM_CONFIGS:
            print(f"[ {cfg['name']} ]")
            try:
                results.append(bench_vllm(cfg, prompts))
            except Exception as e:
                print(f"  ERROR: {e}")
            print()

    if not args.skip_ollama:
        print(f"[ Ollama baseline: {args.baseline} ]")
        try:
            results.append(bench_ollama(args.baseline, prompts))
        except Exception as e:
            print(f"  ERROR: {e}")
        print()

    if results:
        print_table(results)
    else:
        print("No results collected.")


if __name__ == "__main__":
    main()
