#!/usr/bin/env python
# -*- coding: ascii -*-
"""R0 throughput pilot -- measure latency, token counts, and scaling.

Usage
-----
# Single-call latency (no Isaac Sim):
    python benchmark_throughput.py --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-27B --roles controller monitor curator

# Concurrent-request scaling:
    python benchmark_throughput.py --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-27B --batch-sizes 1 2 4 8 16

# Full step measurement (requires Isaac Sim):
    python benchmark_throughput.py --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-27B --measure-step \
        --sim-config configs/Dingo_simulation.yaml

# Memory snapshot:
    python benchmark_throughput.py --memory-only

The script produces a JSONL file (default: benchmark_results.jsonl) that
feeds into docs/PILOT_THROUGHPUT.md.
"""

import argparse
import base64
import concurrent.futures
import io
import json
import os
import statistics
import sys
import time
from typing import Any

try:
    import openai
except ImportError:
    openai = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment,misc]


# ---- prompt fixtures -------------------------------------------------------
# Representative prompts for each role, sized to match real usage.

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
SIM_PROMPTS_DIR = os.path.join(PROMPTS_DIR, "prompts_dingo_simulation")


def _load_prompt(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


def _controller_system_prompt() -> str:
    """Build a representative controller system prompt with filled placeholders."""
    raw = _load_prompt(os.path.join(SIM_PROMPTS_DIR, "controller_system_prompt.txt"))
    tools = _load_prompt(os.path.join(SIM_PROMPTS_DIR, "tools.json"))
    return raw.format(
        robot_description="A four-wheeled differential-drive robot.",
        tools_definition=tools,
        environment_memory="No landmarks observed yet.",
        robot_position="Position: x=0.0, y=0.0, z=0.0",
        react_history="1. Reset position.\n",
        previous_reasoning="(none yet - this is the first step)",
        user_query="Navigate to the red fire extinguisher.",
    )


def _monitor_system_prompt() -> str:
    return _load_prompt(os.path.join(PROMPTS_DIR, "monitor_system_prompt.txt"))


def _curator_system_prompt() -> str:
    return _load_prompt(os.path.join(PROMPTS_DIR, "memory_curator.txt"))


def _monitor_user_prompt() -> str:
    return _load_prompt(
        os.path.join(PROMPTS_DIR, "controller_to_monitor_prompt.txt")
    ).strip() or "Describe what you see in the image."


def _curator_user_prompt() -> str:
    raw = _load_prompt(os.path.join(PROMPTS_DIR, "memory_update_prompt.txt"))
    return raw.format(
        current_step=1,
        registry_summary="No landmarks.",
        current_item="User: Navigate to the fire extinguisher.\n"
        "Visual Query: What do you see?\n"
        "Monitor Responses: I see a corridor with a red object ahead.\n"
        "Control Command: move_forward\n",
    )


def _controller_user_prompt() -> str:
    return _load_prompt(
        os.path.join(PROMPTS_DIR, "controller_to_response_prompt.txt")
    ).format(
        query_for_monitors="What do you see ahead?",
        monitor_responses="dingo_fw_camera: I see a long corridor with a red "
        "fire extinguisher at the far end.",
    )


ROLE_PROMPTS: dict[str, dict[str, str]] = {
    "controller": {
        "system": "_controller_system_prompt",
        "user": "_controller_user_prompt",
    },
    "monitor": {
        "system": "_monitor_system_prompt",
        "user": "_monitor_user_prompt",
    },
    "curator": {
        "system": "_curator_system_prompt",
        "user": "_curator_user_prompt",
    },
}


# ---- helpers ----------------------------------------------------------------


def _make_dummy_image(width: int = 1280, height: int = 720) -> str:
    """Create a small grey PNG encoded as a base64 data-URI."""
    if Image is None:
        return ""
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _call_chat(
    client: "openai.OpenAI",
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_uri: str = "",
    max_tokens: int = 8192,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Send a single chat-completion request and return timing + token data."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    if image_uri:
        user_content.insert(
            0,
            {"type": "image_url", "image_url": {"url": image_uri}},
        )
    messages.append({"role": "user", "content": user_content})

    t0 = time.monotonic()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=max_tokens,
        temperature=temperature,
    )
    elapsed = time.monotonic() - t0

    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0

    return {
        "elapsed_s": round(elapsed, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "tokens_per_second": (
            round(completion_tokens / elapsed, 1) if elapsed > 0 else 0.0
        ),
        "finish_reason": response.choices[0].finish_reason if response.choices else None,
    }


def _gpu_memory_snapshot() -> list[dict[str, Any]]:
    """Return per-GPU memory info via nvidia-smi (no torch dependency)."""
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,"
                "utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_MiB": int(parts[2]),
                    "memory_used_MiB": int(parts[3]),
                    "memory_free_MiB": int(parts[4]),
                    "gpu_util_pct": int(parts[5]),
                    "temperature_C": int(parts[6]),
                }
            )
    return gpus


# ---- benchmark routines ----------------------------------------------------


def benchmark_single_role(
    client: "openai.OpenAI",
    model: str,
    role: str,
    n_repeats: int = 5,
    use_image: bool = False,
) -> dict[str, Any]:
    """Measure latency and token counts for one role over n_repeats calls."""
    # resolve prompts
    system_fn = globals()[ROLE_PROMPTS[role]["system"]]
    user_fn = globals()[ROLE_PROMPTS[role]["user"]]
    system_prompt = system_fn()
    user_prompt = user_fn()

    image_uri = ""
    if use_image and role == "monitor":
        image_uri = _make_dummy_image()

    results = []
    for i in range(n_repeats):
        r = _call_chat(
            client, model, system_prompt, user_prompt, image_uri=image_uri
        )
        r["repeat"] = i
        results.append(r)
        print(
            f"  {role} call {i+1}/{n_repeats}: "
            f"{r['elapsed_s']:.2f}s, "
            f"{r['completion_tokens']} completion tokens, "
            f"{r['tokens_per_second']:.0f} tok/s",
            flush=True,
        )

    elapsed_vals = [r["elapsed_s"] for r in results]
    comp_vals = [r["completion_tokens"] for r in results]
    tps_vals = [r["tokens_per_second"] for r in results]

    return {
        "role": role,
        "n_repeats": n_repeats,
        "use_image": use_image,
        "latency_mean_s": round(statistics.mean(elapsed_vals), 3),
        "latency_std_s": round(statistics.stdev(elapsed_vals), 3) if len(elapsed_vals) > 1 else 0.0,
        "latency_median_s": round(statistics.median(elapsed_vals), 3),
        "completion_tokens_mean": round(statistics.mean(comp_vals), 1),
        "tokens_per_second_mean": round(statistics.mean(tps_vals), 1),
        "prompt_tokens": results[0]["prompt_tokens"],
        "raw": results,
    }


def benchmark_concurrent(
    client: "openai.OpenAI",
    model: str,
    role: str,
    batch_sizes: list[int],
    n_repeats: int = 3,
) -> list[dict[str, Any]]:
    """Measure throughput scaling with concurrent requests."""
    system_fn = globals()[ROLE_PROMPTS[role]["system"]]
    user_fn = globals()[ROLE_PROMPTS[role]["user"]]
    system_prompt = system_fn()
    user_prompt = user_fn()

    results = []
    for bs in batch_sizes:
        batch_results = []
        for rep in range(n_repeats):
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
                futures = [
                    pool.submit(
                        _call_chat, client, model, system_prompt, user_prompt
                    )
                    for _ in range(bs)
                ]
                call_results = [f.result() for f in futures]
            wall_time = time.monotonic() - t0

            total_completion = sum(r["completion_tokens"] for r in call_results)
            batch_results.append(
                {
                    "batch_size": bs,
                    "repeat": rep,
                    "wall_time_s": round(wall_time, 3),
                    "total_completion_tokens": total_completion,
                    "aggregate_tokens_per_second": round(
                        total_completion / wall_time, 1
                    )
                    if wall_time > 0
                    else 0.0,
                    "per_request_latency_mean_s": round(
                        statistics.mean(r["elapsed_s"] for r in call_results), 3
                    ),
                }
            )
            print(
                f"  batch={bs}, rep={rep+1}/{n_repeats}: "
                f"wall={wall_time:.2f}s, "
                f"{total_completion} tokens, "
                f"{batch_results[-1]['aggregate_tokens_per_second']:.0f} agg tok/s",
                flush=True,
            )

        wall_times = [r["wall_time_s"] for r in batch_results]
        agg_tps = [r["aggregate_tokens_per_second"] for r in batch_results]
        results.append(
            {
                "batch_size": bs,
                "role": role,
                "n_repeats": n_repeats,
                "wall_time_mean_s": round(statistics.mean(wall_times), 3),
                "aggregate_tps_mean": round(statistics.mean(agg_tps), 1),
                "raw": batch_results,
            }
        )
    return results


def benchmark_full_step(
    client: "openai.OpenAI",
    model: str,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Measure a full Controller+Monitor+Curator step (no sim)."""
    results = []
    for rep in range(n_repeats):
        timings: dict[str, float] = {}

        # 1. Controller generates visual query
        t0 = time.monotonic()
        ctrl_sys = _controller_system_prompt()
        ctrl_q = _call_chat(
            client,
            model,
            ctrl_sys,
            "Based on your task, generate a visual query for the monitors.",
        )
        timings["controller_query_s"] = time.monotonic() - t0

        # 2. Monitor describes the scene
        t0 = time.monotonic()
        mon_r = _call_chat(
            client,
            model,
            _monitor_system_prompt(),
            _monitor_user_prompt(),
        )
        timings["monitor_s"] = time.monotonic() - t0

        # 3. Controller reasons and picks action
        t0 = time.monotonic()
        ctrl_r = _call_chat(
            client,
            model,
            ctrl_sys,
            _controller_user_prompt(),
        )
        timings["controller_action_s"] = time.monotonic() - t0

        # 4. Curator updates memory
        t0 = time.monotonic()
        cur_r = _call_chat(
            client,
            model,
            _curator_system_prompt(),
            _curator_user_prompt(),
        )
        timings["curator_s"] = time.monotonic() - t0

        timings["step_total_s"] = sum(timings.values())

        total_tokens = sum(
            r["total_tokens"] for r in [ctrl_q, mon_r, ctrl_r, cur_r]
        )
        total_completion = sum(
            r["completion_tokens"] for r in [ctrl_q, mon_r, ctrl_r, cur_r]
        )

        entry = {
            "repeat": rep,
            "timings": timings,
            "total_tokens": total_tokens,
            "total_completion_tokens": total_completion,
        }
        results.append(entry)
        print(
            f"  step rep {rep+1}/{n_repeats}: "
            f"total={timings['step_total_s']:.2f}s, "
            f"{total_completion} completion tokens",
            flush=True,
        )

    step_totals = [r["timings"]["step_total_s"] for r in results]
    return {
        "n_repeats": n_repeats,
        "step_time_mean_s": round(statistics.mean(step_totals), 3),
        "step_time_std_s": round(statistics.stdev(step_totals), 3) if len(step_totals) > 1 else 0.0,
        "raw": results,
    }


# ---- main -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R0 throughput pilot for RACAS on DGX Spark"
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="API key (default: $OPENAI_API_KEY or 'EMPTY' for local servers)",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-27B",
        help="Model name as served by the backend (default: %(default)s)",
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=["controller", "monitor", "curator"],
        default=["controller", "monitor", "curator"],
        help="Which roles to benchmark (default: all)",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=5,
        help="Repeats per measurement (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Concurrent batch sizes to test (e.g. 1 2 4 8 16)",
    )
    parser.add_argument(
        "--measure-step",
        action="store_true",
        help="Measure a full Controller+Monitor+Curator step",
    )
    parser.add_argument(
        "--memory-only",
        action="store_true",
        help="Only report GPU memory snapshot (no API calls)",
    )
    parser.add_argument(
        "--use-image",
        action="store_true",
        help="Include a dummy image in monitor calls",
    )
    parser.add_argument(
        "--output",
        default="benchmark_results.jsonl",
        help="Output JSONL file (default: %(default)s)",
    )
    args = parser.parse_args()

    out_path = args.output

    def _write(record: dict[str, Any]) -> None:
        with open(out_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # GPU memory snapshot (always)
    print("=== GPU memory snapshot ===", flush=True)
    gpus = _gpu_memory_snapshot()
    if gpus:
        for g in gpus:
            print(
                f"  GPU {g['index']} ({g['name']}): "
                f"{g['memory_used_MiB']}/{g['memory_total_MiB']} MiB used, "
                f"{g['gpu_util_pct']}% util, {g['temperature_C']}C",
                flush=True,
            )
    else:
        print("  (nvidia-smi not available)", flush=True)
    _write({"type": "gpu_memory", "gpus": gpus, "timestamp": time.time()})

    if args.memory_only:
        print(f"Results written to {out_path}")
        return

    if openai is None:
        print("ERROR: openai package not installed", file=sys.stderr)
        sys.exit(1)

    client = openai.OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=300.0,
        max_retries=2,
    )

    # per-role single-call benchmark
    print(f"\n=== Single-call latency (model={args.model}) ===", flush=True)
    for role in args.roles:
        print(f"\n--- {role} ---", flush=True)
        result = benchmark_single_role(
            client,
            args.model,
            role,
            n_repeats=args.n_repeats,
            use_image=args.use_image and role == "monitor",
        )
        _write({"type": "single_role", "model": args.model, **result})

    # concurrent scaling
    if args.batch_sizes:
        print(f"\n=== Concurrent scaling (batch sizes: {args.batch_sizes}) ===", flush=True)
        for role in args.roles:
            print(f"\n--- {role} ---", flush=True)
            scaling = benchmark_concurrent(
                client,
                args.model,
                role,
                batch_sizes=args.batch_sizes,
                n_repeats=args.n_repeats,
            )
            for entry in scaling:
                _write({"type": "concurrent_scaling", "model": args.model, **entry})

    # full step measurement
    if args.measure_step:
        print("\n=== Full step (no sim) ===", flush=True)
        step_result = benchmark_full_step(
            client, args.model, n_repeats=args.n_repeats
        )
        _write({"type": "full_step", "model": args.model, **step_result})

    # final GPU snapshot
    gpus_after = _gpu_memory_snapshot()
    _write({"type": "gpu_memory_after", "gpus": gpus_after, "timestamp": time.time()})

    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
