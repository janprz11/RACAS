#!/usr/bin/env python
# -*- coding: ascii -*-
"""R0 throughput pilot -- measure latency, token counts, and scaling.

Usage
-----
# Single-call latency (HF backend, default):
    python benchmark_throughput.py --roles controller monitor curator

# Single-call latency (OpenAI-compatible API):
    python benchmark_throughput.py --backend openai --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3.6-27B --roles controller monitor curator

# Concurrent-request scaling (openai backend only):
    python benchmark_throughput.py --backend openai --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3.6-27B --batch-sizes 1 2 4 8 16

# Full step measurement:
    python benchmark_throughput.py --measure-step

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

# Representative max_new_tokens per role (matches real pipeline usage).
# Without a cap the model can ramble to 8192 tokens which is unrealistic.
ROLE_MAX_TOKENS: dict[str, int] = {
    "controller": 512,   # <think> + <result> block
    "monitor": 256,      # short scene description
    "curator": 256,      # JSON registry delta
}


# ---- helpers ----------------------------------------------------------------


def _make_dummy_image(width: int = 1280, height: int = 720) -> "Image.Image | str":
    """Create a small grey image.

    Returns a PIL Image for the HF backend or a base64 data-URI string for
    the OpenAI backend, depending on the caller's needs.
    """
    if Image is None:
        return ""
    return Image.new("RGB", (width, height), color=(128, 128, 128))


def _image_to_data_uri(img: "Image.Image") -> str:
    """Encode a PIL Image as a base64 data-URI string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---- OpenAI backend --------------------------------------------------------


def _call_openai(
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


# ---- HF Transformers backend -----------------------------------------------


def _call_hf(
    pipeline: Any,
    system_prompt: str,
    user_prompt: str,
    image: "Image.Image | None" = None,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Call the HF Transformers backbone directly and return timing + token data."""
    # Reset with the system prompt and no history accumulation
    pipeline.reset(system_prompt=system_prompt, use_history=False)

    # Build the message payload manually and call _send_payload for token counts
    from copy import copy
    payload = list(pipeline._history)
    user_content: list[dict[str, Any]] = []
    if image is not None:
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": user_prompt})
    payload.append({"role": "user", "content": user_content})

    t0 = time.monotonic()
    with pipeline._lock:
        result = pipeline._send_payload(
            payload,
            max_new_tokens=max_tokens,
            prefill=True,
            return_token_counts=True,
        )
    elapsed = time.monotonic() - t0

    decoded, prompt_tokens, completion_tokens = result

    return {
        "elapsed_s": round(elapsed, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "tokens_per_second": (
            round(completion_tokens / elapsed, 1) if elapsed > 0 else 0.0
        ),
        "finish_reason": "stop",
    }


# ---- GPU / memory snapshot --------------------------------------------------


def _gpu_memory_snapshot() -> dict[str, Any]:
    """Return memory info, with fallbacks for unified-memory systems.

    On the DGX Spark (GB10, unified memory), nvidia-smi reports [N/A] for
    memory fields.  We fall back to torch.cuda and /proc/meminfo.
    """
    import subprocess

    result: dict[str, Any] = {"nvidia_smi": [], "torch_cuda": None, "system": None}

    # 1. nvidia-smi (may report [N/A] on unified memory)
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
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                def _safe_int(s: str) -> int | None:
                    try:
                        return int(s)
                    except (ValueError, TypeError):
                        return None

                result["nvidia_smi"].append(
                    {
                        "index": _safe_int(parts[0]),
                        "name": parts[1],
                        "memory_total_MiB": _safe_int(parts[2]),
                        "memory_used_MiB": _safe_int(parts[3]),
                        "memory_free_MiB": _safe_int(parts[4]),
                        "gpu_util_pct": _safe_int(parts[5]),
                        "temperature_C": _safe_int(parts[6]),
                    }
                )
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    # 2. torch.cuda memory (works on unified memory systems)
    try:
        import torch
        if torch.cuda.is_available():
            result["torch_cuda"] = {
                "memory_allocated_MiB": round(
                    torch.cuda.memory_allocated() / (1024 * 1024), 1
                ),
                "memory_reserved_MiB": round(
                    torch.cuda.memory_reserved() / (1024 * 1024), 1
                ),
                "max_memory_allocated_MiB": round(
                    torch.cuda.max_memory_allocated() / (1024 * 1024), 1
                ),
                "max_memory_reserved_MiB": round(
                    torch.cuda.max_memory_reserved() / (1024 * 1024), 1
                ),
            }
    except ImportError:
        pass

    # 3. System memory via /proc/meminfo
    try:
        with open("/proc/meminfo") as f:
            meminfo = {}
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    meminfo[key] = int(parts[1])  # kB
            result["system"] = {
                "total_MiB": round(meminfo.get("MemTotal", 0) / 1024, 0),
                "available_MiB": round(meminfo.get("MemAvailable", 0) / 1024, 0),
                "used_MiB": round(
                    (meminfo.get("MemTotal", 0) - meminfo.get("MemAvailable", 0))
                    / 1024,
                    0,
                ),
            }
    except (FileNotFoundError, ValueError):
        pass

    return result


# ---- benchmark routines ----------------------------------------------------


def benchmark_single_role(
    role: str,
    n_repeats: int = 5,
    use_image: bool = False,
    backend: str = "hf",
    pipeline: Any = None,
    client: Any = None,
    model: str = "",
) -> dict[str, Any]:
    """Measure latency and token counts for one role over n_repeats calls."""
    system_fn = globals()[ROLE_PROMPTS[role]["system"]]
    user_fn = globals()[ROLE_PROMPTS[role]["user"]]
    system_prompt = system_fn()
    user_prompt = user_fn()

    max_tokens = ROLE_MAX_TOKENS.get(role, 512)

    image = None
    image_uri = ""
    if use_image and role == "monitor":
        img = _make_dummy_image()
        if backend == "hf":
            image = img
        elif isinstance(img, str):
            image_uri = img
        else:
            image_uri = _image_to_data_uri(img)

    results = []
    for i in range(n_repeats):
        if backend == "hf":
            r = _call_hf(
                pipeline, system_prompt, user_prompt,
                image=image, max_tokens=max_tokens,
            )
        else:
            r = _call_openai(
                client, model, system_prompt, user_prompt,
                image_uri=image_uri, max_tokens=max_tokens,
            )
        r["repeat"] = i
        results.append(r)
        print(
            f"  {role} call {i+1}/{n_repeats}: "
            f"{r['elapsed_s']:.2f}s, "
            f"{r['prompt_tokens']} prompt / {r['completion_tokens']} completion tokens, "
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
        "backend": backend,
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
    """Measure throughput scaling with concurrent requests (openai backend only)."""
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
                        _call_openai, client, model, system_prompt, user_prompt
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
    n_repeats: int = 3,
    backend: str = "hf",
    pipeline: Any = None,
    client: Any = None,
    model: str = "",
) -> dict[str, Any]:
    """Measure a full Controller+Monitor+Curator step (no sim)."""

    def _call(
        system_prompt: str, user_prompt: str, max_tokens: int = 512,
        image: "Image.Image | None" = None,
    ) -> dict[str, Any]:
        if backend == "hf":
            return _call_hf(
                pipeline, system_prompt, user_prompt,
                image=image, max_tokens=max_tokens,
            )
        else:
            return _call_openai(
                client, model, system_prompt, user_prompt,
                max_tokens=max_tokens,
            )

    # Dummy image for the monitor call
    monitor_image = _make_dummy_image() if backend == "hf" else None

    results = []
    for rep in range(n_repeats):
        timings: dict[str, float] = {}

        # 1. Controller generates visual query
        t0 = time.monotonic()
        ctrl_q = _call(
            _controller_system_prompt(),
            "Based on your task, generate a visual query for the monitors.",
            max_tokens=ROLE_MAX_TOKENS["controller"],
        )
        timings["controller_query_s"] = time.monotonic() - t0

        # 2. Monitor describes the scene (with image)
        t0 = time.monotonic()
        mon_r = _call(
            _monitor_system_prompt(), _monitor_user_prompt(),
            max_tokens=ROLE_MAX_TOKENS["monitor"],
            image=monitor_image,
        )
        timings["monitor_s"] = time.monotonic() - t0

        # 3. Controller reasons and picks action
        t0 = time.monotonic()
        ctrl_r = _call(
            _controller_system_prompt(), _controller_user_prompt(),
            max_tokens=ROLE_MAX_TOKENS["controller"],
        )
        timings["controller_action_s"] = time.monotonic() - t0

        # 4. Curator updates memory
        t0 = time.monotonic()
        cur_r = _call(
            _curator_system_prompt(), _curator_user_prompt(),
            max_tokens=ROLE_MAX_TOKENS["curator"],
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
        "backend": backend,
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
        "--backend",
        choices=["hf", "openai"],
        default="hf",
        help="Backend to use: 'hf' for HuggingFace Transformers (default), "
        "'openai' for OpenAI-compatible API",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API base URL (openai backend only, default: %(default)s)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="API key (openai backend only, default: $OPENAI_API_KEY or 'EMPTY')",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.6-27B",
        help="Model name (default: %(default)s)",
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
        help="Concurrent batch sizes to test (openai backend only, e.g. 1 2 4 8 16)",
    )
    parser.add_argument(
        "--measure-step",
        action="store_true",
        help="Measure a full Controller+Monitor+Curator step",
    )
    parser.add_argument(
        "--memory-only",
        action="store_true",
        help="Only report memory snapshot (no inference calls)",
    )
    parser.add_argument(
        "--use-image",
        action="store_true",
        default=True,
        help="Include a dummy image in monitor calls (default: True)",
    )
    parser.add_argument(
        "--no-image",
        dest="use_image",
        action="store_false",
        help="Skip dummy image in monitor calls",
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
            f.write(json.dumps(record, default=str) + "\n")

    # Memory snapshot (always)
    print("=== Memory snapshot ===", flush=True)
    mem = _gpu_memory_snapshot()

    # Print nvidia-smi info
    if mem["nvidia_smi"]:
        for g in mem["nvidia_smi"]:
            used = g["memory_used_MiB"]
            total = g["memory_total_MiB"]
            used_str = f"{used}" if used is not None else "N/A"
            total_str = f"{total}" if total is not None else "N/A"
            util = g["gpu_util_pct"]
            util_str = f"{util}%" if util is not None else "N/A"
            temp = g["temperature_C"]
            temp_str = f"{temp}C" if temp is not None else "N/A"
            print(
                f"  GPU {g['index']} ({g['name']}): "
                f"{used_str}/{total_str} MiB, "
                f"{util_str} util, {temp_str}",
                flush=True,
            )
    else:
        print("  (nvidia-smi not available)", flush=True)

    # Print torch.cuda info
    if mem["torch_cuda"]:
        tc = mem["torch_cuda"]
        print(
            f"  torch.cuda: allocated={tc['memory_allocated_MiB']:.0f} MiB, "
            f"reserved={tc['memory_reserved_MiB']:.0f} MiB",
            flush=True,
        )

    # Print system memory
    if mem["system"]:
        sm = mem["system"]
        print(
            f"  System: {sm['used_MiB']:.0f}/{sm['total_MiB']:.0f} MiB used, "
            f"{sm['available_MiB']:.0f} MiB available",
            flush=True,
        )

    _write({"type": "memory_snapshot", "memory": mem, "timestamp": time.time()})

    if args.memory_only:
        print(f"Results written to {out_path}")
        return

    # Load model or create client
    pipeline = None
    client = None

    if args.backend == "hf":
        print(f"\n=== Loading model via HF Transformers ({args.model}) ===", flush=True)
        t_load = time.monotonic()
        from backbone import Qwen27B
        pipeline = Qwen27B(use_history=False)
        load_time = time.monotonic() - t_load
        print(f"  Model loaded in {load_time:.1f}s", flush=True)

        # Memory after model load
        mem_after_load = _gpu_memory_snapshot()
        _write({
            "type": "memory_after_model_load",
            "memory": mem_after_load,
            "model_load_time_s": round(load_time, 2),
            "timestamp": time.time(),
        })

        if mem_after_load["torch_cuda"]:
            tc = mem_after_load["torch_cuda"]
            print(
                f"  After load: torch.cuda allocated={tc['memory_allocated_MiB']:.0f} MiB, "
                f"reserved={tc['memory_reserved_MiB']:.0f} MiB",
                flush=True,
            )
    else:
        if openai is None:
            print("ERROR: openai package not installed", file=sys.stderr)
            sys.exit(1)
        client = openai.OpenAI(
            base_url=args.base_url,
            api_key=args.api_key,
            timeout=300.0,
            max_retries=2,
        )

    # Per-role single-call benchmark
    print(f"\n=== Single-call latency (model={args.model}, backend={args.backend}) ===", flush=True)
    for role in args.roles:
        print(f"\n--- {role} ---", flush=True)
        result = benchmark_single_role(
            role,
            n_repeats=args.n_repeats,
            use_image=args.use_image and role == "monitor",
            backend=args.backend,
            pipeline=pipeline,
            client=client,
            model=args.model,
        )
        _write({"type": "single_role", "model": args.model, **result})

    # Concurrent scaling (openai backend only)
    if args.batch_sizes:
        if args.backend == "hf":
            print(
                "\n=== Concurrent scaling: SKIPPED ===\n"
                "  HF Transformers model.generate() is single-threaded;\n"
                "  concurrent calls serialize on the GIL and GPU.\n"
                "  Use --backend openai with a vLLM/SGLang server for scaling tests.",
                flush=True,
            )
            _write({
                "type": "concurrent_scaling_skipped",
                "reason": "HF backend is single-threaded",
                "timestamp": time.time(),
            })
        else:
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

    # Full step measurement
    if args.measure_step:
        print(f"\n=== Full step (no sim, backend={args.backend}) ===", flush=True)
        step_result = benchmark_full_step(
            n_repeats=args.n_repeats,
            backend=args.backend,
            pipeline=pipeline,
            client=client,
            model=args.model,
        )
        _write({"type": "full_step", "model": args.model, **step_result})

    # Final memory snapshot
    mem_after = _gpu_memory_snapshot()
    _write({"type": "memory_after_benchmark", "memory": mem_after, "timestamp": time.time()})

    if mem_after["torch_cuda"]:
        tc = mem_after["torch_cuda"]
        print(
            f"\n  Peak torch.cuda: max_allocated={tc['max_memory_allocated_MiB']:.0f} MiB, "
            f"max_reserved={tc['max_memory_reserved_MiB']:.0f} MiB",
            flush=True,
        )

    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
