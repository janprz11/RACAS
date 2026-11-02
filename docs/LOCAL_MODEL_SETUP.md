# Local Model Setup (Qwen3.6-27B on DGX Spark)

## Prerequisites

- NVIDIA DGX Spark with GB10 GPU
- HuggingFace Transformers installed (`pip install transformers`)
- Network access to download model weights from Hugging Face (first run only)

## Usage

Set `model: "Qwen27B"` in your config, or use the pre-made config:

```bash
LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1" \
    python run.py --config-name Dingo_simulation_local
```

Or override the model on any existing config:

```bash
LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1" \
    python run.py --config-name Dingo_simulation model="Qwen27B"
```

The first run downloads the model weights (~54 GB) to `~/.cache/huggingface`.
Subsequent runs load from cache.

## How It Works

`Qwen27B` is a direct-load backend using HuggingFace Transformers, like the
existing `Llama11B` and `Llama11B_FP8` models. It loads
`Qwen/Qwen3.6-27B` via `AutoModelForMultimodalLM.from_pretrained()` into GPU
memory when `run.py` starts. No separate server is needed.

Qwen3.6-27B is natively multimodal (images + text), so it handles all three
RACAS roles: controller, monitor, and curator.

## Thinking Mode

Qwen3.6 has a native thinking mode that produces `<think>` tokens. RACAS uses
its own `<think>`/`<result>` prompt format, so native thinking is **disabled**
in the backend (`enable_thinking=False` in `apply_chat_template`). The model
follows the RACAS prompt instructions instead.

## Throughput Pilot (R0)

Run the benchmark script:

```bash
python benchmark_throughput.py --model Qwen/Qwen3.6-27B
```

Results are written to `benchmark_results.jsonl`. Summarise findings in
`docs/PILOT_THROUGHPUT.md`.
