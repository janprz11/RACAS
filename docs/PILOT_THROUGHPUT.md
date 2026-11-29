# R0 Throughput Pilot -- DGX Spark

**Date:** 2026-10-25
**Hardware:** NVIDIA DGX Spark, GB10, 128 GB unified memory
**Model:** Qwen3.6-27B (BF16)
**Serving:** HuggingFace Transformers (direct load, `device_map="auto"`)
**Benchmark script:** `python benchmark_throughput.py --backend hf`

---

## 1. Single-call latency

Measurements over 3 repeats per role with representative prompts.
Monitor calls include a 1280x720 dummy image (grey PNG).

| Role | Prompt tokens | Completion tokens (mean) | Latency mean (s) | Latency std (s) | Tokens/s |
|------|--------------|-------------------------|-------------------|------------------|----------|
| Controller | 1,084 | 277 | 68.3 | 1.6 | 4.1 |
| Monitor (with image) | 1,957 | 256 | 63.9 | 0.4 | 4.0 |
| Curator | 1,059 | 256 | 62.4 | 0.02 | 4.1 |

Notes:
- All roles hit the max_new_tokens cap (controller: 512, monitor: 256, curator: 256) except the controller which produced natural stop tokens at ~277 tokens.
- The monitor has more prompt tokens (1,957) because of the image encoding; despite this the latency is similar, suggesting inference is dominated by the autoregressive generation phase, not prefill.
- Token generation speed is consistent at **~4.0-4.1 tok/s** across all roles.

### Precision comparison

Only BF16 was tested. FP8/FP4 require quantization setup.

| Precision | Latency mean (s) | Tokens/s | Notes |
|-----------|------------------|----------|-------|
| BF16 | 62-68 | 4.0-4.1 | Baseline; model uses ~52 GB |
| FP8 | -- | -- | Not tested |
| FP4 | -- | -- | Not tested |

---

## 2. Full step timing

One step = controller query + monitor description + controller action + curator update.
Isaac Sim **not running** during benchmark (isolated model-inference measurement).
Using 1 camera (1 monitor call per step).

| Metric | Value |
|--------|-------|
| Step time mean (s) | 291.2 |
| Step time std (s) | 36.4 |
| Steps per minute | 0.21 |
| Estimated episode (100 steps) | ~8.1 hours |
| Estimated episodes per day | ~3 |

Per-step breakdown (mean across 3 reps):

| Sub-step | Mean latency (s) |
|----------|-----------------|
| Controller visual query | 103.6 |
| Monitor (1 camera) | 63.6 |
| Controller action | 61.6 |
| Curator update | 62.4 |

Note: The controller visual query varies significantly (63-124s) because it sometimes generates longer responses before hitting the token cap. The controller action and curator calls are more consistent.

With **3 cameras** (the default `Dingo_simulation.yaml` config), the monitor step would be ~3x longer (3 serial VLM calls), increasing total step time to **~420s** (~7 min/step, ~24h per 100-step episode). **Using 1 camera is recommended** for the throughput study.

---

## 3. Concurrent request scaling

**Not applicable for HF Transformers backend.**

HuggingFace `model.generate()` is single-threaded; concurrent calls serialize on the GIL and GPU. Concurrent scaling requires a vLLM or SGLang serving setup, which is not currently deployed on this machine.

| Batch size | Wall time mean (s) | Aggregate tok/s | Per-request latency mean (s) | Speedup vs. batch=1 |
|------------|-------------------|-----------------|------------------------------|---------------------|
| 1 | ~65 | ~4.0 | ~65 | 1.0x |
| 2+ | N/A (single-threaded) | N/A | N/A | N/A |

---

## 4. Memory headroom

The DGX Spark uses unified memory (128 GB shared between CPU and GPU). nvidia-smi reports `[N/A]` for memory fields; values below come from `torch.cuda` and `/proc/meminfo`.

| Condition | torch.cuda allocated (MiB) | System memory used (MiB) | System available (MiB) | GPU util (%) |
|-----------|---------------------------|-------------------------|----------------------|--------------|
| Idle (no model, no sim) | 0 | 6,024 | 118,586 | 2% |
| Model loaded (no inference) | 52,179 | 58,641 | 65,969 | 0% |
| Model loaded + inference | 52,896 (peak) | 60,876 | 63,734 | 95% |
| Isaac Sim running (no model) | -- | -- | -- | -- |
| Isaac Sim + model + inference | -- | -- | -- | -- |

The model alone uses **~52 GB** of the 128 GB unified memory. Peak inference overhead is only ~717 MiB above the model weight footprint. With ~64 GB remaining for system + Isaac Sim, there should be adequate headroom for concurrent operation. Isaac Sim memory usage has not been measured separately yet.

---

## 5. Recommendation

**Precision:** BF16 (current, only option tested)

**Batch size:** 1 (single-threaded HF backend; no batching benefit)

**Cameras:** 1 (front camera only) -- reduces step time by ~2x vs. 3 cameras

**Reasoning-length cap needed:** No
- The model naturally generates ~240-280 tokens for controller responses with the `<think>`/`<result>` prompt format.
- The 512-token cap for controller and 256-token cap for monitor/curator are sufficient.

**Expected throughput (1 camera):**
- Steps per minute: ~0.21
- Episodes (100 steps) per hour: ~0.12
- Episodes per day (24h): ~3

**Expected throughput (3 cameras):**
- Steps per minute: ~0.14
- Episodes (100 steps) per hour: ~0.085
- Episodes per day (24h): ~2

**Feasibility assessment:**
- Noise-floor runs (M repeats of same state): **Feasible** -- each single-state probe takes ~65s, so 10 repeats = ~11 min
- Full factorial (models x conditions x repetitions): **Needs planning** -- at ~3 episodes/day with 1 camera, a 5-condition x 5-repetition matrix = 25 episodes = ~8 days of continuous running. Consider reducing conditions or episode length.

---

## Raw data

Benchmark results are in `benchmark_results.jsonl`, produced by
`python benchmark_throughput.py --backend hf`. See the script's `--help` for options.
