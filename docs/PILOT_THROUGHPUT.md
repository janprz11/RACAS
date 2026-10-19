# R0 Throughput Pilot -- DGX Spark

**Date:** _(fill after running)_
**Hardware:** NVIDIA DGX Spark, GB10, 128 GB unified memory
**Model:** Qwen3-27B
**Serving:** _(vLLM / SGLang, version)_

---

## 1. Single-call latency

Measurements over N repeats per role with representative prompts.

| Role | Prompt tokens | Completion tokens (mean) | Latency mean (s) | Latency std (s) | Tokens/s |
|------|--------------|-------------------------|-------------------|------------------|----------|
| Controller (query) | | | | | |
| Monitor (no image) | | | | | |
| Monitor (with image) | | | | | |
| Controller (action) | | | | | |
| Curator | | | | | |

### Precision comparison

| Precision | Latency mean (s) | Tokens/s | Notes |
|-----------|------------------|----------|-------|
| BF16 | | | |
| FP8 | | | |
| FP4 | | | |

---

## 2. Full step timing

One step = visual query + monitor + controller action + curator update.
Isaac Sim _(running / not running)_.

| Metric | Value |
|--------|-------|
| Step time mean (s) | |
| Step time std (s) | |
| Steps per minute | |
| Estimated episode (100 steps) | |
| Estimated episodes per day | |

---

## 3. Concurrent request scaling

Batch size = number of simultaneous requests to the model server.

| Batch size | Wall time mean (s) | Aggregate tok/s | Per-request latency mean (s) | Speedup vs. batch=1 |
|------------|-------------------|-----------------|------------------------------|---------------------|
| 1 | | | | 1.0x |
| 2 | | | | |
| 4 | | | | |
| 8 | | | | |
| 16 | | | | |

---

## 4. Memory headroom

| Condition | GPU memory used (MiB) | GPU memory free (MiB) | GPU util (%) |
|-----------|----------------------|----------------------|--------------|
| Idle (Isaac Sim not running) | | | |
| Model loaded (no requests) | | | |
| Model loaded + inference | | | |
| Isaac Sim running (no model) | | | |
| Isaac Sim + model + inference | | | |

---

## 5. Recommendation

**Precision:** _(BF16 / FP8 / FP4)_

**Batch size:** _()_

**Reasoning-length cap needed:** _(yes / no)_
- If yes: recommended `max_reasoning_tokens` value and rationale.
- This is a behaviour change and must go into `BEHAVIOUR_CHANGES.md`.

**Expected throughput:**
- Steps per minute: _()_
- Episodes (100 steps) per hour: _()_
- Episodes per day (24h): _()_

**Feasibility assessment:**
- Noise-floor runs (M repeats of same state): _(feasible / needs cap)_
- Full factorial (models x conditions x repetitions): _(feasible / needs cap)_

---

## Raw data

Benchmark results are in `benchmark_results.jsonl`, produced by
`python benchmark_throughput.py`. See the script's `--help` for options.
