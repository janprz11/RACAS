# RACAS Closed-Loop Study — Phase 0 Audit

**Date:** 2026-10-19
**Branch:** `phase-0-audit`
**Commit base:** `1c9906e` (HEAD of `main` at audit start)

---

## A1. Repository map

### Entry point

`run.py` — a Hydra application (`@hydra.main`). The resolved config
(`configs/base.yaml` + an override file such as `Dingo_simulation.yaml`) is
passed to a `Brain` instance.  `Brain` instantiates the robot interface and
runs the selected algorithm:

| `config["algorithm"]` | Method called |
|---|---|
| `"mindstorm"` | `Brain.run_mindstorm()` |
| `"mindstorm_random"` | `Brain.run_mindstorm_random()` |

### Module roles

| File | Role |
|---|---|
| `run.py` | Entry point, main loop, image stitching, JSONL/CSV logging |
| `mindstorm.py` | Algorithm: `Mindstorm` (controller + monitors + memory curator), `Monitor` |
| `backbone.py` | Model backends: abstract classes + concrete ChatGPT and Llama wrappers |
| `landmark_memory.py` | `LandmarkMemory` — deterministic registry merge, render, summary |
| `parse_robot_description.py` | SDF parser; produces a text description fed to the LLM |
| `image_upscale.py` | ESRGAN super-resolution (optional) |
| `color_print.py` | Terminal colour helper |
| `isaac_sim_interface.py` | Isaac Sim HAL |
| `dingo_ros2_interface.py` | Real Dingo HAL (ROS 2 via Foxglove WebSocket) |
| `bluerov_interface.py` | BlueROV2 HAL (MAVLink/pymavlink) |
| `Alhakami_limb.py` | Alhakami limb HAL |
| `blackjack_interface.py` | Gymnasium Blackjack HAL |
| `analyze_sim_traces.py` | Post-hoc trace analysis (not part of the loop) |
| `plot_combined_boxplot.py` | Box-plot visualisation |

### Configuration

Hydra with YAML composition.  `configs/base.yaml` provides defaults;
robot-specific files override `interface`, prompt paths, and hardware
parameters.  The resolved config is a plain `dict` after
`OmegaConf.to_container(config, resolve=True)`.

The git branch and commit hash are appended to the config dict at startup
(`run.py:639-654`) but are **not** saved to disk unless `save_logs` is true
(they appear in the Hydra `outputs/` dir as a side effect of Hydra's own
config dump).

### Dependencies

Listed in `requirements.txt`.  Key runtime dependencies:
`openai`, `hydra-core`, `omegaconf`, `torch`, `torchvision`, `transformers`,
`accelerate`, `pillow`, `numpy`, `opencv-python`, `pyapriltags`.

Isaac Sim is installed separately (`isaacsim` 6.1.0 in the `main` conda env)
and is only imported when `interface == "isaac_sim"`.

---

## A2. LLM/VLM calls

### Call sites (5 distinct call sites)

| # | Module | Caller | Pipeline instance | Backend used | Prompt template | Parses output? |
|---|---|---|---|---|---|---|
| 1 | `mindstorm.py:233` | `Mindstorm.__call__` — visual query generation | `self.pipeline` (controller, `use_history=True`) | Same model for all roles | `controller_to_monitor_prompt.txt` (static) | No (free-form text forwarded to monitors) |
| 2 | `mindstorm.py:541-548` | `Monitor.__call__` — each camera's VLM description | Per-monitor clone (`use_history=False`) | Same model | `monitor_system_prompt.txt` (system) + visual query from #1 (user) + camera image | No (free-form text) |
| 3 | `mindstorm.py:562` | `Monitor.__call__` — meta-analysis (only when `n_monitor_runs > 1`) | Same monitor clone | Same model | `meta_analysis_prompt.txt` | No (free-form text) |
| 4 | `mindstorm.py:273` | `Mindstorm.__call__` — controller final decision | `self.pipeline` (controller, `use_history=True`) | Same model | `controller_to_response_prompt.txt` → response must contain `<think>` and `<result>` tags | **Yes** — regex: `<result>(.*?)</result>` |
| 5 | `mindstorm.py:377` | `Mindstorm._run_memory_update` — memory curator | `self.memory_pipeline` (cloned, `use_history=False`) | Same model | `memory_curator.txt` (system) + `memory_update_prompt.txt` (user) | **Yes** — `parse_delta_json()` extracts JSON object |

Additionally, there is a one-time call during `__init__`:

| 6 | `mindstorm.py:334-346` | `Mindstorm._generate_robot_description` — robot description from SDF | Temporary clone (`use_history=False`) | Same model | `parser_prompt.txt` | No (free-form text stored as `self.robot_description`) |

### Model selection

Controlled by `config["model"]`.  A single model class is instantiated and
cloned for each role.  Available:

| Config value | Class | Type | `MODEL_ID` |
|---|---|---|---|
| `"ChatGPT"` | `ChatGPT41` | Remote VLM (OpenAI) | `OpenAI/gpt-4.1` |
| `"ChatGPT55"` | `ChatGPT55` | Remote VLM (OpenAI) | `OpenAI/gpt-5.5` |
| `"ChatGPT56Sol"` | `ChatGPT56Sol` | Remote VLM (OpenAI) | `OpenAI/gpt-5.6-sol` |
| `"Llama11B"` | `Llama11B` | Local VLM (HF Transformers) | `meta-llama/Llama-3.2-11B-Vision-Instruct` |
| `"Llama11B_FP8"` | `Llama11B_FP8` | Local VLM (HF Transformers) | `RedHatAI/Llama-3.2-11B-Vision-Instruct-FP8-dynamic` |

All concrete classes inherit from either `AbstractChatGPT` (→ `AbstractRemoteVLM`) or
`AbstractLlamaVLM` (→ `AbstractLocalVLM`).  Both accept an optional image.
The controller calls (#1, #4) pass text only; the monitor call (#2) passes
text + image.  Memory curator (#5) passes text only.

### Error handling

- **Remote (OpenAI):**  The `openai.OpenAI` client is created with
  `timeout=120.0, max_retries=5` (`backbone.py:541`).  On top of that,
  `run.py:69-81` wraps each `mindstorm()` call in `call_with_api_retry` which
  catches `APIConnectionError`, `InternalServerError`, `RateLimitError` and
  retries the **entire step** up to `api_retry_attempts` times (default 5)
  with a configurable delay (default 60 s).
- **Local (Transformers):**  No retry.  A `threading.Lock` serialises access
  to the shared pipeline/model so concurrent monitor threads do not corrupt
  state.
- **Parse failures:**  If `<result>` tags are missing, `Mindstorm.__call__`
  raises `ValueError` which propagates up and kills the run.  If the memory
  curator's JSON is unparseable, the delta is silently skipped and the
  previous memory state is kept (`mindstorm.py:380-385`).

### Observations

- **Same model for all roles:**  There is no per-role model selection.  R2
  requires this.
- **No token counting or latency recording.**  The raw request/response is not
  logged.  R5 requires both.
- **No temperature/top-p control.**  The OpenAI `create()` call does not pass
  `temperature` or `top_p`.  The Transformers `generate()` call does not pass
  sampling parameters.  Both use the provider's defaults.

---

## A3. State audit — what persists across steps

### State that crosses step boundaries

| State element | Location | How it persists |
|---|---|---|
| **Action history** `_action_history` | `Mindstorm` | `list[dict]`; grows by one entry per step.  Rendered into the controller's system prompt via `_render_react_history()`. |
| **Landmark registry** `landmark_memory` | `Mindstorm` → `LandmarkMemory` | Mutated by the background memory worker via `apply_delta()`.  Rendered into the prompt via `.render(step)`. Optionally persisted to `memory/<interface>.json`. |
| **Environment memory string** `environment_memory` | `Mindstorm` | Re-rendered from `landmark_memory.render()` after each curator update.  Embedded in the controller system prompt. |
| **Previous reasoning** `last_thinking` | `Mindstorm` | The `<think>` content from the previous step.  Injected into the next system prompt as `{previous_reasoning}`. |
| **React step counter** `react_step` | `Mindstorm` | Integer incremented each step.  Appears in action history entries and in the curator's `{current_step}` placeholder. |
| **Controller pipeline history** `self.pipeline.history` | `backbone.py` | When `use_history=True`, the conversation history accumulates.  **However**, `Mindstorm.__call__` calls `self.pipeline.reset(system_prompt=..., use_history=True)` at the start of every step, which **clears** the history and starts fresh with the new system prompt.  So the controller does **not** carry conversation context across steps — it relies entirely on the system prompt which contains `_action_history` and `environment_memory`. |
| **Monitor pipeline history** | `backbone.py` | Monitors are created with `use_history=False`.  No cross-step persistence. |
| **Memory curator pipeline history** | `backbone.py` | Created with `use_history=False`.  No cross-step persistence. |
| **Step count** `_step_count` | `IsaacSimInterface` | Counts executed commands; used for max_instructions termination. |
| **Distance log** `_distances` | `IsaacSimInterface` | List of distances to target; written to CSV at run end. |
| **Task completion flag** `task_completed` | All interfaces | Boolean; once set, the main loop exits. |

### Conversation context between steps

- **Controller:** Nominally `use_history=True`, but `reset()` is called every
  step with a fresh system prompt.  The reset clears the history list and
  replaces it.  After reset, the pipeline issues two user turns within the
  same step (visual query prompt, then response prompt), so the controller
  sees the monitor responses in the same conversation as its visual query.
  **No conversation context carries over from step t to step t+1.**  The
  controller's only memory of past steps comes from the system prompt
  (action history + environment memory + previous reasoning).
- **Monitors:** `use_history=False`.  Completely stateless.
- **Curator:** `use_history=False`.  Completely stateless.

### Caches, globals, singletons

- `backbone.py` has module-level dicts `_pipeline_locks`, `_reference_counter`,
  `_registry_refs` for shared-lock management of local model instances.
  These are bookkeeping only; they do not affect outputs.
- `ImageFile.LOAD_TRUNCATED_IMAGES = True` in `mindstorm.py:15` — global PIL
  setting.
- No other global mutable state.

### What the prompt contains (step count, elapsed time, remaining budget)

- **Step count:**  The `react_step` counter appears indirectly in the rendered
  action history (each entry is numbered by step).  The controller sees these
  numbers but is never told the budget.
- **Elapsed time:**  Not present in any prompt.
- **Remaining budget:**  Not present in any prompt.

### How H_t and M_t are rendered into prompts

**Action history (H_t):** `_render_react_history()` produces a numbered list:

```
--- new run started ---
0. Reset position.
1. move_forward -> Moving forward
2. rotate_left -> Rotating left
...
```

This is inserted into the controller system prompt at `{react_history}`.
When `use_memory=False`, the placeholder is filled with `"History disabled."`.
There is **no truncation** — the full history from run start (or from
persistent memory load) is included every step.

**Landmark memory (M_t):** `LandmarkMemory.render(current_step)` produces a
tiered listing:

```
Known landmarks:
- fire_extinguisher_1 (red wall-mounted extinguisher) - IN VIEW, dingo_fw_camera
  next to cardboard_box_1.
- cardboard_box_1 (brown box near shelving) - last seen 2 steps ago, dingo_left_camera
- old_landmark (...) - STALE, last seen 15 steps ago; position relative to robot uncertain.
```

Tiers: IN VIEW (age 0), RECENT (age 1–3), STALE (age > 3, capped at 15
entries).  This is inserted at `{environment_memory}`.

---

## A4. HAL and simulation interface

### Isaac Sim interface (`isaac_sim_interface.py`)

**Communication:**  Direct Python — no ROS 2.  The interface imports
`isaacsim` and `omni.*` modules and drives the simulator via its Python API
within the same process.

**Action mapping:**

| Command string | Method | OmniGraph variable | Sim steps |
|---|---|---|---|
| `"move_forward"` | `_move_forward()` | `Forward` | `action_steps * 2` |
| `"move_backward"` | `_move_backward()` | `Backward` | `action_steps * 2` |
| `"rotate_left"` | `_rotate_left()` | `Left` | `action_steps` |
| `"rotate_right"` | `_rotate_right()` | `Right` | `action_steps` |

`action_steps` defaults to 60 (configurable via `sim_action_steps`).  Each
action sets a boolean variable on the OmniGraph differential controller,
steps the sim for the given number of frames, then clears the variable.

**Execution success reporting:**  `execute_command()` returns a string label
(e.g. `"Moving forward"`).  There is no check for whether the robot actually
moved (no before/after pose comparison).  The distance to target is measured
after each command for logging and proximity checking, but this is not
reported back as an execution result.

**Camera frames:**  Three `isaacsim.sensors.camera.Camera` instances are
created from prims found by name in the USD stage.  `get_camera_images()`
steps the sim `len(cameras) + 1` extra frames to flush render products, then
reads RGBA arrays.  Images are returned as `PIL.Image` dicts keyed by camera
name.

**Proximity check:**  After each command, the Euclidean distance between the
robot rigid body and the target prim is computed via USD `XformCache`.  If
distance ≤ `sim_proximity_threshold` (default 1 m), `task_completed` is set
with `completion_reason = "completed"`.

**Scene:**  A single USD file (`Dingo_obstacle.usd`) loaded from an absolute
path outside the git repo.  The OmniGraph is at a fixed path
`/Graphs/differential_controller` with boolean variables `Forward`, `Backward`,
`Left`, `Right`.  Robot and target prims are found by name traversal.

### Real Dingo interface (`dingo_ros2_interface.py`)

Uses a Foxglove WebSocket bridge (not native rclpy) to publish
`geometry_msgs/Twist` and subscribe to camera topics.  Same 4-command
vocabulary.  Commands publish a velocity for a fixed duration, then publish
zero.

### Observations for the study

- **Simulation time does not pause during inference.**  The sim only advances
  when `world.step()` is called, which happens inside action execution and
  camera capture.  Between steps, while the LLM is deliberating, the sim is
  idle.  This is effectively R7's "zero delay" mode by accident, but it is
  not explicitly controlled.
- **No ground-truth extraction API.**  Robot and target poses are read for
  proximity checking, but not logged per-step.  Landmark poses are not read
  at all.  R6 requires all of this.
- **No state reset/injection.**  There is no method to set robot or target
  pose programmatically.  R8 requires this.

---

## A5. Controller output format

The controller is prompted to produce:

```
<think>...reasoning...</think>
<result>command_name</result>
```

**Parsing (mindstorm.py:279-285):**

```python
result_match = re.search(r"<result>(.*?)</result>", full_response, re.DOTALL)
```

If no `<result>` tags are found, a `ValueError` is raised.  The content
inside `<result>` is `.strip()`-ped and returned as the response string.

**In `run.py:311-316`** the response is then split on whitespace and the
**last token** is used as the command:

```python
tokens = response.split()
command = tokens[-1]
```

So the controller is expected to return exactly one tool name inside
`<result>`, but the code defensively takes the last whitespace-delimited
token.

**Reasoning extraction (mindstorm.py:317-321):**

```python
think_match = re.search(r"<think>(.*?)</think>", full_response, re.DOTALL)
```

The extracted thinking is stored as `self.last_thinking` and fed back into
the next step's system prompt at `{previous_reasoning}`.

**The controller does reason before the action.**  The prompt requires
`<think>` before `<result>`, and the Dingo ROS2 prompt explicitly says
reasoning that skips memory integration is invalid.

---

## A6. Sources of randomness

| Source | Location | Controlled by seed? |
|---|---|---|
| **LLM sampling (OpenAI)** | `backbone.py:591` | No.  No `temperature`, `top_p`, or `seed` parameter is passed.  OpenAI API defaults apply (temperature=1). |
| **LLM sampling (Transformers)** | `backbone.py:619,657` | No.  `model.generate()` is called with no sampling kwargs.  Transformers defaults apply (greedy by default for `generate`, but the pipeline wrapper may set temperature). |
| **Random baseline** | `run.py:477` | `random.choice(tool_names)` — no seed set.  Python's global RNG. |
| **Monitor concurrency** | `mindstorm.py:252` | Thread scheduling is nondeterministic; with `n_monitor_runs > 1`, the order of responses and their content may vary. |
| **Memory curator concurrency** | `mindstorm.py:148` | Single-worker `ThreadPoolExecutor`; ordering is preserved.  The update is submitted at the end of step *t* and runs concurrently with the HAL's action execution and camera capture, but `_wait_for_memory_updates()` at the start of step *t+1* blocks until the curator finishes.  The controller always sees M_t, never M_{t-1}. |
| **Simulator physics** | Isaac Sim | PhysX is deterministic for identical inputs on the same hardware, but floating-point nondeterminism across GPU runs is possible.  No explicit seed is set. |

**No seeds are set anywhere in the codebase.**  R1 requires seeded runs.

---

## A7. Existing logging

### Per-run JSONL log (`logs/<timestamp>/run.jsonl`)

Written when `save_logs=True`.  One JSON object per step:

```json
{
  "iteration": 1,
  "timestamp": "2026-10-19T14:30:00.000000",
  "command": "move_forward",
  "execution_result": "Moving forward",
  "image": "iter_001.png",
  "query": "Navigate the robot...",
  "monitor_prompt": "...",
  "monitor_responses": ["cam1: ...", "cam2: ..."],
  "thinking_content": "...",
  "environment_memory": "Known landmarks: ..."
}
```

A summary record is appended at run end:

```json
{
  "type": "summary",
  "total_iterations": 15,
  "outcome": "completed",
  "elapsed_s": 1234.5,
  "april_tag_seen": true
}
```

### Per-run images (`logs/<timestamp>/iter_NNN.png`)

Stitched camera images saved per step.

### Per-run action history (`logs/<timestamp>/action_history.txt`)

Plain-text rendering of `_render_react_history()`.

### Per-run step counts (`logs/<timestamp>/step_counts.npy`)

NumPy array of step counts (currently just one element per run).

### Per-case CSV (`results/<interface>/mindstorm_run_log.csv`)

One row per episode: `timestamp, steps, outcome, elapsed_s, april_tag_seen`.

### Distance log (`distance_log<suffix>.csv`)

One row per episode: comma-separated distances at each step, padded to
`max_instructions + 1` entries.

### Persistent memory (`memory/<interface>.json`)

When `persistent_memory=True`: full landmark registry + action history as
JSON.

### What is NOT logged (gaps for R5)

- Raw LLM requests/responses (only the parsed outputs are recorded)
- Token counts, latency per call
- Ground-truth poses (robot, target, landmarks)
- The full system prompt as rendered each step
- The rendered action history and memory as separate fields
- Per-module timing breakdown
- Config snapshot with the run
- Schema version

---

## A8. Gap list

For each requirement: **S** = satisfied, **P** = partially satisfied, **M** = missing.

### Phase 1 — Foundations

| Req | Status | Notes |
|---|---|---|
| **R1** Config & reproducibility | **P** | Hydra config exists and is flexible. **Missing:** no seeds anywhere, no config hash / run ID, no dirty-tree flag saved with run, no prompt template hashes, no library versions recorded, no config validation beyond Hydra's own, no deterministic run IDs, no resume. Git branch/commit captured but not persisted to the run log. |
| **R2** Model backend abstraction | **P** | `backbone.py` already has an abstract class hierarchy and a remote/local split. **Missing:** no OpenAI-compatible local server backend (vLLM/SGLang), no per-role model selection, no mock backend, no per-call logging (raw request, response, tokens, latency). |
| **R3** Action-distribution readout | **M** | No logit access, no constrained decoding, no distribution extraction. The Transformers backend calls `generate()` which returns only the sampled sequence. |
| **R4** Hidden-state capture | **M** | Not implemented. |
| **R5** Step-level logging schema | **P** | JSONL logging exists with iteration, command, monitor responses, thinking, memory. **Missing:** run ID, simulation time, wall-clock time, per-module latency, ground-truth poses, raw prompts/responses, full M_t snapshot per step, curator delta, H_t as rendered, HAL command details, perturbation events, schema version, Parquet consolidation, state completeness test. |
| **R6** Ground-truth access | **P** | Robot-to-target distance is computed each step. **Missing:** robot pose, target pose, landmark poses, stable object identities, landmark-to-registry mapping. |

### Phase 2 — Simulation harness

| Req | Status | Notes |
|---|---|---|
| **R7** Step-synchronous sim & delay | **P** | Sim is effectively paused during inference (only steps during actions/camera reads). **Missing:** explicit pause/unpause, configurable delay modes, seeded physics. |
| **R8** State reset & injection | **M** | No API to set robot/target pose, inject M or H, or restart from a logged step. |
| **R9** Tasks | **P** | Visual approach task exists (proximity-based completion). **Missing:** formal task abstraction, initial-condition sampler, task-relative coordinates, station-keeping, tracking, path following. |
| **R10** Action-set variants | **M** | Only the original 4-action set. No magnitude variants. |
| **R11** Parallel execution | **M** | Single-episode sequential execution. No batched inference, no job queue, no resume. Scene not structured for cloning (flat namespace, name-based lookups). |

### Phase 3 — Experimental instruments

| Req | Status | Notes |
|---|---|---|
| **R12** Perturbation framework | **M** | No injectors of any kind. |
| **R13** Policy-probing mode | **M** | No grid/list probing mode. |
| **R14** Caching, replay, component freezing | **M** | No content-addressed cache, no freeze mode, no counterfactual mode. |
| **R15** Noise-floor runner | **M** | No repeated-state runner. |
| **R16** Ablation switches | **P** | `use_memory` flag exists (ablation). `n_monitor_runs` is configurable. **Missing:** full history in context, action history truncation, camera count ablation, magnitude ablation, temperature control, reasoning on/off, per-role model. |

### Phase 4 — Data products

| Req | Status | Notes |
|---|---|---|
| **R17** Data loader & derived quantities | **M** | `analyze_sim_traces.py` exists but is ad-hoc; does not load the JSONL schema or compute the required metrics. |
| **R18** Sanity summaries | **P** | `plot_combined_boxplot.py` produces step-count box plots. **Missing:** success rate with censoring, reversal rate, parse-failure rate, latency plots. |
| **R19** Validation checks | **M** | No schema validation, no state completeness test, no R3 validation, no determinism check. |

### Non-functional

| Area | Status | Notes |
|---|---|---|
| Tests | **M** | No test suite exists. |
| Documentation | **P** | `README.md` covers basic usage. No `docs/EXPERIMENTS.md`. |
| Storage footprint | Unknown | Not measured. |
| Real-robot compatibility | **S** | All interfaces work; changes are on a separate branch. |

---

## Contradictions and assumptions to confirm

1. **`use_memory: False` in `base.yaml`.**  The default disables memory.  The
   Dingo simulation config does not override this, so simulation runs
   currently have **no memory** unless overridden on the command line.  The
   requirements doc assumes memory is ON.  Confirm whether existing published
   results used `use_memory=True` (likely via CLI override) and whether the
   default should change.

2. **Single model for all roles.**  The code instantiates one model class and
   clones it for monitors and curator.  The requirements doc (R2, R16) asks
   for per-role model selection.  This is an additive change, not a
   contradiction.

3. **No temperature control.**  The OpenAI calls use default temperature
   (effectively 1).  The requirements doc (R3, R16) needs explicit control.
   This will change the distribution of outputs if the default is altered.
   Must be behind a config flag.

4. **Action history is unbounded.**  With 100-step episodes this is fine, but
   for longer runs or persistent memory across many episodes, the prompt will
   grow without limit.  R16 asks for truncation as an ablation.

5. **`run.py:311-316` takes last token.**  If the LLM puts extra text inside
   `<result>` (e.g. `<result>move_forward (approach target)</result>`), the
   code takes `"target)"` as the command, which would fail.  In practice this
   hasn't been a problem, but it's fragile.

---

## Open questions carried forward

From the requirements document, updated with audit findings:

| # | Question | Audit input |
|---|---|---|
| Q1 | Repo layout | Covered above. Python 3.10+, no ROS 2 in the sim path. |
| Q2 | Isaac Sim version; multi-env | 6.1.0; scene is flat/name-based, not cloning-ready. |
| Q3 | Compute | DGX Spark (GB10, 128 GB unified). |
| Q4 | Open-weights models | Qwen3.6-27B (natively multimodal, fits on Spark). |
| Q5 | Controller output format | `<think>` then `<result>` with one command name. Reasoning before the action. |
| Q6 | Goal thresholds / step budgets | Proximity threshold: 1 m.  Step budget: 100 (`max_instructions`). |
| Q7 | Storage budget | Unknown; images dominate (~200 KB per stitched frame × 100 steps = ~20 MB/episode). |
| Q8 | Prompt changes | Configurable variants are acceptable (user confirmed). |
