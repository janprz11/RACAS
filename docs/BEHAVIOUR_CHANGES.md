# Behaviour Changes Register

Changes that could alter what the Controller, Monitors or Memory Curator
see or output.  Each entry records the flag, the study default, the original
behaviour, and the requirement that motivated it.

---

## M5 -- Explicit decoding parameters

| Field | Value |
|---|---|
| **Requirement** | M5 |
| **Flag** | `decoding.temperature`, `decoding.top_p`, `decoding.seed` |
| **Study default** | set explicitly per experiment config |
| **Original behaviour** | provider defaults (OpenAI: temperature=1, top_p=1, no seed; local models: library defaults) |
| **What changed** | `backbone.py` now passes `temperature`, `top_p` and `seed` from config to every API/generate call.  When the config value is `null` (`~` in YAML) the parameter is omitted, reproducing the original provider-default behaviour. |
| **Why** | Without explicit parameters, runs are not reproducible across provider updates, and the effective sampling distribution is undocumented. |

---

## M6 -- Settle check

| Field | Value |
|---|---|
| **Requirement** | M6 |
| **Flag** | `settle.enabled`, `settle.linear_threshold`, `settle.angular_threshold`, `settle.max_frames` |
| **Study default** | `enabled: true` (in study configs) |
| **Original behaviour** | no settle check; image captured immediately after action |
| **What changed** | `isaac_sim_interface.py` now optionally steps the simulation after each action until the robot's linear and angular velocities drop below thresholds.  Velocities are logged each frame when `settle.log_velocities` is true. |
| **Why** | Without a settle phase, images may show motion blur or an intermediate pose, making the observation a function of the physics step count rather than the robot's resting state. |

---

## M7 -- Strict action parsing

| Field | Value |
|---|---|
| **Requirement** | M7 |
| **Flag** | `parse_mode` (`"strict"` or `"legacy"`), `parse_max_reasks` |
| **Study default** | `parse_mode: "strict"`, `parse_max_reasks: 1` |
| **Original behaviour** | extract text from `<result>` tags, then take the last whitespace-delimited token; crash on missing tags |
| **What changed** | In strict mode, the text inside `<result>` must exactly match a valid action name from `tools.json`.  On mismatch the controller is re-asked up to `parse_max_reasks` times.  A persistent failure raises `parse_failure`, which `run.py` catches and records as a termination type instead of crashing.  Legacy mode preserves the original last-token behaviour. |
| **Why** | The last-token heuristic silently accepts malformed responses (e.g. "I will move_forward now" parses as "now").  Crashes on parse errors lose the entire run. |

---

## M2 -- Previous reasoning injection (prompt addition)

| Field | Value |
|---|---|
| **Requirement** | M2 |
| **Flag** | `use_previous_reasoning` |
| **Study default** | `true` |
| **Original behaviour** | The Dingo simulation prompt did *not* contain a `{previous_reasoning}` section (only the Dingo ROS2 prompt did).  `last_thinking` was tracked but silently dropped by `str.format`. |
| **What changed** | A "Your Previous Reasoning" section with `{previous_reasoning}` was added to `prompts/prompts_dingo_simulation/controller_system_prompt.txt`.  When `use_previous_reasoning` is false, the placeholder is filled with `"(previous reasoning disabled)"` instead. |
| **Why** | The study treats previous reasoning as part of the state that crosses step boundaries.  It must be explicitly logged and controllable. |

---

## Notes

- **M1 (curator barrier):** The barrier (`_wait_for_memory_updates`) has been
  present since background memory updates were introduced (commit `fcd793a`).
  The published runs (commit `1bf4659`) used synchronous updates, so there
  was never a gap.  No behaviour change; only a regression test was added.

- **M3 (split use_memory):** The three new flags (`use_registry`,
  `use_action_history`, `use_previous_reasoning`) default to `True`.  When
  `use_memory` is `False`, all three are forced off, preserving the original
  semantics.  No behaviour change for existing configs.

- **M4 (initial state logging):** Adds logging only; no change to runtime
  behaviour.

- **M8 (monitor ordering, retry logging):** Monitors are now sorted by name
  before concurrent dispatch, ensuring deterministic aggregation order.
  API retries are logged via the `logging` module.  Neither changes the
  content seen by the agent.
