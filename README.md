# RACAS: Controlling Diverse Robots With a Single Agentic System

This repository contains the source code for the RACAS framework described in [our paper](https://arxiv.org/abs/2603.05621).

RACAS is a cooperative agentic architecture in which three LLM/VLM-based modules (Monitors, a Controller, and a Memory Curator) communicate exclusively through natural language to provide closed-loop robot control. The system eliminates the need for retraining when moving between different robot embodiments, requiring only descriptions of robots, action definitions, and task specifications. Per control step, the camera Monitors are queried in parallel, and the Memory Curator maintains a structured landmark registry (objects, inter-object spatial relations, and recency) that is updated in the background while the robot executes the chosen command.

## Supported Platforms

The system has been validated across structurally diverse platforms:

- **Alhakami et al. Limb** -- a multi-jointed robotic limb
- **Clearpath Dingo** -- a wheeled ground robot (ROS 2 and NVIDIA Isaac Sim)
- **BlueROV2** -- an underwater vehicle
- **Blackjack** -- a Gymnasium card game environment used for ablation studies

## Model Backends

**Remote (API):** ChatGPT-4.1, ChatGPT-4.1-mini, ChatGPT-5.5, ChatGPT-5.6-sol.

**Local (HuggingFace Transformers):** Llama 3.2 1B/3B/11B, Llama 3.2 11B FP8, Qwen 3.6 27B.

**Local (TensorRT Edge-LLM):** TensorRTQwen27B -- Qwen 3.6 27B with NVFP4 quantisation and MTP speculative decoding via an OpenAI-compatible HTTP server.

**Local (ollama):** OllamaQwen27B -- Qwen 3.6 27B via a local ollama instance.

**Mock (testing):** MockLLM, MockVLM -- scripted responses for deterministic integration tests.

All backends support configurable decoding parameters (temperature, top_p, seed).

## Tasks

| Task | Description |
|------|-------------|
| `visual_approach` | Navigate to a visible target |
| `station_keeping` | Hold a fixed set-point |
| `moving_target_following` | Track a moving target (straight, circular, sinusoidal, random walk) |
| `path_following` | Follow a geometric path via waypoints |

Each task provides initial-condition sampling, success/termination criteria, step budgets and task-relative coordinate logging.

## Run Modes

```bash
# standard episode
python run.py --config-name Dingo_simulation

# random-action baseline
python run.py --config-name Dingo_simulation mode=mindstorm_random

# policy probing
python run.py --config-name Dingo_simulation mode=probe

# noise-floor measurement
python run.py --config-name Dingo_simulation mode=noise_floor

# batched lockstep episodes (K independent robots in one Isaac Sim instance)
python run.py --config-name Dingo_simulation_batched
```

On aarch64 with Isaac Sim, prefix commands with `LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1"`.

## Batched Simulation

Generate a batched USD scene from a base scene and run K independent episodes in lockstep:

```bash
python tools/generate_batched_scene.py generate \
    base_scene.usd batched_scene.usd --k 4 --spacing 100

python tools/test_robot_independence.py --usd batched_scene.usd --k 4
```

Up to 8 slots are supported.  At each step the interface captures K observations, runs K agent pipelines and executes K actions in lockstep.

## Perturbation Framework

Inject perturbations at six integration points with zero footprint when disabled:

- **Plant:** displace robot or target.
- **Sensor (image):** noise, blur, occlusion, frame drop.
- **Sensor (description):** inject or replace monitor text.
- **Observer:** insert, delete or corrupt registry landmarks.
- **Controller state:** corrupt previous reasoning.
- **Actuator:** drop, partially execute or stall commands.

## Caching and Causal Analysis

- **Content cache:** SHA-256 content-addressed, in-memory with optional disk persistence.
- **Component freezer:** freeze monitor, controller or curator outputs for variance attribution.
- **Counterfactual runner:** re-run logged steps with modified state and compare outcomes.

## Logging

Every step records ground truth, agent inputs (full rendered prompts), agent outputs (reasoning, parsed action, action distribution), execution details (HAL command, action magnitudes, before/after pose), perturbation events, token counts and latencies.  Episode summaries record outcome, termination reason, step count and initial state.

## Project Structure

```
.
├── run.py                       # main entry point (Hydra)
├── mindstorm.py                 # MINDSTORM algorithm implementation
├── backbone.py                  # LLM/VLM backend wrappers (API, local, mock)
├── landmark_memory.py           # landmark registry for environment memory
├── batched_sim.py               # multi-robot batched Isaac Sim interface
├── tasks.py                     # task definitions (approach, station-keeping, etc.)
├── perturbations.py             # perturbation injection framework
├── cache.py                     # content cache, freezer, counterfactual runner
├── step_log.py                  # structured step-level logging
├── action_readout.py            # R3 action-distribution readout
├── config_utils.py              # configuration loading and merging
├── validation.py                # config and state validation
├── data_loader.py               # log data loading and analysis
├── noise_floor.py               # noise-floor measurement mode
├── policy_probe.py              # policy probing mode
├── batch_runner.py              # batched episode runner
├── benchmark_throughput.py      # throughput benchmarking
├── sanity_summary.py            # post-run sanity checks
├── plot_spawn_map.py            # spawn position visualisation
├── plot_trajectory.py           # trajectory plotting
├── dump_scene_prims.py          # scene prim extraction
├── Alhakami_limb.py             # Alhakami limb hardware interface
├── blackjack_interface.py       # Blackjack environment interface
├── blackjack_wrapper.py         # Gymnasium wrapper for Blackjack
├── blackjack_modified_goal.py   # modified Blackjack environment
├── bluerov_interface.py         # BlueROV2 interface (pymavlink)
├── dingo_ros2_interface.py      # Dingo ROS 2 interface
├── isaac_sim_interface.py       # NVIDIA Isaac Sim interface
├── image_upscale.py             # camera image super-resolution
├── parse_robot_description.py   # robot description parser
├── color_print.py               # terminal output utilities
├── configs/                     # Hydra configuration files
├── tools/                       # scene generation and verification scripts
├── tests/                       # unit and integration tests
├── docs/                        # audit, behaviour changes, pilot throughput
├── prompts/                     # prompt templates and per-robot prompts
└── robots/                      # robot description files
```

## Tests

```bash
python -m pytest tests/
```

## Installation

```bash
pip install -r requirements.txt
```

The Alhakami et al. Limb interface additionally requires the brain package, which must be installed manually.

Required environment variables:
- `OPENAI_API_KEY` -- for the ChatGPT backbones (the default)
- `HF_API_TOKEN` -- only for the local Llama/Qwen backbones

Platform-specific dependencies not included in `requirements.txt`:
- **Dingo ROS 2**: requires a ROS 2 installation with `rclpy`, `geometry_msgs`, and `sensor_msgs`
- **Isaac Sim**: requires `pip install isaacsim`
- **TensorRT Edge-LLM**: requires `pip install 'tensorrt-edgellm[server]'`
- **ollama**: requires a running [ollama](https://ollama.com/) instance with the model pulled
- **BlueROV2**: requires `ffmpeg` as a system package (camera stream decoding)

`usd-core` (included in `requirements.txt`) is used for offline batched-scene generation and its tests.

## Usage

Experiments are launched via Hydra:

```bash
python run.py --config-name <config>
```

where `<config>` is one of the YAML files in `configs/` (without the `.yaml` extension). For example:

```bash
python run.py --config-name Dingo_simulation
python run.py --config-name Alhakami_limb
python run.py --config-name BlueROV
python run.py --config-name Blackjack42
```

Any config value can be overridden on the command line via Hydra, e.g.:

```bash
python run.py --config-name Dingo_simulation max_instructions=10 persistent_memory=true
```

## Configuration

The key options in `configs/base.yaml` (overridable per robot config or on the command line):

- `model` -- LLM/VLM backbone: `ChatGPT` (gpt-4.1), `ChatGPT55` (gpt-5.5), `ChatGPT56Sol` (gpt-5.6-sol, default), `Llama11B`, `Llama11B_FP8`, `Qwen27B`, `TensorRTQwen27B`, `OllamaQwen27B`, `MockLLM`, `MockVLM`
- `save_logs` -- per-run JSONL log, step images, action history, and outcome CSV (default `True`)
- `debug` -- per-step debug image saves and prints (default `True`)
- `use_memory` -- ablation switch; `False` keeps no environment memory at all (default `True`)
- `use_registry`, `use_action_history`, `use_previous_reasoning` -- fine-grained ablation switches (default `True`)
- `persistent_memory` -- persist the landmark memory across runs in `memory/<interface>.json`; override the path with `memory_file` (default `False`)
- `n_monitor_runs` -- samples per monitor per step, aggregated via meta-analysis (default 1)
- `max_parallel_monitors` -- cap on concurrent monitor queries (default: all monitors)
- `parse_mode` -- `"strict"` (exact action match) or `"legacy"` (last-token heuristic) (default `"strict"`)
- `task.type` -- task type: `visual_approach`, `station_keeping`, `moving_target_following`, `path_following`
- `batch.enabled`, `batch.k` -- enable batched lockstep episodes with K robots
- `perturbations.enabled` -- enable the perturbation injection framework
- `mode` -- run mode: `episode` (default), `mindstorm_random`, `probe`, `noise_floor`
- `action_readout.enabled` -- compute per-step action probability distributions (default `False`)
- `result_dir` -- results directory for a case (default `results/<interface>`)

## Run Outputs

- `results/<case>/` -- final stitched camera snapshots per run and `mindstorm_run_log.csv` with one row per run (steps, outcome: `completed` / `max_instructions` / `timeout`, elapsed time)
- `logs/<timestamp>/` -- one directory per run when `save_logs` is on: `run.jsonl` (per-step commands, results, monitor responses, controller reasoning, memory snapshots), `iter_NNN.png` step images, and `action_history.txt`
- `memory/<interface>.json` -- the landmark registry, when `persistent_memory` is enabled
- `outputs/<date>/<time>/` -- Hydra's record of each run's exact config and log

## Citation

```bibtex
@article{ashley2025racas,
  title={RACAS: Controlling Diverse Robots With a Single Agentic System},
  author={Ashley, Dylan R. and Przepi{\'o}ra, Jan and Chen, Yimeng and Abualsaud, Ali and Yesmagambet, Nurzhan and Park, Shinkyu and Feron, Eric and Schmidhuber, J{\"u}rgen},
  journal={arXiv preprint arXiv:2603.05621},
  year={2025}
}
```
