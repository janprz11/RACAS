# RACAS: Controlling Diverse Robots With a Single Agentic System

This repository contains the source code for the RACAS framework described in [our paper](https://arxiv.org/abs/2603.05621).

RACAS is a cooperative agentic architecture in which three LLM/VLM-based modules (Monitors, a Controller, and a Memory Curator) communicate exclusively through natural language to provide closed-loop robot control. The system eliminates the need for retraining when moving between different robot embodiments, requiring only descriptions of robots, action definitions, and task specifications. Per control step, the camera Monitors are queried in parallel, and the Memory Curator maintains a structured landmark registry (objects, inter-object spatial relations, and recency) that is updated in the background while the robot executes the chosen command.

## Supported Platforms

The system has been validated across structurally diverse platforms:

- **Alhakami et al. Limb** -- a multi-jointed robotic limb
- **Clearpath Dingo** -- a wheeled ground robot (ROS 2 and NVIDIA Isaac Sim)
- **BlueROV2** -- an underwater vehicle
- **Blackjack** -- a Gymnasium card game environment used for ablation studies

## Project Structure

```
.
├── run.py                       # main entry point
├── mindstorm.py                 # MINDSTORM algorithm implementation
├── backbone.py                  # LLM/VLM backbone wrappers
├── landmark_memory.py           # landmark registry for environment memory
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
├── plot_combined_boxplot.py     # steps-per-episode box plot across experiments
├── analyze_sim_traces.py        # mechanistic statistics from the simulation run traces
├── configs/                     # Hydra configuration files
├── prompts/                     # prompt templates and per-robot prompts
└── robots/                      # robot description files
```

## Installation

```bash
pip install -r requirements.txt
```

The Alhakami et al. Limb interface additionally requires the brain package, which must be installed manually.

Required environment variables:
- `OPENAI_API_KEY` -- for the ChatGPT backbones (the default)
- `HF_API_TOKEN` -- only for the local Llama backbones

Platform-specific dependencies not included in `requirements.txt`:
- **Dingo ROS 2**: requires a ROS 2 installation with `rclpy`, `geometry_msgs`, and `sensor_msgs`
- **Isaac Sim**: requires NVIDIA Isaac Sim with its Python environment
- **BlueROV2**: requires `ffmpeg` as a system package (camera stream decoding)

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

- `model` -- LLM/VLM backbone: `ChatGPT` (gpt-4.1), `ChatGPT55` (gpt-5.5), `ChatGPT56Sol` (gpt-5.6-sol, default), `Llama11B`, or `Llama11B_FP8`
- `save_logs` -- per-run JSONL log, step images, action history, and outcome CSV (default `True`)
- `debug` -- per-step debug image saves and prints (default `True`)
- `use_memory` -- ablation switch; `False` keeps no environment memory at all (default `True`)
- `persistent_memory` -- persist the landmark memory across runs in `memory/<interface>.json`; override the path with `memory_file` (default `False`)
- `n_monitor_runs` -- samples per monitor per step, aggregated via meta-analysis (default 1)
- `max_parallel_monitors` -- cap on concurrent monitor queries (default: all monitors)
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
