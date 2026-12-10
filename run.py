#!/usr/bin/env python
# -*- coding: ascii -*-

from collections.abc import Callable
from color_print import cprint, BLUE, GRAY, YELLOW
from config_utils import save_run_metadata, validate_config
import csv
from datetime import datetime
import hydra
from image_upscale import (
    load_model,
    upscale_image,
    MODEL_4X,
    MODEL_2X,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
)
import json
import logging
from mindstorm import Mindstorm
import numpy as np
from omegaconf import DictConfig, OmegaConf
import openai
import os
from PIL import Image
import pyapriltags
import random
import re
import signal
from step_log import StepRecord, EpisodeSummary, StepLogger
import subprocess
from tasks import make_task, _collides_with_zones
import time
from typing import Any
import urllib.error
import warnings

TAG_ID = 29

# silence noisy third-party loggers only; project logging is controlled by
# the log_level config in main()
logging.basicConfig(level=logging.WARNING)
for name in (
    "openai",
    "openai._base_client",
    "httpx",
    "httpcore",
    "brain",
    "brain.brain_buffer",
    "brain.brain_interface",
    "brain.brain_receiver",
    "brain.__main__",
    "routing_utilities",
    "routing_utilities.router",
    "routing_utilities.arbitrator",
    "routing_utilities.test_service",
    "transformers",
):
    logging.getLogger(name).setLevel(logging.CRITICAL)
    logging.getLogger(name).disabled = True
warnings.filterwarnings("ignore")


# API failures that are worth waiting out: the SDK already retries these a
# few times with short backoff, but an outage can outlast that, so the run
# loop adds a slower outer retry rather than losing the whole run
_TRANSIENT_API_ERRORS = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
    openai.RateLimitError,
    urllib.error.URLError,      # TensorRT / local server timeouts
    ConnectionError,            # connection refused / reset
    RuntimeError,               # TensorRT "returned no content"
    TimeoutError,               # bare socket timeout (not wrapped by urllib)
)


def call_with_api_retry(fn: Callable[[], Any], attempts: int, delay: float) -> Any:
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except _TRANSIENT_API_ERRORS as e:
            # 413 means the payload is too large; retrying will not help
            if isinstance(e, urllib.error.HTTPError) and e.code == 413:
                raise
            if attempt >= attempts:
                raise
            # M8: log every API retry for determinism audit
            logging.getLogger(__name__).warning(
                "API retry %d/%d: %s: %s",
                attempt, attempts, type(e).__name__, str(e)[:200],
            )
            cprint(
                f"Model API call failed ({type(e).__name__}: {str(e)[:200]}); "
                f"retrying step in {delay:.0f}s (attempt {attempt}/{attempts})",
                color=YELLOW,
            )
            time.sleep(delay)


class Brain:

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.current_images = dict()

        self.at_detector = pyapriltags.Detector(families="tag16h5", quad_decimate=1.0)

        # R11b: when batched mode is active, run_batched() creates its own
        # BatchedIsaacSimInterface -- skip creating the regular interface here
        # to avoid starting two SimulationApp instances.
        batch_cfg = self.config.get("batch", {}) or {}
        self._batched = (
            batch_cfg.get("enabled", False)
            and int(batch_cfg.get("k", 1)) > 1
        )
        if self._batched:
            print("Initializing Brain in BATCHED ISAAC SIM mode (R11b)")
            self.interface = None
            return

        # instantiate the robot interface based on config
        interface_name = self.config.get("interface")
        if interface_name == "alhakami_limb":
            print("Initializing Brain in ALHAKAMI LIMB mode")
            from interfaces.Alhakami_limb import AlhakamLimbInterface

            self.interface = AlhakamLimbInterface(config)
        elif interface_name == "blackjack":
            print("Initializing Brain in BLACKJACK mode")
            from blackjack.blackjack_interface import BlackjackInterface

            self.interface = BlackjackInterface(config)
        elif interface_name == "bluerov":
            print("Initializing Brain in BLUEROV mode")
            from interfaces.bluerov_interface import BlueROVInterface

            self.interface = BlueROVInterface(config)
        elif interface_name == "dingo_ros2":
            print("Initializing Brain in DINGO ROS2 mode")
            from interfaces.dingo_ros2_interface import DingoROS2Interface

            self.interface = DingoROS2Interface(config)
        elif interface_name == "isaac_sim":
            print("Initializing Brain in ISAAC SIM mode")
            from interfaces.isaac_sim_interface import IsaacSimInterface

            self.interface = IsaacSimInterface(config)
        else:
            raise ValueError(
                f"Unknown interface: {interface_name}. " "Set 'interface' in config."
            )

    def _append_jsonl(self, jsonl_path: str, entry: dict[str, Any]) -> None:
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _append_run_log(
        self,
        run_log_file: str,
        steps: int,
        outcome: str,
        elapsed: float,
        april_tag_seen: bool,
    ) -> None:
        # append one outcome row to the per-case csv, creating it on first use
        csv_log_dir = os.path.dirname(run_log_file)
        if csv_log_dir:
            os.makedirs(csv_log_dir, exist_ok=True)
        file_exists = os.path.isfile(run_log_file)
        with open(run_log_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(
                    ["timestamp", "steps", "outcome", "elapsed_s", "april_tag_seen"]
                )
            writer.writerow(
                [
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    steps,
                    outcome,
                    f"{elapsed:.1f}",
                    april_tag_seen,
                ]
            )
        cprint(
            f"Run log appended to {run_log_file}: {steps} steps, {outcome}, "
            f"april_tag_seen={april_tag_seen}",
            color=GRAY,
        )

    def _can_see_tag(self) -> bool:
        # stitch camera images and detect april tags in the grayscale frame
        self.update_images()
        stitched_img = self.stitch_images(upscale=False)

        if self.config.get("debug", True):
            stitched_img.save("debug_stitched_image.png")
            cprint("Saved stitched image to debug_stitched_image.png", color=GRAY)

        grayscale_img = stitched_img.convert("L")
        tags = self.at_detector.detect(
            np.asarray(grayscale_img),
            estimate_tag_pose=False,
            camera_params=None,
            tag_size=None,
        )
        return TAG_ID in [tag.tag_id for tag in tags]

    def _create_run_log_dir(self) -> tuple[str, str]:
        # per-run directory for the JSONL log and the per-step images
        run_timestamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
        run_log_dir = os.path.join(
            "logs", run_timestamp + self.config.get("log_suffix", "")
        )
        os.makedirs(run_log_dir, exist_ok=True)
        jsonl_path = os.path.join(run_log_dir, "run.jsonl")
        cprint(f"JSONL run log: {jsonl_path}", color=GRAY, flush=True)

        # R1: save resolved config, git info, prompt hashes, library versions
        save_run_metadata(run_log_dir, self.config)

        return run_log_dir, jsonl_path

    def _flush_memory(self, mindstorm: Mindstorm) -> None:
        # flush queued background memory updates last: this can take a while
        # (it waits on pending curator LLM calls), so all log/result files
        # are already safely on disk if the user interrupts again
        try:
            mindstorm.close()
        except KeyboardInterrupt:
            cprint(
                "Memory flush interrupted; skipping remaining memory updates",
                color=GRAY,
                flush=True,
            )

    def _get_upscale_models(self) -> tuple[Any, Any, Any, Any]:
        # lazily load and cache the super-resolution models
        if not hasattr(self, "_upscale_models"):
            sr_device = self.config.get("upscale_device", "cuda:1")
            model_4x, processor_4x = load_model(MODEL_4X, device=sr_device)
            model_2x, processor_2x = load_model(MODEL_2X, device=sr_device)
            self._upscale_models = (
                model_4x,
                processor_4x,
                model_2x,
                processor_2x,
            )
        return self._upscale_models

    def _save_final_images(self, result_dir: str, prefix: str) -> None:
        # save the final stitched images under the next free run number
        os.makedirs(result_dir, exist_ok=True)
        indices = [
            int(m.group(1))
            for f in os.listdir(result_dir)
            if (m := re.match(rf"{prefix}_(\d+)", f))
        ]
        run_number = max(indices, default=0) + 1
        raw_path = os.path.join(result_dir, f"{prefix}_{run_number}.png")
        self.stitch_images(upscale=False).save(raw_path)
        cprint(f"Saved raw stitched image to {raw_path}", color=GRAY)
        # the upscaled variant only differs when upscaling is actually enabled
        if self._upscale_enabled():
            upscaled_path = os.path.join(
                result_dir, f"{prefix}_{run_number}_upscaled.png"
            )
            self.stitch_images(upscale=True).save(upscaled_path)
            cprint(f"Saved upscaled stitched image to {upscaled_path}", color=GRAY)

    def _upscale_enabled(self) -> bool:
        # isaac sim renders at full resolution, so its frames are never upscaled
        return (
            self.config.get("upscale_images", False)
            and self.config.get("interface") != "isaac_sim"
        )

    def _write_jsonl_summary(self, jsonl_path: str, summary: dict[str, Any]) -> None:
        self._append_jsonl(jsonl_path, {"type": "summary", **summary})
        cprint(f"JSONL run log finalised: {jsonl_path}", color=GRAY, flush=True)

    def close(self) -> None:
        if self.interface is not None:
            self.interface.close()

    def run_mindstorm(self) -> None:
        # R13/R15: mode dispatch -- probe and noise_floor modes bypass
        # the normal episode loop entirely
        run_mode = self.config.get("mode", "episode")
        if run_mode == "probe":
            from study.policy_probe import run_probe
            mindstorm = Mindstorm(self.config)
            result = run_probe(
                self.config, mindstorm,
                interface=self.interface,
            )
            cprint(
                f"R13 probe complete: {result['points_completed']} points, "
                f"log_dir={result['log_dir']}",
                color=CYAN, flush=True,
            )
            mindstorm.close()
            return
        if run_mode == "noise_floor":
            from study.noise_floor import run_noise_floor
            mindstorm = Mindstorm(self.config)
            result = run_noise_floor(
                self.config, mindstorm,
                interface=self.interface,
            )
            cprint(
                f"R15 noise-floor complete: "
                f"{result['variability'].get('n_repetitions', 0)} reps, "
                f"log_dir={result['log_dir']}",
                color=CYAN, flush=True,
            )
            mindstorm.close()
            return

        # R11b: dispatch to batched mode if configured
        batch_cfg = self.config.get("batch", {}) or {}
        if batch_cfg.get("enabled", False) and int(batch_cfg.get("k", 1)) > 1:
            self.run_batched()
            return

        # initialize mindstorm and create per-run log directory
        mindstorm = Mindstorm(self.config)

        global_step = 0
        step_counts = list()
        start_time = time.time()

        # resolve episode seed before creating log dir so resolved_config
        # captures the actual seed used
        base_seed = self.config.get("episode_seed", None)
        if base_seed is None:
            base_seed = random.randint(0, 2**31 - 1)
            self.config["episode_seed"] = base_seed  # log actual seed

        # create per-run JSONL log directory
        save_logs = self.config.get("save_logs", False)
        run_log_dir = None
        jsonl_path = None
        step_logger = None
        if save_logs:
            run_log_dir, jsonl_path = self._create_run_log_dir()
            run_id = os.path.basename(run_log_dir)
            step_logger = StepLogger(run_log_dir, run_id)

        debug = self.config.get("debug", True)

        # R9: task abstraction (optional; when configured, the task owns
        # initial-condition sampling, success testing, and termination)
        task = make_task(self.config)
        if task is not None:
            # tell the interface to skip its inline completion checks
            if hasattr(self.interface, "_external_task"):
                self.interface._external_task = True
        _task_info: dict[str, Any] | None = None

        # R9: multi-episode support -- when a task is configured we can run
        # multiple episodes with sampled initial conditions.  When no task is
        # present, num_episodes defaults to 1 for backward compatibility.
        num_episodes = self.config.get("num_episodes", 1) if task is not None else 1

        # main control loop; runs until task completes, runtime expires, or
        # the operator stops the run with Ctrl+C (the intended way to end
        # runs whose completion is judged by a human)
        interrupted = False
        try:
            while (
                not self.interface.task_completed
                and time.time() - start_time < 60 * self.config["runtime"]
            ):

                global_step += 1

                # update images and create debug stitched image before mindstorm decision
                self.update_images()
                if debug or save_logs:
                    stitched_img = self.stitch_images()
                if debug:
                    stitched_img.save("debug_stitched_image.png")
                    cprint(
                        "Updated debug_stitched_image.png before mindstorm decision",
                        color=GRAY,
                    )

                # save log image immediately so it is on disk even if the program is interrupted
                if save_logs:
                    _ts = datetime.now().strftime("%Y%m%dT%H%M%S")
                    iter_image_name = f"iter_{global_step:03d}_{_ts}.png"
                    stitched_img.save(os.path.join(run_log_dir, iter_image_name))

                mindstorm.set_simulation_images(self.current_images)

                # update robot position string and run the mindstorm pipeline
                get_pos = getattr(self.interface, "get_robot_position_str", None)
                if get_pos is not None:
                    mindstorm.robot_position_str = get_pos()

                # retrying a whole step is safe: nothing is recorded until
                # the controller has produced its final command
                try:
                    _t0 = time.time()
                    response = call_with_api_retry(
                        mindstorm,
                        attempts=self.config.get("api_retry_attempts", 5),
                        delay=self.config.get("api_retry_delay", 60),
                    )
                    # R7: record inference wall time on the interface for
                    # scaled_latency delay mode
                    _inference_wall_s = time.time() - _t0
                    if hasattr(self.interface, "_last_inference_wall_s"):
                        self.interface._last_inference_wall_s = _inference_wall_s
                except ValueError as e:
                    # M7: parse_failure from strict mode -- terminate the
                    # episode instead of crashing the whole run
                    if "parse_failure" in str(e):
                        cprint(
                            f"[PARSE] Episode terminated: {e}",
                            color=YELLOW,
                            flush=True,
                        )
                        self.interface.task_completed = True
                        self.interface.completion_reason = "parse_failure"
                        break
                    raise

                # M7: in strict mode the action is already validated;
                # in legacy mode fall back to last-token extraction
                parse_status = getattr(mindstorm, "last_interaction", {}).get(
                    "parse_status", "ok"
                )
                if parse_status in ("ok", "legacy_fallback") or parse_status.startswith("reask_"):
                    command = response
                else:
                    command = response

                # legacy fallback: if parse_mode is legacy, the response
                # may contain extra text so extract last token
                if self.config.get("parse_mode", "strict") == "legacy":
                    tokens = response.split()
                    if not tokens:
                        raise ValueError(
                            f"Controller returned an empty command: {response!r}"
                        )
                    command = tokens[-1]

                result = self.interface.execute_command(command)

                # R7: apply inference delay (sim evolves during modelled
                # inference time for moving targets / disturbances)
                apply_delay = getattr(
                    self.interface, "_apply_inference_delay", None
                )
                if apply_delay is not None:
                    apply_delay()

                # R9: task-level success/termination check
                if task is not None:
                    get_gt = getattr(
                        self.interface, "get_ground_truth", None
                    )
                    if get_gt is not None:
                        gt = get_gt()
                        _task_info = task.step(gt)
                        if _task_info["is_terminated"]:
                            self.interface.task_completed = True
                            self.interface.completion_reason = (
                                _task_info["termination_reason"]
                            )

                mindstorm.record_action_result(result)

                # forward pending interface events to mindstorm memory;
                # capture the list first for R5 logging
                pending_events: list[dict] = []
                get_events = getattr(self.interface, "get_pending_events", None)
                if get_events is not None:
                    pending_events = list(get_events())
                    for event in pending_events:
                        mindstorm.update_memory_with_event(event)

                # write iteration data to the JSONL run log
                if save_logs:
                    # legacy run.jsonl entry (kept for backward compat)
                    entry = {
                        "iteration": global_step,
                        "timestamp": datetime.now().isoformat(),
                        "command": command,
                        "execution_result": result if result else "Command executed",
                        "image": iter_image_name,
                    }
                    # R7: frame counts per category
                    get_fc = getattr(
                        self.interface, "get_frame_counts", None
                    )
                    if get_fc is not None:
                        entry["frame_counts"] = get_fc()
                    # R10: physical action magnitude
                    mag = getattr(
                        self.interface, "_last_action_magnitude", None
                    )
                    if mag is not None:
                        entry["action_magnitude"] = mag
                    # R9: task-relative coordinates
                    if _task_info is not None:
                        entry["task"] = _task_info
                    entry.update(mindstorm.last_interaction)
                    self._append_jsonl(jsonl_path, entry)

                    # R5: structured step record
                    li = mindstorm.last_interaction
                    rec = StepRecord(run_id, global_step)
                    rec.set("inference_wall_s", _inference_wall_s)

                    rec.set_agent_inputs(
                        proprioceptive_state=mindstorm.robot_position_str,
                        visual_query=li.get("monitor_prompt"),
                        image_refs=[iter_image_name],
                        monitor_descriptions=li.get("monitor_responses"),
                        previous_reasoning=li.get("previous_reasoning"),
                        rendered_history=mindstorm._render_react_history(),
                        rendered_registry=li.get("environment_memory"),
                        registry_version=li.get("registry_version"),
                    )
                    rec.set("system_prompt_hash", li.get("system_prompt_hash"))

                    rec.set_agent_outputs(
                        raw_responses={"controller": li.get("full_response")},
                        think_content=li.get("thinking_content"),
                        parsed_action=li.get("command"),
                        action_distribution=li.get("action_distribution"),
                        parse_status=li.get("parse_status"),
                    )
                    if li.get("action_distribution_detail"):
                        rec.set("action_distribution_detail",
                                li["action_distribution_detail"])

                    rec.set_execution(
                        hal_command=command,
                        action_magnitudes=getattr(
                            self.interface, "_last_action_magnitude", None
                        ),
                        before_pose=getattr(
                            self.interface, "_last_before_pose", None
                        ),
                        after_pose=getattr(
                            self.interface, "_last_after_pose", None
                        ),
                        executed_result=result if result else "Command executed",
                    )

                    # ground truth (only for interfaces that support it)
                    get_gt_log = getattr(
                        self.interface, "get_ground_truth", None
                    )
                    if get_gt_log is not None:
                        gt_log = get_gt_log()
                        rec.set_ground_truth(
                            robot_pose=gt_log.get("robot_pose"),
                            robot_velocity=gt_log.get("robot_velocity"),
                            settle_status=gt_log.get("settle_status"),
                            target_pose=gt_log.get("target_pose"),
                            landmark_poses=gt_log.get("landmark_poses"),
                        )
                        rec.set(
                            "collision_detected",
                            gt_log.get("collision_detected", False),
                        )

                    rec.set_state(
                        registry_snapshot=mindstorm.landmark_memory.to_dict(),
                        curator_delta=getattr(
                            mindstorm, "_last_curator_delta", None
                        ),
                        curator_merge_result=(
                            str(mindstorm._last_curator_result)
                            if getattr(mindstorm, "_last_curator_result", None)
                            else None
                        ),
                        curator_start_time=getattr(
                            mindstorm, "_last_curator_start", None
                        ),
                        curator_end_time=getattr(
                            mindstorm, "_last_curator_end", None
                        ),
                    )

                    rec.set_events(perturbations=pending_events)

                    # custom fields: frame counts, action magnitude, task
                    if get_fc is not None:
                        rec.set("frame_counts", get_fc())
                    if mag is not None:
                        rec.set("action_magnitude", mag)
                    if _task_info is not None:
                        rec.set("task", _task_info)
                    rec.set(
                        "action_history",
                        list(mindstorm._action_history),
                    )

                    step_logger.write_step(rec)

                    # rewrite the action history and step count every step so
                    # they survive even a hard kill (SIGKILL) of the process
                    with open(
                        os.path.join(run_log_dir, "action_history.txt"), "w"
                    ) as f:
                        f.write(mindstorm._render_react_history())
                    if self.config["save_step_counts"]:
                        np.save(
                            os.path.join(run_log_dir, "step_counts.npy"),
                            [global_step],
                        )

                if self.interface.task_completed:
                    reason = getattr(self.interface, "completion_reason", None)
                    logging.info(
                        "Task completion detected"
                        + (f" ({reason})" if reason else "")
                        + " - terminating program"
                    )
                    break

                time.sleep(self.config.get("sleep", 0))
        except KeyboardInterrupt:
            interrupted = True
            cprint(
                "Run interrupted by user - finalising logs and results...",
                color=GRAY,
                flush=True,
            )
        except BaseException:
            # unexpected crash: still flush memory, then propagate
            mindstorm.close()
            raise

        # write the plain action history for quick inspection
        if save_logs:
            history_path = os.path.join(run_log_dir, "action_history.txt")
            with open(history_path, "w") as f:
                f.write(mindstorm._render_react_history())
            cprint(f"Action history written to {history_path}", color=GRAY)

        # write distance log if interface supports it
        if save_logs:
            write_dist = getattr(self.interface, "write_distance_log", None)
            if write_dist is not None:
                log_file = self.config.get("distance_log_file", None)
                if log_file is None:
                    log_file = f"distance_log{self.config.get('log_suffix', '')}.csv"
                write_dist(log_file, self.config.get("max_instructions", 25))

        # check for april tag in camera frames when task completes
        april_tag_seen = False
        if self.interface.task_completed:
            try:
                april_tag_seen = self._can_see_tag()
                logging.info(f"AprilTag detection result: {april_tag_seen}")
                cprint(f"AprilTag detected: {april_tag_seen}", color=BLUE)
            except Exception as e:
                logging.warning(f"AprilTag detection failed: {e}")
                cprint(f"AprilTag detection failed: {e}", color=GRAY)

        # log run outcome to csv; interfaces may distinguish why they
        # completed (e.g. isaac_sim: "completed" vs "max_instructions")
        elapsed = time.time() - start_time
        if self.interface.task_completed:
            outcome = getattr(self.interface, "completion_reason", None) or "completed"
        elif interrupted:
            outcome = "interrupted"
        else:
            outcome = "timeout"

        # M4: log initial state for episode independence verification
        if save_logs:
            initial_state = {
                "type": "initial_state",
                "M_0": mindstorm.landmark_memory.to_dict() if hasattr(mindstorm, '_initial_registry') else {},
                "H_0": mindstorm._initial_history if hasattr(mindstorm, '_initial_history') else [],
                "R_0": mindstorm._initial_reasoning if hasattr(mindstorm, '_initial_reasoning') else "",
            }
            # prepend to the JSONL log (write a separate file since JSONL
            # is append-only and we want this at the top)
            initial_state_path = os.path.join(run_log_dir, "initial_state.json")
            with open(initial_state_path, "w") as f:
                json.dump(initial_state, f, indent=2)

        # per-case results directory (override with 'result_dir' in config)
        result_dir = self.config.get(
            "result_dir", os.path.join("results", self.config["interface"])
        )

        if save_logs:
            run_log_file = self.config.get(
                "run_log_file",
                os.path.join(result_dir, "mindstorm_run_log.csv"),
            )
            self._append_run_log(
                run_log_file, global_step, outcome, elapsed, april_tag_seen
            )
            self._write_jsonl_summary(
                jsonl_path,
                {
                    "total_iterations": global_step,
                    "outcome": outcome,
                    "elapsed_s": round(elapsed, 1),
                    "april_tag_seen": april_tag_seen,
                },
            )

            # R5: structured episode summary in steps.jsonl
            if step_logger is not None:
                step_logger.write_summary(EpisodeSummary(
                    run_id=run_id,
                    outcome=outcome,
                    termination_reason=outcome,
                    steps=global_step,
                    censored=(outcome in ("interrupted", "timeout")),
                    initial_state={
                        "M_0": (
                            mindstorm._initial_registry
                            if hasattr(mindstorm, "_initial_registry")
                            else {}
                        ),
                        "H_0": (
                            mindstorm._initial_history
                            if hasattr(mindstorm, "_initial_history")
                            else []
                        ),
                        "R_0": (
                            mindstorm._initial_reasoning
                            if hasattr(mindstorm, "_initial_reasoning")
                            else ""
                        ),
                    },
                ))

        self._save_final_images(result_dir, "debug_stitched_image_run")

        step_counts.append(global_step)
        if self.config["save_step_counts"]:
            outfile = self.config.get("step_counts_outfile") or os.path.join(
                run_log_dir or ".", "step_counts.npy"
            )
            np.save(outfile, step_counts)
            cprint(f"Step counts saved to {outfile}", color=GRAY)

        self._flush_memory(mindstorm)

    def run_batched(self) -> None:
        # R11b: lockstep batched episodes with K parallel robot slots
        from interfaces.batched_sim import BatchedIsaacSimInterface

        batch_cfg = self.config.get("batch", {}) or {}
        K = int(batch_cfg.get("k", 1))
        recycle = batch_cfg.get("recycle_episodes", True)

        cprint(f"R11b: starting batched run with K={K}", color=BLUE, flush=True)

        # create batched interface (replaces self.interface for this run)
        interface = BatchedIsaacSimInterface(self.config)
        interface.warmup()

        # extract obstacle zones for spawn collision avoidance
        obstacle_zones = interface.get_obstacle_zones(slot_id=0)
        cprint(
            f"R11b: {len(obstacle_zones)} obstacle exclusion zones loaded",
            color=BLUE, flush=True,
        )

        # add target as an exclusion zone so robot doesn't spawn too close
        task_cfg = self.config.get("task", {}) or {}
        ic_cfg = task_cfg.get("initial_conditions", {}) or {}
        min_spawn_dist = float(ic_cfg.get("min_spawn_distance", 0.0))
        if min_spawn_dist > 0:
            gt0 = interface.get_ground_truth(slot_id=0)
            tp = (gt0 or {}).get("target_pose")
            if tp is not None:
                tpos = tp["position"]
                slot_spacing = float(
                    (self.config.get("batch", {}) or {}).get("slot_spacing", 100.0)
                )
                local_tx = tpos["x"] - slot_spacing * 0  # slot 0, offset is 0
                obstacle_zones.append({
                    "x": local_tx,
                    "y": tpos["y"],
                    "size_x": min_spawn_dist * 2,
                    "size_y": min_spawn_dist * 2,
                })

        # create K independent Mindstorm agents and tasks
        agents = [Mindstorm(self.config) for _ in range(K)]
        task = make_task(self.config)
        tasks = [make_task(self.config) for _ in range(K)] if task is not None else [None] * K
        if task is not None:
            for slot_tasks in tasks:
                if slot_tasks is not None:
                    slot_tasks._external_task = True

        base_seed = self.config.get("episode_seed", None)
        if base_seed is None:
            base_seed = random.randint(0, 2**31 - 1)
            self.config["episode_seed"] = base_seed  # log actual seed
        num_episodes = self.config.get("num_episodes", 1) if task is not None else 1
        save_logs = self.config.get("save_logs", False)
        debug = self.config.get("debug", True)
        start_time = time.time()

        # create per-run log directory
        run_log_dir = None
        slot_log_dirs: dict[int, str] = {}
        slot_jsonl_paths: dict[int, str] = {}
        slot_step_loggers: dict[int, StepLogger] = {}
        if save_logs:
            run_log_dir, _ = self._create_run_log_dir()
            run_id = os.path.basename(run_log_dir)
            # persist obstacle zones for post-hoc verification
            zones_path = os.path.join(run_log_dir, "obstacle_zones.json")
            with open(zones_path, "w") as f:
                json.dump(obstacle_zones, f, indent=2)
            cprint(f"R11b: obstacle zones -> {zones_path}", color=GRAY, flush=True)
            def _init_slot_log(slot_id: int, episode_num: int) -> None:
                # create a fresh log directory for slot_id's episode
                slot_dir = os.path.join(
                    run_log_dir, f"slot_{slot_id}_ep{episode_num}"
                )
                os.makedirs(slot_dir, exist_ok=True)
                slot_log_dirs[slot_id] = slot_dir
                slot_jsonl_paths[slot_id] = os.path.join(
                    slot_dir, "steps.jsonl"
                )
                slot_step_loggers[slot_id] = StepLogger(
                    slot_dir,
                    f"{run_id}_slot{slot_id}_ep{episode_num}",
                )

            for i in range(K):
                _init_slot_log(i, 1)

        # sample initial conditions and reset all slots
        slot_episode_count = [0] * K
        slot_episode_seeds: list[int] = [0] * K
        slot_step_counts: list[list[int]] = [[] for _ in range(K)]

        _MAX_SPAWN_RETRIES = 10

        # Read spawn bounds for post-settle validation
        _ic_cfg = (self.config.get("task", {}) or {}).get(
            "initial_conditions", {}
        ) or {}
        _x_min = float(_ic_cfg.get("robot_x_min", -7.5))
        _x_max = float(_ic_cfg.get("robot_x_max", 8.0))
        _y_min = float(_ic_cfg.get("robot_y_min", -10.0))
        _y_max = float(_ic_cfg.get("robot_y_max", 16.5))
        _clearance = float(_ic_cfg.get("robot_clearance", 1.0))

        def _post_settle_ok(i: int) -> bool:
            # check if robot's actual position is in-bounds and clear
            gt = interface.get_ground_truth(i)
            actual = gt.get("robot_pose", {}).get("position", {})
            offset_x = interface.slots[i].origin_offset.get("x", 0.0)
            lx = actual.get("x", 0) - offset_x
            ly = actual.get("y", 0)
            if lx < _x_min or lx > _x_max or ly < _y_min or ly > _y_max:
                return False
            if _collides_with_zones(lx, ly, obstacle_zones, _clearance):
                return False
            return True

        def _reset_slot(i: int) -> None:
            slot_episode_count[i] += 1
            seed = base_seed + i + (slot_episode_count[i] - 1) * K
            slot_episode_seeds[i] = seed
            if tasks[i] is not None:
                tasks[i].reset()
                ic = tasks[i].sample_initial_conditions(
                    random.Random(seed),
                    exclusion_zones=obstacle_zones,
                )
                rp = ic.get("robot_pose")
                tp = ic.get("target_pose")
                if rp is not None:
                    # Random IC sampling -- spawn-retry loop to avoid
                    # out-of-bounds or obstacle collisions after settling.
                    for spawn_attempt in range(_MAX_SPAWN_RETRIES):
                        if spawn_attempt > 0:
                            ic = tasks[i].sample_initial_conditions(
                                random.Random(seed + spawn_attempt * 1000),
                                exclusion_zones=obstacle_zones,
                            )
                            rp = ic.get("robot_pose")
                            tp = ic.get("target_pose")
                        pos = rp.get("position", {})
                        cprint(
                            f"R11b: slot {i} spawn at "
                            f"({pos.get('x', 0):.2f}, {pos.get('y', 0):.2f})",
                            color=BLUE, flush=True,
                        )
                        interface.reset_state(
                            i,
                            robot_pose=rp,
                            target_pose=tp,
                        )
                        if _post_settle_ok(i):
                            gt = interface.get_ground_truth(i)
                            ap = gt.get("robot_pose", {}).get("position", {})
                            ox = interface.slots[i].origin_offset.get("x", 0.0)
                            cprint(
                                f"R11b: slot {i} settled at "
                                f"({ap.get('x',0) - ox:.2f}, {ap.get('y',0):.2f})",
                                color=BLUE, flush=True,
                            )
                            break
                        else:
                            gt = interface.get_ground_truth(i)
                            ap = gt.get("robot_pose", {}).get("position", {})
                            ox = interface.slots[i].origin_offset.get("x", 0.0)
                            cprint(
                                f"WARNING: slot {i} post-settle position "
                                f"({ap.get('x',0) - ox:.2f}, {ap.get('y',0):.2f}) "
                                f"out of bounds or in obstacle "
                                f"(attempt {spawn_attempt + 1}) --retrying",
                                color=YELLOW, flush=True,
                            )
                    else:
                        cprint(
                            f"WARNING: slot {i} failed all {_MAX_SPAWN_RETRIES} "
                            f"spawn attempts --using last position",
                            color=YELLOW, flush=True,
                        )
                else:
                    # Scene positions: reset physics without teleporting.
                    # The robot and target stay at their USD-preset poses.
                    cprint(
                        f"R11b: slot {i} using scene-preset position",
                        color=BLUE, flush=True,
                    )
                    interface.reset_state(i)
            else:
                interface.reset_state(i)
            agents[i].reset_state(registry_dict={}, step=0)

        for i in range(K):
            _reset_slot(i)

        active = set(range(K))
        global_steps = [0] * K
        interrupted = False

        def _to_local(pose: dict | None, slot_id: int) -> dict | None:
            # convert a world-frame pose dict to slot-local coordinates
            if pose is None:
                return None
            offset = interface.slots[slot_id].origin_offset
            local = dict(pose)
            if "position" in local:
                p = dict(local["position"])
                p["x"] = p["x"] - offset.get("x", 0.0)
                p["y"] = p["y"] - offset.get("y", 0.0)
                p["z"] = p["z"] - offset.get("z", 0.0)
                local["position"] = p
            return local

        _loop_iter = 0
        try:
            while (
                active
                and time.time() - start_time < 60 * self.config["runtime"]
            ):
                _loop_iter += 1
                _elapsed = time.time() - start_time
                _deadline = 60 * self.config["runtime"]
                cprint(
                    f"[DEBUG] loop iter {_loop_iter}: active={sorted(active)} "
                    f"elapsed={_elapsed:.0f}s/{_deadline:.0f}s",
                    color=GRAY, flush=True,
                )

                # R5: create step records early so wall_time spans the full step
                step_records: dict[int, StepRecord] = {}
                if save_logs and run_log_dir is not None:
                    for i in sorted(active):
                        step_records[i] = StepRecord(
                            f"{os.path.basename(run_log_dir)}_slot{i}",
                            global_steps[i] + 1,
                        )

                # 1. Capture: one render flush, read all K camera sets
                cprint("[DEBUG] 1. Capturing camera images...", color=GRAY, flush=True)
                all_images = interface.get_all_camera_images()
                cprint(f"[DEBUG] 1. Done, got {len(all_images)} slot image sets", color=GRAY, flush=True)

                # stitch and save per-slot debug images (mirrors non-batched runner)
                slot_image_paths: dict[int, str] = {}
                for i in sorted(active):
                    self.current_images = all_images[i]
                    if debug or save_logs:
                        stitched_img = self.stitch_images()
                    if debug:
                        if i in slot_log_dirs:
                            debug_path = os.path.join(slot_log_dirs[i], "debug_stitched_image.png")
                        else:
                            debug_path = f"debug_stitched_image_slot{i}.png"
                        stitched_img.save(debug_path)
                    if save_logs and i in slot_log_dirs:
                        _ts = datetime.now().strftime("%Y%m%dT%H%M%S")
                        iter_image_name = f"iter_{global_steps[i] + 1:03d}_{_ts}.png"
                        iter_path = os.path.join(slot_log_dirs[i], iter_image_name)
                        stitched_img.save(iter_path)
                        slot_image_paths[i] = iter_path

                for i in sorted(active):
                    agents[i].set_simulation_images(all_images[i])
                    agents[i].robot_position_str = (
                        interface.get_robot_position_str(i)
                    )

                # 2. Agent pipeline: serial over K slots
                cprint("[DEBUG] 2. Running agent pipeline...", color=GRAY, flush=True)
                responses: dict[int, str] = {}
                inference_times: dict[int, float] = {}
                for i in sorted(active):
                    global_steps[i] += 1
                    cprint(f"[DEBUG] 2. slot {i} step {global_steps[i]}: calling LLM...", color=GRAY, flush=True)
                    try:
                        _t0 = time.time()
                        resp = call_with_api_retry(
                            agents[i],
                            attempts=self.config.get("api_retry_attempts", 5),
                            delay=self.config.get("api_retry_delay", 60),
                        )
                        inference_times[i] = time.time() - _t0
                        responses[i] = resp
                        cprint(f"[DEBUG] 2. slot {i}: got response in {inference_times[i]:.1f}s: {resp!r:.80}", color=GRAY, flush=True)
                    except ValueError as e:
                        if "parse_failure" in str(e):
                            cprint(
                                f"[PARSE] slot {i} episode ending: {e}",
                                color=YELLOW, flush=True,
                            )
                            interface.slots[i].task_completed = True
                            interface.slots[i].completion_reason = "parse_failure"
                            # don't discard -- let the termination/recycle
                            # block below handle it like any other ending
                            continue
                        raise
                    # wait for this agent's background memory update before
                    # the next agent calls the LLM server, to avoid concurrent
                    # requests that cause timeouts on single-GPU inference
                    cprint(f"[DEBUG] 2. slot {i}: waiting for memory update...", color=GRAY, flush=True)
                    agents[i]._wait_for_memory_updates()
                    cprint(f"[DEBUG] 2. slot {i}: memory update done", color=GRAY, flush=True)

                # 3. Execute: serial over K slots
                cprint("[DEBUG] 3. Executing commands...", color=GRAY, flush=True)
                exec_times: dict[int, float] = {}
                slot_task_infos: dict[int, dict | None] = {}
                for i in sorted(active):
                    if i not in responses:
                        continue
                    command = responses[i]
                    if self.config.get("parse_mode", "strict") == "legacy":
                        tokens = command.split()
                        if tokens:
                            command = tokens[-1]
                    _exec_t0 = time.time()
                    result = interface.execute_command(i, command)
                    exec_times[i] = time.time() - _exec_t0

                    # R7: inference delay
                    interface._last_inference_wall_s = inference_times.get(i)
                    interface.apply_inference_delay(i)

                    agents[i].record_action_result(result)

                    # 4. Task check per slot
                    _task_info = None
                    if tasks[i] is not None:
                        gt = interface.get_ground_truth(i)
                        _task_info = tasks[i].step(gt)
                    slot_task_infos[i] = _task_info

                    # 5. Logging per slot
                    if save_logs and i in slot_jsonl_paths:
                        li = agents[i].last_interaction
                        entry = {
                            "iteration": global_steps[i],
                            "slot_id": i,
                            "timestamp": datetime.now().isoformat(),
                            "command": responses[i],
                            "execution_result": result if result else "Command executed",
                        }
                        fc = interface.get_frame_counts(i)
                        if fc:
                            entry["frame_counts"] = fc
                        mag = interface.slots[i].last_action_magnitude
                        if mag is not None:
                            entry["action_magnitude"] = mag
                        if _task_info is not None:
                            entry["task"] = _task_info
                        entry["collision_detected"] = (
                            interface.slots[i].last_collision_detected
                        )
                        entry.update(li)
                        self._append_jsonl(slot_jsonl_paths[i], entry)

                        # R5: structured step record
                        rec = step_records[i]
                        rec.set("inference_wall_s", inference_times.get(i))
                        rec.set("slot_id", i)
                        # R5: per-module latencies
                        if i in inference_times:
                            rec._latencies["agent_pipeline_s"] = round(inference_times[i], 4)
                        if i in exec_times:
                            rec._latencies["execution_s"] = round(exec_times[i], 4)
                        rec.set_agent_inputs(
                            proprioceptive_state=agents[i].robot_position_str,
                            visual_query=li.get("monitor_prompt"),
                            image_refs=[slot_image_paths[i]] if i in slot_image_paths else [],
                            monitor_descriptions=li.get("monitor_responses"),
                            previous_reasoning=li.get("previous_reasoning"),
                            rendered_history=agents[i]._render_react_history(),
                            rendered_registry=li.get("environment_memory"),
                            registry_version=li.get("registry_version"),
                        )
                        rec.set("system_prompt_hash", li.get("system_prompt_hash"))
                        rec.set_agent_outputs(
                            raw_responses={"controller": li.get("full_response")},
                            think_content=li.get("thinking_content"),
                            parsed_action=li.get("command"),
                            action_distribution=li.get("action_distribution"),
                            parse_status=li.get("parse_status"),
                        )
                        # R5: token usage from controller backend
                        _usage = li.get("token_usage") or {}
                        if _usage:
                            rec.record_tokens(
                                "controller",
                                _usage.get("prompt_tokens", 0),
                                _usage.get("completion_tokens", 0),
                            )
                        rec.set_execution(
                            hal_command=responses[i],
                            action_magnitudes=mag,
                            before_pose=_to_local(interface.slots[i].last_before_pose, i),
                            after_pose=_to_local(interface.slots[i].last_after_pose, i),
                            executed_result=result if result else "Command executed",
                        )
                        gt_log = interface.get_ground_truth(i)
                        rec.set_ground_truth(
                            robot_pose=_to_local(gt_log.get("robot_pose"), i),
                            robot_velocity=gt_log.get("robot_velocity"),
                            settle_status=gt_log.get("settle_status"),
                            target_pose=_to_local(gt_log.get("target_pose"), i),
                            landmark_poses={
                                lbl: _to_local(lp, i)
                                for lbl, lp in (gt_log.get("landmark_poses") or {}).items()
                            },
                        )
                        rec.set(
                            "collision_detected",
                            gt_log.get("collision_detected", False),
                        )
                        rec.set_state(
                            registry_snapshot=agents[i].landmark_memory.to_dict(),
                            curator_delta=getattr(
                                agents[i], "_last_curator_delta", None
                            ),
                            curator_merge_result=(
                                str(agents[i]._last_curator_result)
                                if getattr(agents[i], "_last_curator_result", None)
                                else None
                            ),
                            curator_start_time=getattr(
                                agents[i], "_last_curator_start", None
                            ),
                            curator_end_time=getattr(
                                agents[i], "_last_curator_end", None
                            ),
                        )
                        if _task_info is not None:
                            rec.set("task", _task_info)
                        rec.set("action_history", list(agents[i]._action_history))
                        slot_step_loggers[i].write_step(rec)

                # 6. Check termination and recycle (all active slots,
                #    not just those with responses -- parse_failure slots
                #    need recycling too)
                _slots_to_discard: list[int] = []
                for i in sorted(active):
                    cprint(f"[DEBUG] 6. slot {i}: checking termination...", color=GRAY, flush=True)
                    terminated = False
                    _task_info_i = slot_task_infos.get(i)
                    if _task_info_i is not None and _task_info_i["is_terminated"]:
                        terminated = True
                    elif interface.slots[i].task_completed:
                        terminated = True

                    if not terminated:
                        continue

                    # determine termination reason
                    reason = (
                        _task_info_i.get("termination_reason", "completed")
                        if _task_info_i else
                        interface.slots[i].completion_reason or "completed"
                    )

                    slot_step_counts[i].append(global_steps[i])
                    cprint(
                        f"R11b: slot {i} episode {slot_episode_count[i]} "
                        f"done at step {global_steps[i]} ({reason})",
                        color=BLUE, flush=True,
                    )

                    # write episode summary
                    if save_logs and i in slot_step_loggers:
                        slot_step_loggers[i].write_summary(EpisodeSummary(
                            run_id=f"{os.path.basename(run_log_dir)}_slot{i}",
                            outcome=reason,
                            termination_reason=reason,
                            steps=global_steps[i],
                            censored=False,
                            initial_state={
                                "episode_seed": slot_episode_seeds[i],
                                "slot_id": i,
                            },
                        ))

                    # rename episode folder with reason suffix for
                    # non-success endings (parse_failure, budget, etc.)
                    if (
                        save_logs
                        and reason not in ("completed", "goal")
                        and i in slot_log_dirs
                    ):
                        old_dir = slot_log_dirs[i]
                        new_dir = old_dir + f"_{reason}"
                        try:
                            os.rename(old_dir, new_dir)
                            slot_log_dirs[i] = new_dir
                            cprint(
                                f"R11b: renamed {os.path.basename(old_dir)} "
                                f"-> {os.path.basename(new_dir)}",
                                color=GRAY, flush=True,
                            )
                        except OSError as rename_err:
                            cprint(
                                f"WARNING: could not rename {old_dir}: "
                                f"{rename_err}",
                                color=YELLOW, flush=True,
                            )

                    if (
                        recycle
                        and slot_episode_count[i] < num_episodes
                    ):
                        global_steps[i] = 0
                        _reset_slot(i)
                        # new log directory for the recycled episode
                        if save_logs and run_log_dir is not None:
                            _init_slot_log(i, slot_episode_count[i])
                        cprint(
                            f"R11b: slot {i} recycled -> episode "
                            f"{slot_episode_count[i]}",
                            color=BLUE, flush=True,
                        )
                    else:
                        _slots_to_discard.append(i)

                for i in _slots_to_discard:
                    active.discard(i)

                cprint(f"[DEBUG] end of loop iter {_loop_iter}", color=GRAY, flush=True)
                time.sleep(self.config.get("sleep", 0))

            # loop exited normally
            _elapsed = time.time() - start_time
            _deadline = 60 * self.config["runtime"]
            if not active:
                cprint("[DEBUG] loop ended: all slots completed", color=GRAY, flush=True)
            else:
                cprint(
                    f"[DEBUG] loop ended: runtime expired "
                    f"({_elapsed:.0f}s >= {_deadline:.0f}s)",
                    color=GRAY, flush=True,
                )

        except KeyboardInterrupt:
            interrupted = True
            cprint(
                "R11b: run interrupted - finalising logs...",
                color=GRAY, flush=True,
            )
        except BaseException as e:
            cprint(
                f"[DEBUG] BaseException caught: {type(e).__name__}: {e}",
                color=YELLOW, flush=True,
            )
            import traceback
            traceback.print_exc()
            for agent in agents:
                agent.close()
            interface.close()
            raise

        # write batch summary
        elapsed = time.time() - start_time
        if save_logs and run_log_dir is not None:
            summary = {
                "type": "batch_summary",
                "k": K,
                "elapsed_s": round(elapsed, 1),
                "interrupted": interrupted,
                "slot_episodes": slot_episode_count,
                "slot_step_counts": slot_step_counts,
            }
            summary_path = os.path.join(run_log_dir, "batch_summary.json")
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            cprint(f"R11b: batch summary -> {summary_path}", color=GRAY, flush=True)

        for agent in agents:
            agent.close()
        interface.close()

        cprint(
            f"R11b: batched run complete. {sum(slot_episode_count)} episodes "
            f"across {K} slots in {elapsed:.0f}s",
            color=BLUE, flush=True,
        )

    def run_mindstorm_random(self) -> None:
        # initialize mindstorm and load available tool names
        mindstorm = Mindstorm(self.config)

        # load available tools (exclude task_complete)
        with open(self.config["tools_definition_file"], "r") as f:
            tools = json.load(f)
        tool_names = [t["name"] for t in tools if t["name"] != "task_complete"]

        max_steps = self.config.get("max_steps", 25)
        save_logs = self.config.get("save_logs", True)
        start_time = time.time()
        task_completed = False

        run_log_dir = None
        jsonl_path = None
        if save_logs:
            run_log_dir, jsonl_path = self._create_run_log_dir()

        debug = self.config.get("debug", True)

        # execute random commands for up to max_steps iterations
        global_step = 0
        try:
            for step in range(1, max_steps + 1):
                global_step = step

                self.update_images()
                if debug or save_logs:
                    stitched_img = self.stitch_images()
                if debug:
                    stitched_img.save("debug_stitched_image.png")

                command = random.choice(tool_names)
                cprint(
                    f"[RANDOM] step {step}/{max_steps}: {command}",
                    color=YELLOW,
                    flush=True,
                )
                result = self.interface.execute_command(command)

                mindstorm.set_simulation_images(self.current_images)
                get_pos = getattr(self.interface, "get_robot_position_str", None)
                if get_pos is not None:
                    mindstorm.robot_position_str = get_pos()

                # run full LLM pipeline (monitors + controller)
                controller_response = mindstorm()
                cprint(f"Controller response: {controller_response}", color=GRAY)

                if save_logs:
                    _ts = datetime.now().strftime("%Y%m%dT%H%M%S")
                    iter_image_name = f"iter_{step:03d}_{_ts}.png"
                    stitched_img.save(os.path.join(run_log_dir, iter_image_name))
                    entry = {
                        "iteration": step,
                        "timestamp": datetime.now().isoformat(),
                        "random_command": command,
                        "execution_result": result if result else "Command executed",
                        "controller_response": controller_response,
                        "image": iter_image_name,
                    }
                    self._append_jsonl(jsonl_path, entry)

                if "task_complete" in controller_response.lower():
                    task_completed = True
                    cprint(
                        "Controller issued task_complete - terminating",
                        color=BLUE,
                    )
                    break

                time.sleep(self.config["sleep"])
            interrupted = False
        except KeyboardInterrupt:
            task_completed = False
            interrupted = True
            cprint(
                "Run interrupted by user - finalising logs and results...",
                color=GRAY,
                flush=True,
            )
        except BaseException:
            # unexpected crash: still flush memory, then propagate
            mindstorm.close()
            raise

        # compute elapsed time, detect april tag, and save final results
        elapsed = time.time() - start_time
        if task_completed:
            outcome = "completed"
        elif interrupted:
            outcome = "interrupted"
        else:
            outcome = "max_steps"

        april_tag_seen = self._can_see_tag()

        # per-case results directory (override with 'result_dir' in config)
        result_dir = self.config.get(
            "result_dir",
            os.path.join("results", self.config["interface"] + "_random"),
        )
        self._save_final_images(result_dir, "random_stitched_run")

        if save_logs:
            run_log_file = self.config.get(
                "run_log_file", os.path.join(result_dir, "random_run_log.csv")
            )
            self._append_run_log(
                run_log_file, global_step, outcome, elapsed, april_tag_seen
            )
            self._write_jsonl_summary(
                jsonl_path,
                {
                    "total_iterations": global_step,
                    "outcome": outcome,
                    "elapsed_s": round(elapsed, 1),
                    "april_tag_seen": april_tag_seen,
                },
            )

        self._flush_memory(mindstorm)

    def stitch_images(self, upscale: bool = True) -> Image.Image:
        # determine tile dimensions based on interface type and upscale setting
        do_upscale = upscale and self._upscale_enabled()

        num_cameras = len(self.current_images)
        do_crop = self.config.get("crop_images", False)

        # upscaled or cropped images are 512x512, otherwise use native resolution
        if do_upscale or do_crop:
            tile_h, tile_w = 512, 512
        else:
            tile_h, tile_w = 480, 640
            for img in self.current_images.values():
                if isinstance(img, Image.Image):
                    tile_w, tile_h = img.size
                    break
                elif isinstance(img, np.ndarray):
                    tile_h, tile_w = img.shape[0], img.shape[1]
                    break

        stitched = np.zeros((tile_h * max(num_cameras, 1), tile_w, 3), dtype=np.uint8)

        for i, cam_name in enumerate(sorted(self.current_images.keys())):
            img = self.current_images[cam_name]
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            img = img.convert("RGB")

            # crop to the tile size from the top-center of the image
            if do_crop:
                w, _ = img.size
                left = max((w - tile_w) // 2, 0)
                img = img.crop((left, 0, left + tile_w, tile_h))

            if do_upscale:
                m4x, p4x, m2x, p2x = self._get_upscale_models()
                sr_input_size = (CAMERA_WIDTH, CAMERA_HEIGHT)
                if img.size != sr_input_size:
                    img = img.resize(sr_input_size, Image.Resampling.LANCZOS)
                img = upscale_image(img, m4x, p4x, m2x, p2x)

            # normalise to the tile size so differently sized cameras cannot
            # corrupt the canvas
            if img.size != (tile_w, tile_h):
                img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            stitched[i * tile_h : (i + 1) * tile_h, :, :] = np.asarray(img)

        return Image.fromarray(stitched, "RGB")

    def update_images(self) -> None:
        self.current_images = self.interface.get_camera_images()


@hydra.main(config_name="base", config_path="configs", version_base=None)
def main(config: DictConfig) -> None:
    config = OmegaConf.to_container(config, resolve=True)

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # R1: validate config early; warnings only by default, strict mode
    # can be enabled for study runs via validate_strict=true
    issues = validate_config(config, strict=config.get("validate_strict", False))
    if issues:
        for issue in issues:
            logging.warning("Config: %s", issue)

    if config["log_level"] == "DEBUG":
        logging.root.setLevel(logging.DEBUG)
    elif config["log_level"] == "INFO":
        logging.root.setLevel(logging.INFO)
    elif config["log_level"] == "WARNING":
        logging.root.setLevel(logging.WARNING)
    elif config["log_level"] == "ERROR":
        logging.root.setLevel(logging.ERROR)
    elif config["log_level"] == "CRITICAL":
        logging.root.setLevel(logging.CRITICAL)

    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
        ).strip()
        commit_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
        config.update(
            {
                "branch": branch,
                "commit_hash": commit_hash,
            }
        )
    except subprocess.SubprocessError:
        pass

    if "step_counts_outfile" in config:
        outfile = config["step_counts_outfile"]
        if os.path.exists(outfile):
            logging.warning(f"Overwriting {outfile}")
        dirname = os.path.dirname(outfile)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

    # treat SIGTERM (VS Code debugger stop, `kill`) like Ctrl+C so runs
    # stopped that way still finalise their logs and results
    def _sigterm_handler(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm_handler)

    brain = Brain(config)

    # run the selected algorithm and ensure cleanup on exit
    try:
        if config["algorithm"] == "mindstorm_random":
            brain.run_mindstorm_random()
        elif config["algorithm"] == "mindstorm":
            brain.run_mindstorm()
        else:
            raise ValueError(f"Unknown algorithm: {config['algorithm']}")
    except Exception as e:
        # print to stdout so the error is visible even when Hydra
        # redirects stderr to its output directory
        import traceback
        cprint(f"FATAL: {type(e).__name__}: {e}", color=YELLOW, flush=True)
        traceback.print_exc()
        raise
    finally:
        brain.close()


if __name__ == "__main__":
    main()
