# -*- coding: ascii -*-

from backbone import (
    AbstractQwenVLM,
    ChatGPT41,
    ChatGPT55,
    ChatGPT56Sol,
    Llama11B,
    Llama11B_FP8,
    MockLLM,
    MockVLM,
    OllamaQwen27B,
    Qwen27B,
    TensorRTQwen27B,
)
from cache import ComponentFreezer, ContentCache
from color_print import cprint, CYAN, GRAY, MAGENTA, YELLOW
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
from landmark_memory import LandmarkMemory, parse_delta_json
import logging
import os
from parse_robot_description import parse_sdf, format_for_llm
import re
import time
from typing import Any
import urllib.error

# lazy import: PIL requires pillow, which may not be installed on all dev
# machines; only needed when actually processing images at runtime
try:
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:
    Image = None  # type: ignore[assignment,misc]
    ImageFile = None  # type: ignore[assignment,misc]

# lazy import: image_upscale requires numpy, which is not available on all
# machines; only needed when upscale_images=True (Alhakami limb config)
_image_upscale = None


def _ensure_image_upscale():
    global _image_upscale
    if _image_upscale is None:
        import image_upscale as _mod
        _image_upscale = _mod
    return _image_upscale


logger = logging.getLogger(__name__)


class Mindstorm:

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

        self.n_monitor_runs = self.config.get("n_monitor_runs", 1)

        # read prompts
        with open(self.config["tools_definition_file"], "r") as infile:
            self.tools_definition = infile.read()
        with open(self.config["controller_system_prompt_file"], "r") as infile:
            self.controller_system_prompt = infile.read()
        with open(self.config["monitor_system_prompt_file"], "r") as infile:
            self.monitor_system_prompt = infile.read()
        with open(self.config["controller_to_monitor_prompt_file"], "r") as infile:
            self.controller_to_monitor_prompt = infile.read()
        with open(self.config["controller_to_response_prompt_file"], "r") as infile:
            self.controller_to_response_prompt = infile.read()
        with open(self.config["default_query_file"], "r") as infile:
            self.default_query = infile.read()
        with open(self.config["memory_update_prompt_file"], "r") as infile:
            self.memory_update_prompt = infile.read()
        with open(self.config["meta_analysis_prompt_file"], "r") as infile:
            self.meta_analysis_prompt = infile.read()
        with open(self.config["command_execution_event_file"], "r") as infile:
            self.command_execution_event_template = infile.read()
        with open(self.config["object_detection_event_file"], "r") as infile:
            self.object_detection_event_template = infile.read()

        # R2: per-role model selection; fall back to the global "model" key
        controller_model_name = config.get("model_controller") or config["model"]
        monitor_model_name = config.get("model_monitor") or config["model"]
        curator_model_name = config.get("model_curator") or config["model"]

        self.pipeline = self._make_pipeline(controller_model_name, config)
        self.pipeline._tag = "controller"

        # R2/M5: per-role decoding parameters; fall back to global "decoding"
        global_decoding = self.config.get("decoding", {}) or {}
        ctrl_decoding = self.config.get("decoding_controller") or global_decoding
        self.pipeline.set_decoding_params(ctrl_decoding)

        # M3: split use_memory into independent switches; the legacy flag
        # acts as an alias that disables all three when False
        use_memory_alias = self.config.get("use_memory", True)
        self.use_registry = self.config.get("use_registry", True) and use_memory_alias
        self.use_action_history = self.config.get("use_action_history", True) and use_memory_alias
        self.use_previous_reasoning = self.config.get("use_previous_reasoning", True) and use_memory_alias
        # legacy attribute kept for backward compatibility with callers that
        # check self.use_memory (e.g. _update_memory, _save_memory)
        self.use_memory = self.use_registry

        # R16: ablation switches
        self.use_reasoning = self.config.get("use_reasoning", True)
        self._max_reasoning_tokens = self.config.get("max_reasoning_tokens")
        self._action_history_k = self.config.get("action_history_k")
        self.use_full_history = self.config.get("use_full_history", False)
        # full interaction log for use_full_history mode
        self._interaction_log: list[dict[str, Any]] = []

        # set up the memory curator pipeline if configured
        if self.use_registry and "memory_curator_prompt_file" in self.config:
            with open(self.config["memory_curator_prompt_file"], "r") as infile:
                self.memory_curator_prompt = infile.read()
            # R2: use a separate model for the curator if configured
            if curator_model_name == controller_model_name:
                self.memory_pipeline = self.pipeline.clone()
            else:
                self.memory_pipeline = self._make_pipeline(
                    curator_model_name, config
                )
            self.memory_pipeline._tag = "curator"
            curator_decoding = self.config.get("decoding_curator") or global_decoding
            self.memory_pipeline.set_decoding_params(curator_decoding)
            self.memory_pipeline.reset(
                system_prompt=self.memory_curator_prompt,
                use_history=False,
            )

        # generate a simplified robot description from the SDF file
        self.robot_description = self._generate_robot_description(
            pipeline=self.pipeline.clone()
        )

        # optionally persist the landmark registry across runs
        self.persistent_memory = self.config.get("persistent_memory", False)
        self.memory_file = self.config.get(
            "memory_file",
            os.path.join("memory", f"{self.config.get('interface', 'default')}.json"),
        )

        self.landmark_memory = LandmarkMemory()
        # M1: monotonic registry version counter; incremented by every
        # successful apply_delta so the controller log records which
        # exact version of the registry was used at each step
        self._registry_version = 0
        loaded_history: list[dict[str, Any]] = list()
        start_step = 0
        if self.use_registry:
            if self.persistent_memory and os.path.exists(self.memory_file):
                with open(self.memory_file, "r") as infile:
                    stored = json.load(infile)
                self.landmark_memory = LandmarkMemory.from_dict(stored)
                if (
                    isinstance(stored, dict)
                    and isinstance(stored.get("action_history"), list)
                    and not self.config.get("clear_action_history", False)
                ):
                    loaded_history = stored["action_history"]
                elif self.config.get("clear_action_history", False):
                    cprint(
                        "Discarding persisted action history "
                        "(clear_action_history=true)",
                        color=MAGENTA,
                    )
                cprint(
                    f"Loaded persistent memory from {self.memory_file}",
                    color=MAGENTA,
                )
                # continue the step counter past the loaded registry and
                # action history so step stamps stay monotonic across runs
                # (the run boundary itself counts as one elapsed step)
                last_steps = [
                    landmark["last_seen_step"]
                    for landmark in self.landmark_memory.landmarks.values()
                ] + [
                    entry["step"]
                    for entry in loaded_history
                    if isinstance(entry.get("step"), int)
                ]
                if last_steps:
                    start_step = max(last_steps) + 1
            self.environment_memory = self.landmark_memory.render(start_step)
        else:
            self.environment_memory = "Memory disabled."

        # code-owned action history: [{step, command, result, new_run?}];
        # prior runs' entries are carried over from the memory file, and each
        # run boundary is marked so the controller can tell runs apart
        self._action_history = loaded_history + [
            {
                "step": start_step,
                "command": "Reset position.",
                "result": None,
                "new_run": True,
            }
        ]
        self.react_step = start_step

        # background memory updates: a single worker preserves event ordering
        # and is the sole writer of environment_memory
        self._memory_executor = ThreadPoolExecutor(max_workers=1)
        self._pending_memory_futures = list()

        # set externally by the interface via run.py
        self.robot_position_str = "Position tracking not available."

        # stores structured data from the most recent __call__
        self.last_interaction = dict()
        # the previous step's <think> reasoning, fed back into the next
        # system prompt so the controller can continue its own plans
        self.last_thinking = "(none yet - this is the first step)"

        # R5: curator delta/timing from the most recent background update
        self._last_curator_delta: dict[str, Any] | None = None
        self._last_curator_result: str | None = None
        self._last_curator_start: float | None = None
        self._last_curator_end: float | None = None

        # M4: snapshot initial state for logging; deep-copy so later
        # mutations do not affect the snapshot
        import copy
        self._initial_registry = self.landmark_memory.to_dict()
        self._initial_history = copy.deepcopy(self._action_history)
        self._initial_reasoning = self.last_thinking

        # R3: action-distribution readout
        r3_cfg = self.config.get("action_readout", {}) or {}
        self._r3_enabled = r3_cfg.get("enabled", False)
        self._r3_mode = r3_cfg.get("mode", "single")
        self._r3_n_samples = r3_cfg.get("n_samples", 8)
        self._r3_label_permutation = r3_cfg.get("label_permutation", False)
        self._r3_label_permutation_seed = r3_cfg.get("label_permutation_seed")
        self._r3_token_map: dict[str, int | None] | None = None
        self._r3_action_token_seqs: dict[str, list[int]] | None = None

        if self._r3_enabled:
            _has_logits = (
                isinstance(self.pipeline, AbstractQwenVLM)
                or hasattr(self.pipeline, "_forward_logits")
            )
            _has_chat_logprobs = hasattr(self.pipeline, "_readout_generate")
            _has_processor = hasattr(self.pipeline, "_processor")

            if (_has_logits or _has_chat_logprobs) and _has_processor:
                from study.action_readout import (
                    check_single_token_actions,
                    tokenize_actions,
                )
                prefill_ctx = "<think>\nreasoning\n</think>\n<result>"
                action_names = sorted(self._get_valid_actions())
                self._r3_token_map = check_single_token_actions(
                    self.pipeline._processor, action_names, prefill_ctx,
                )
                self._r3_action_token_seqs = tokenize_actions(
                    self.pipeline._processor, action_names, prefill_ctx,
                )
                # enable logprobs on API backends so the controller call
                # captures per-token data for single-mode readout
                if _has_chat_logprobs:
                    self.pipeline._r3_logprobs_enabled = True
                logger.info("R3: readout enabled (mode=%s)", self._r3_mode)
            else:
                logger.warning(
                    "R3: action readout requires a VLM backend with logit "
                    "or logprobs access (got %s); disabling",
                    type(self.pipeline).__name__,
                )
                self._r3_enabled = False

        # R14: component freezer for variance attribution
        self._freezer = ComponentFreezer(config)
        if self._freezer.any_frozen:
            frozen = [m for m in ComponentFreezer.MODULES
                      if self._freezer.should_freeze(m)]
            logger.info("R14: frozen modules: %s", frozen)

        # format and set the initial controller system prompt
        system_prompt = self.controller_system_prompt.format(
            robot_description=self.robot_description,
            tools_definition=self.tools_definition,
            environment_memory=self.environment_memory,
            robot_position=self.robot_position_str,
            react_history=self._history_for_prompt(),
            previous_reasoning=self.last_thinking,
            user_query="",
        )
        self.pipeline.reset(
            system_prompt=system_prompt,
            use_history=True,
        )

        self.monitors = dict()
        self.simulation_images = dict()

        # load AI upscale models if enabled
        upscale_models = None
        if self.config.get("upscale_images", False):
            cprint("Loading super-resolution models...", color=CYAN)
            iu = _ensure_image_upscale()
            model_4x, processor_4x = iu.load_model(iu.MODEL_4X)
            model_2x, processor_2x = iu.load_model(iu.MODEL_2X)
            upscale_models = (model_4x, processor_4x, model_2x, processor_2x)

        # determine camera names based on interface type
        interface = self.config.get("interface")
        if interface == "isaac_sim":
            camera_names = self.config.get("sim_cameras", [])
        elif interface == "bluerov":
            from interfaces.bluerov_interface import CAMERA_NAME

            camera_names = [CAMERA_NAME]
        elif interface == "dingo_ros2":
            camera_names = list(self.config.get("ros2_camera_topics", {}).keys())
        elif interface == "alhakami_limb":
            camera_names = list(self.config.get("cameras", {}).keys())
        elif interface == "blackjack":
            camera_names = ["blackjack_table"]
        else:
            camera_names = []

        # R2: monitors may use a different model than the controller
        if monitor_model_name == controller_model_name:
            monitor_pipeline = self.pipeline
        else:
            monitor_pipeline = self._make_pipeline(monitor_model_name, config)
        monitor_decoding = self.config.get("decoding_monitor") or global_decoding
        monitor_pipeline.set_decoding_params(monitor_decoding)

        for camera_name in camera_names:
            cloned = monitor_pipeline.clone()
            cloned._tag = f"monitor:{camera_name}"
            self.monitors[camera_name] = Monitor(
                camera_name,
                cloned,
                self.monitor_system_prompt,
                meta_analysis_prompt=self.meta_analysis_prompt,
                upscale_models=upscale_models,
            )

    @staticmethod
    def _make_pipeline(model_name: str, config: dict[str, Any]) -> Any:
        # R2: instantiate a model pipeline by name
        available_models: dict[str, type] = {
            "ChatGPT": ChatGPT41,
            "ChatGPT55": ChatGPT55,
            "ChatGPT56Sol": ChatGPT56Sol,
            "Llama11B": Llama11B,
            "Llama11B_FP8": Llama11B_FP8,
            "OllamaQwen27B": OllamaQwen27B,
            "Qwen27B": Qwen27B,
            "TensorRTQwen27B": TensorRTQwen27B,
            "MockLLM": MockLLM,
            "MockVLM": MockVLM,
        }

        if model_name not in available_models:
            raise ValueError(
                f"Unknown model: {model_name!r}. "
                f"Options: {sorted(available_models)}"
            )
        return available_models[model_name](use_history=False)

    def __call__(self, query: str | None = None) -> str:
        if query is None:
            valid = self._get_valid_actions()
            query = self.default_query.format(
                example_rotate_left=next(
                    (a for a in sorted(valid) if "rotate_left" in a),
                    "rotate_left",
                ),
                example_rotate_right=next(
                    (a for a in sorted(valid) if "rotate_right" in a),
                    "rotate_right",
                ),
                example_forward=next(
                    (a for a in sorted(valid) if "move_forward" in a),
                    "move_forward",
                ),
                example_backward=next(
                    (a for a in sorted(valid) if "move_backward" in a),
                    "move_backward",
                ),
            )

        # M1: join any in-flight memory updates before building the prompt;
        # this is the curator barrier --the controller always sees the
        # registry updated with the previous step's observations
        self._wait_for_memory_updates()

        # M1: snapshot the registry version that will be used in this step
        registry_version_used = self._registry_version

        # M2: resolve previous reasoning for this step; when disabled, the
        # placeholder is still passed but with a neutral value so prompts
        # that contain {previous_reasoning} don't break
        previous_reasoning = (
            self.last_thinking if self.use_previous_reasoning
            else "(previous reasoning disabled)"
        )
        # M2: log the injected previous reasoning
        logger.debug("Step %d: previous_reasoning = %r", self.react_step, previous_reasoning)

        # rebuild the system prompt with current memory and context
        # R16: use_full_history replaces the registry with the full
        # interaction log (monitor responses + actions per step)
        if self.use_full_history:
            env_memory_for_prompt = self._render_full_history()
        else:
            env_memory_for_prompt = self.environment_memory
        updated_system_prompt = self.controller_system_prompt.format(
            robot_description=self.robot_description,
            tools_definition=self.tools_definition,
            environment_memory=env_memory_for_prompt,
            robot_position=self.robot_position_str,
            react_history=self._history_for_prompt(),
            previous_reasoning=previous_reasoning,
            user_query=query,
        )
        self.pipeline.reset(system_prompt=updated_system_prompt, use_history=True)

        # generate a visual query and collect responses from each monitor;
        # cap at 1024 tokens -- a well-formed query is 1-3 paragraphs; without
        # the cap the model occasionally dumps 17K chars of bare reasoning
        # which inflates the next pipeline call past the engine input limit
        monitor_prompt = self.pipeline(
            self.controller_to_monitor_prompt, max_new_tokens=1024
        )
        # query all monitors concurrently; each owns its pipeline clone and
        # runs statelessly, so the calls are independent
        active_monitors = list()
        for name, monitor in self.monitors.items():
            sim_image = self.simulation_images.get(name)
            if sim_image is None and monitor.current_image is None:
                cprint(
                    f"Skipping monitor {name} - no image available yet",
                    color=GRAY,
                )
                continue
            active_monitors.append((name, monitor, sim_image))

        # M8: sort monitors by name for deterministic ordering
        active_monitors.sort(key=lambda item: item[0])

        monitor_responses = list()
        if active_monitors:
            # R14: check if monitors are frozen
            monitor_cache_key = ContentCache.make_key({
                "module": "monitor",
                "prompt": monitor_prompt,
                "step": self.react_step,
            })
            if self._freezer.should_freeze("monitor"):
                cached = self._freezer.get_cached("monitor", monitor_cache_key)
                if cached is not None:
                    monitor_responses = cached
                    logger.debug("R14: using frozen monitor output")
                else:
                    logger.warning(
                        "R14: monitor frozen but no cached output for step %d",
                        self.react_step,
                    )

            if not monitor_responses:
                max_workers = self.config.get("max_parallel_monitors", len(active_monitors))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(
                            monitor,
                            monitor_prompt,
                            image=sim_image,
                            n_runs=self.n_monitor_runs,
                        )
                        for _, monitor, sim_image in active_monitors
                    ]
                    for (name, _, _), future in zip(active_monitors, futures):
                        monitor_responses.append(f"{name}: " + future.result())
                # R14: cache monitor output for potential freeze replay
                self._freezer.cache_output(
                    "monitor", monitor_cache_key, monitor_responses
                )

        # aggregate responses and generate final output
        monitor_responses_str = "\n".join(monitor_responses)
        # pick example actions from the tools definition so the
        # response prompt example matches the actual action set
        valid = self._get_valid_actions()
        example_action = next(
            (a for a in sorted(valid) if "rotate_left" in a), sorted(valid)[0]
        )
        example_forward = next(
            (a for a in sorted(valid) if "move_forward" in a), sorted(valid)[0]
        )
        response_prompt = self.controller_to_response_prompt.format(
            query_for_monitors=monitor_prompt,
            monitor_responses=monitor_responses_str,
            example_action=example_action,
            example_forward_action=example_forward,
        )
        cprint(f"Monitor responses: {monitor_responses_str}\n", color=CYAN)

        # R14: check if controller is frozen
        controller_cache_key = ContentCache.make_key({
            "module": "controller",
            "prompt": response_prompt,
            "system_prompt_hash": hashlib.sha256(
                updated_system_prompt.encode("utf-8")
            ).hexdigest(),
        })
        frozen_controller = False
        if self._freezer.should_freeze("controller"):
            cached = self._freezer.get_cached("controller", controller_cache_key)
            if cached is not None:
                full_response = cached["full_response"]
                thinking_content = cached.get("thinking_content")
                frozen_controller = True
                logger.debug("R14: using frozen controller output")

        if not frozen_controller:
            # R16: use_reasoning controls whether the controller generates a
            # <think> block; when off, prefill is disabled and no reasoning
            # is extracted
            full_response = self.pipeline(
                response_prompt, max_new_tokens=8192,
                prefill=self.use_reasoning,
            )
        thinking_content = None
        if not frozen_controller and self.use_reasoning:
            thinking_content = self._extract_thinking_content(full_response)
        # R16: store full reasoning for logging before any cap
        full_thinking_content = thinking_content
        if thinking_content:
            # R16: reasoning-length cap (only affects next-step injection)
            if self._max_reasoning_tokens is not None:
                max_chars = self._max_reasoning_tokens * 4
                if len(thinking_content) > max_chars:
                    thinking_content = thinking_content[:max_chars] + "..."
            self.last_thinking = thinking_content
        elif not self.use_reasoning:
            self.last_thinking = "(reasoning disabled)"

        # M7: extract and validate the command from <result> tags
        response, parse_status = self._parse_action(full_response)

        # R14: cache controller output for potential freeze replay
        if not frozen_controller:
            self._freezer.cache_output("controller", controller_cache_key, {
                "full_response": full_response,
                "thinking_content": full_thinking_content,
            })

        cprint(f"Controller full output:\n{full_response}", color=YELLOW)
        cprint(f"Controller action: {response} (parse: {parse_status})", color=YELLOW)

        # R3: action-distribution readout (purely observational)
        action_distribution_result = None
        if self._r3_enabled and self._r3_token_map is not None:
            from study.action_readout import readout as _readout
            # payload for the readout; everything up to the assistant
            # response (the last history entry is the assistant message
            # that pipeline.__call__ just appended)
            readout_payload = list(self.pipeline.history[:-1])
            # optional label permutation
            label_perm = None
            if self._r3_label_permutation:
                import random as _rng
                names = sorted(self._get_valid_actions())
                r = _rng.Random(self._r3_label_permutation_seed)
                label_perm = list(names)
                r.shuffle(label_perm)
            action_distribution_result = _readout(
                vlm=self.pipeline,
                payload=readout_payload,
                action_names=sorted(self._get_valid_actions()),
                token_map=self._r3_token_map,
                mode=self._r3_mode,
                n_samples=self._r3_n_samples,
                existing_reasoning=thinking_content,
                label_permutation=label_perm,
                action_token_seqs=self._r3_action_token_seqs,
                controller_logprobs=getattr(
                    self.pipeline, "_last_logprobs_data", None,
                ),
            )
            logger.info(
                "R3: distribution = %s", action_distribution_result.mean_probabilities,
            )

        # append interaction to history and increment the react step
        current_item = (
            f"\nUser: {query}\n Visual Query: {monitor_prompt} \n "
            f"Monitor Responses: {monitor_responses_str} \n "
            f"Control Command: {response}\n"
        )

        self.react_step += 1
        self._action_history.append(
            {"step": self.react_step, "command": response, "result": None}
        )

        # R16: record full interaction for use_full_history mode
        if self.use_full_history:
            self._interaction_log.append({
                "step": self.react_step,
                "monitor_responses": monitor_responses_str,
                "action": response,
            })

        # queued in the background; joined at the start of the next call
        self._update_memory(current_item)

        self.last_interaction = {
            "query": query,
            "monitor_prompt": monitor_prompt,
            "monitor_responses": monitor_responses,
            "thinking_content": full_thinking_content,
            "command": response,
            "parse_status": parse_status,
            # M2: the previous reasoning that was injected this step
            "previous_reasoning": previous_reasoning,
            # M1: registry version used this step
            "registry_version": registry_version_used,
            # may lag one step behind while the background update runs
            "environment_memory": self.environment_memory,
            # R5: raw controller output for full logging
            "full_response": full_response,
            # R5: hash of the system prompt used this step for
            # completeness verification
            "system_prompt_hash": hashlib.sha256(
                updated_system_prompt.encode("utf-8")
            ).hexdigest(),
            # R3: action distribution readout
            "action_distribution": (
                action_distribution_result.mean_probabilities
                if action_distribution_result else None
            ),
            "action_distribution_detail": (
                dataclasses.asdict(action_distribution_result)
                if action_distribution_result else None
            ),
            # R5: token usage from the controller backend
            "token_usage": getattr(self.pipeline, "_last_usage", None),
        }

        return response

    def _extract_thinking_content(self, full_response: str) -> str:
        think_match = re.search(r"<think>(.*?)</think>", full_response, re.DOTALL)
        if think_match:
            return think_match.group(1).strip()
        return ""

    def _parse_action(self, full_response: str) -> tuple[str, str]:
        # M7: extract and validate the action from the controller response
        parse_mode = self.config.get("parse_mode", "strict")
        max_reasks = self.config.get("parse_max_reasks", 1)

        # load valid action names from tools definition
        valid_actions = self._get_valid_actions()

        # first attempt: extract from <result> tags
        result_match = re.search(r"<result>(.*?)</result>", full_response, re.DOTALL)
        if result_match:
            candidate = result_match.group(1).strip()
            if candidate in valid_actions:
                return candidate, "ok"

        # strict mode: re-ask the controller
        if parse_mode == "strict":
            for attempt in range(1, max_reasks + 1):
                reask_prompt = (
                    f"Your response did not contain a valid action inside "
                    f"<result></result> tags. The valid actions are: "
                    f"{', '.join(sorted(valid_actions))}. "
                    f"Please respond with exactly one valid action name "
                    f"inside <result></result> tags."
                )
                logger.info(
                    "Parse re-ask %d/%d: no valid action in response",
                    attempt, max_reasks,
                )
                try:
                    retry_response = self.pipeline(reask_prompt, max_new_tokens=8192)
                except urllib.error.HTTPError as e:
                    if e.code == 413:
                        logger.warning(
                            "Parse re-ask %d/%d: 413 input too large, "
                            "skipping remaining re-asks",
                            attempt, max_reasks,
                        )
                        break
                    raise

                # update thinking if the re-ask produced new reasoning
                think_content = self._extract_thinking_content(retry_response)
                if think_content:
                    self.last_thinking = think_content

                retry_match = re.search(
                    r"<result>(.*?)</result>", retry_response, re.DOTALL
                )
                if retry_match:
                    candidate = retry_match.group(1).strip()
                    if candidate in valid_actions:
                        return candidate, f"reask_{attempt}"

            raise ValueError(
                f"parse_failure: no valid action after {max_reasks} re-asks. "
                f"Valid actions: {sorted(valid_actions)}. "
                f"Last response started with: {full_response[:500]!r}"
            )

        # legacy mode: fall back to last-token parsing
        result_match = re.search(r"<result>(.*?)</result>", full_response, re.DOTALL)
        if result_match:
            response = result_match.group(1).strip()
        else:
            # no <result> tags at all --crash as before
            raise ValueError(
                "No <result> tags found in the controller response. "
                f"Response started with: {full_response[:500]!r}"
            )
        return response, "legacy_fallback"

    def _get_valid_actions(self) -> set[str]:
        # load valid action names from the tools definition file
        if not hasattr(self, "_valid_actions"):
            try:
                tools = json.loads(self.tools_definition)
                self._valid_actions = {t["name"] for t in tools}
            except (json.JSONDecodeError, KeyError, TypeError):
                # tools_definition may be plain text; fall back to
                # extracting quoted names
                self._valid_actions = set(re.findall(r'"name"\s*:\s*"([^"]+)"', self.tools_definition))
        return self._valid_actions

    def _generate_robot_description(self, pipeline: Any) -> str:
        sdf_file_path = self.config.get("robot_sdf_file")
        if not sdf_file_path or not os.path.exists(sdf_file_path):
            return "Unknown robot."

        robot_data = parse_sdf(sdf_file_path)
        if not robot_data:
            return "Unknown robot."

        detailed_description = format_for_llm(robot_data)

        pipeline.reset(
            system_prompt=(
                "You are a helpful assistant that creates simplified descriptions "
                "of robots based on their technical specifications"
            ),
            use_history=False,
        )

        with open(self.config["parser_prompt_file"], "r") as infile:
            parser_prompt = infile.read()

        formatted_prompt = parser_prompt.format(description=detailed_description)
        return pipeline(formatted_prompt, max_new_tokens=2048)

    def _render_full_history(self) -> str:
        # R16: render full interaction history for use as environment context
        if not self._interaction_log:
            return "No interactions recorded yet."
        lines = []
        for entry in self._interaction_log:
            lines.append(f"Step {entry['step']}:")
            lines.append(f"  Observations: {entry['monitor_responses']}")
            lines.append(f"  Action: {entry['action']}")
        return "\n".join(lines) + "\n"

    def _history_for_prompt(self) -> str:
        # M3: the controller only receives the operation log when
        # use_action_history is on; the history is still tracked
        # internally either way so the run logs stay complete
        if not self.use_action_history:
            return "History disabled."
        # R16: optionally truncate to last k entries
        k = self._action_history_k
        if k is not None:
            entries = self._action_history[-k:]
        else:
            entries = self._action_history
        return self._render_react_history(entries)

    def _render_react_history(self, entries: list | None = None) -> str:
        if entries is None:
            entries = self._action_history
        lines = list()
        for entry in entries:
            if entry.get("new_run"):
                lines.append("--- new run started ---")
            line = f"{entry['step']}. {entry['command']}"
            if entry["result"]:
                line += f" -> {entry['result']}"
            lines.append(line)
        return "\n".join(lines) + "\n"

    def _run_memory_update(self, current_item: str, step: int) -> None:
        # runs on the memory worker thread; sole writer of environment_memory.
        # a failed or unparseable curation keeps the previous state instead of
        # killing the run
        self._last_curator_start = time.time()
        try:
            input_prompt = self.memory_update_prompt.format(
                current_step=step,
                registry_summary=self.landmark_memory.summary(),
                current_item=current_item,
            )

            # R14: check if curator is frozen
            curator_cache_key = ContentCache.make_key({
                "module": "curator",
                "prompt": input_prompt,
            })
            if self._freezer.should_freeze("curator"):
                cached = self._freezer.get_cached("curator", curator_cache_key)
                if cached is not None:
                    response = cached
                    logger.debug("R14: using frozen curator output")
                else:
                    logger.warning(
                        "R14: curator frozen but no cached output for step %d",
                        step,
                    )
                    response = self.memory_pipeline(input_prompt, max_new_tokens=8192)
                    self._freezer.cache_output("curator", curator_cache_key, response)
            else:
                response = self.memory_pipeline(input_prompt, max_new_tokens=8192)
                self._freezer.cache_output("curator", curator_cache_key, response)
            delta = parse_delta_json(response)
            if delta is None:
                cprint(
                    "Memory update returned unparseable JSON; keeping previous "
                    f"state. Response started with: {response[:200]!r}",
                    color=MAGENTA,
                )
                self._last_curator_end = time.time()
                return
            # R5: surface the delta for step-level logging
            self._last_curator_delta = delta
            self._last_curator_result = response
            self.landmark_memory.apply_delta(delta, step)
            self._registry_version += 1
            self.environment_memory = self.landmark_memory.render(step)
            self._save_memory()
            cprint("================================================", color=MAGENTA)
            cprint(
                "Environment Memory Updated:",
                self.environment_memory,
                color=MAGENTA,
            )
        except Exception as e:
            cprint(
                f"Memory update failed; keeping previous memory: {e}",
                color=MAGENTA,
            )
        finally:
            self._last_curator_end = time.time()

    def _save_memory(self) -> None:
        # atomic write (temp file + rename) so a crash mid-write can never
        # leave a truncated memory file
        if not self.persistent_memory or not self.use_registry:
            return
        dirname = os.path.dirname(self.memory_file)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        temp_file = self.memory_file + ".tmp"
        # shallow-copy the history: this runs on the memory worker thread
        # while the main thread may still be appending entries
        payload = self.landmark_memory.to_dict()
        payload["action_history"] = list(self._action_history)
        with open(temp_file, "w") as outfile:
            json.dump(payload, outfile, indent=2)
        os.replace(temp_file, self.memory_file)

    def _update_memory(self, current_item: str) -> None:
        # queue the update on the background worker; the result is only
        # needed once the next step's system prompt is built
        if not self.use_registry or not hasattr(self, "memory_curator_prompt"):
            return
        self._pending_memory_futures.append(
            self._memory_executor.submit(
                self._run_memory_update, current_item, self.react_step
            )
        )

    def _wait_for_memory_updates(self) -> None:
        for future in self._pending_memory_futures:
            future.result()
        self._pending_memory_futures.clear()

    def reset_state(
        self,
        registry_dict: dict[str, Any] | None = None,
        action_history: list[dict[str, Any]] | None = None,
        previous_reasoning: str | None = None,
        step: int = 0,
    ) -> None:
        # R8: inject a complete agent state for a new episode or replay
        import copy

        # flush any pending memory updates from the previous episode
        self._wait_for_memory_updates()

        if registry_dict is not None:
            self.landmark_memory = LandmarkMemory.from_dict(registry_dict)
            self._registry_version = 0
        if self.use_registry:
            self.environment_memory = self.landmark_memory.render(step)
        else:
            self.environment_memory = "Memory disabled."

        if action_history is not None:
            self._action_history = copy.deepcopy(action_history)
        else:
            self._action_history = [
                {
                    "step": step,
                    "command": "Reset position.",
                    "result": None,
                    "new_run": True,
                }
            ]

        if previous_reasoning is not None:
            self.last_thinking = previous_reasoning
        else:
            self.last_thinking = "(none yet - this is the first step)"

        self.react_step = step

        # R16: clear interaction log for new episode
        self._interaction_log = []

        # re-snapshot initial state for M4 logging
        self._initial_registry = self.landmark_memory.to_dict()
        self._initial_history = copy.deepcopy(self._action_history)
        self._initial_reasoning = self.last_thinking

    def close(self) -> None:
        # flush queued memory updates so trailing events are still curated
        self._wait_for_memory_updates()
        self._memory_executor.shutdown(wait=True)
        self._save_memory()

    def record_action_result(self, result: str | None) -> None:
        # fill in the execution result for the most recent action; called by
        # run.py after the interface has executed the command
        if result and self._action_history:
            self._action_history[-1]["result"] = str(result)

    def set_simulation_images(self, images: dict[str, Any]) -> None:
        self.simulation_images = images

    def update_memory_with_event(self, event_info: dict[str, Any]) -> None:
        if (
            not self.use_registry
            or not self.config.get("enable_memory_updates", True)
            or not hasattr(self, "memory_curator_prompt")
        ):
            return

        event_type = event_info.get("type", "unknown")
        if event_type == "command_execution":
            command = event_info.get("command", "unknown command")
            result = event_info.get("result", "No result returned")

            result_text = str(result)
            if len(result_text) > 100:
                result_summary = result_text[:97] + "..."
            else:
                result_summary = result_text

            event_message = self.command_execution_event_template.format(
                command=command, result_summary=result_summary
            )

        elif event_type == "object_detection":
            object_name = event_info.get("object_name", "unknown object")
            camera_name = event_info.get("camera_name", "unknown camera")
            last_movement = event_info.get("last_movement", "none")

            event_message = self.object_detection_event_template.format(
                object_name=object_name,
                camera_name=camera_name,
                last_movement=last_movement,
            )

        else:
            event_message = f"Event ({event_type}):\n"
            for key, value in event_info.items():
                if key != "type":
                    event_message += f"- {key}: {value}\n"

        self._update_memory(f"\n{event_message}\n")
        cprint(f"Memory updated with {event_type} event", color=MAGENTA)


class Monitor:

    def __init__(
        self,
        camera_name: str,
        pipeline: Any,
        monitor_system_prompt: str,
        meta_analysis_prompt: str,
        upscale_models: tuple[Any, Any, Any, Any] | None = None,
    ) -> None:
        self.camera_name = camera_name
        self.pipeline = pipeline
        self.upscale_models = upscale_models
        self.monitor_system_prompt = monitor_system_prompt
        self.meta_analysis_prompt = meta_analysis_prompt
        self.pipeline.reset(
            system_prompt=self.monitor_system_prompt,
            use_history=False,
        )
        self.current_image = None

    def __call__(
        self,
        prompt: str | None = None,
        image: Any | None = None,
        n_runs: int = 3,
    ) -> str:
        if image is not None:
            self.current_image = image

        # upscale into a local copy; current_image keeps the raw frame so a
        # camera dropout never re-upscales an already-upscaled image
        image_for_vlm = self.current_image
        if self.upscale_models is not None and image_for_vlm is not None:
            model_4x, processor_4x, model_2x, processor_2x = self.upscale_models
            image_for_vlm = _ensure_image_upscale().upscale_image(
                image_for_vlm,
                model_4x,
                processor_4x,
                model_2x,
                processor_2x,
            )

        # sample the pipeline; runs are stateless (use_history=False) so
        # multiple samples can be taken concurrently
        if n_runs > 1:
            with ThreadPoolExecutor(max_workers=n_runs) as executor:
                futures = [
                    executor.submit(
                        self.pipeline, prompt, image_for_vlm, max_new_tokens=8192
                    )
                    for _ in range(n_runs)
                ]
                responses = [future.result() for future in futures]
        else:
            responses = [self.pipeline(prompt, image_for_vlm, max_new_tokens=8192)]

        # aggregate multiple responses via a meta-analysis prompt
        if n_runs > 1:
            cprint(
                f"  Performing meta-analysis on {n_runs} responses...",
                color=CYAN,
            )
            analyses = "\n".join(
                [f"Analysis {i+1}: {resp}" for i, resp in enumerate(responses)]
            )
            meta_prompt = self.meta_analysis_prompt.format(
                n_runs=n_runs, analyses=analyses
            )
            meta_result = self.pipeline(meta_prompt, max_new_tokens=8192)
            cprint("  Meta-analysis completed", color=CYAN)
            return meta_result
        else:
            return responses[0]
