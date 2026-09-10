# -*- coding: ascii -*-

from backbone import *
from color_print import cprint, CYAN, GRAY, MAGENTA, YELLOW
from concurrent.futures import ThreadPoolExecutor
from image_upscale import load_model, upscale_image, MODEL_4X, MODEL_2X
import json
from landmark_memory import LandmarkMemory, parse_delta_json
import os
from parse_robot_description import parse_sdf, format_for_llm
from PIL import Image, ImageFile
import re
from typing import Any

ImageFile.LOAD_TRUNCATED_IMAGES = True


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

        # build pipelines

        # select the model class based on config
        available_models = {
            "ChatGPT": ChatGPT41,
            "ChatGPT55": ChatGPT55,
            "ChatGPT56Sol": ChatGPT56Sol,
            "Llama11B": Llama11B,
            "Llama11B_FP8": Llama11B_FP8,
        }
        try:
            model = available_models[config["model"]]
        except KeyError:
            raise ValueError(
                f"Unknown model: {config['model']}. "
                f"Options: {sorted(available_models)}"
            )

        self.pipeline = model(
            use_history=False,
        )

        # ablation: with use_memory off, no memory is kept at all
        self.use_memory = self.config.get("use_memory", True)

        # set up the memory curator pipeline if configured
        if self.use_memory and "memory_curator_prompt_file" in self.config:
            with open(self.config["memory_curator_prompt_file"], "r") as infile:
                self.memory_curator_prompt = infile.read()
            self.memory_pipeline = self.pipeline.clone()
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
        loaded_history: list[dict] = []
        start_step = 0
        if self.use_memory:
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
        self._pending_memory_futures = []

        # set externally by the interface via run.py
        self.robot_position_str = "Position tracking not available."

        # stores structured data from the most recent __call__
        self.last_interaction = {}
        # the previous step's <think> reasoning, fed back into the next
        # system prompt so the controller can continue its own plans
        self.last_thinking = "(none yet - this is the first step)"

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
        self.simulation_images = {}

        # load AI upscale models if enabled
        upscale_models = None
        if self.config.get("upscale_images", False):
            cprint("Loading super-resolution models...", color=CYAN)
            model_4x, processor_4x = load_model(MODEL_4X)
            model_2x, processor_2x = load_model(MODEL_2X)
            upscale_models = (model_4x, processor_4x, model_2x, processor_2x)

        # determine camera names based on interface type
        interface = self.config.get("interface")
        if interface == "isaac_sim":
            camera_names = self.config.get("sim_cameras", [])
        elif interface == "bluerov":
            from bluerov_interface import CAMERA_NAME

            camera_names = [CAMERA_NAME]
        elif interface == "dingo_ros2":
            camera_names = list(self.config.get("ros2_camera_topics", {}).keys())
        elif interface == "alhakami_limb":
            camera_names = list(self.config.get("cameras", {}).keys())
        elif interface == "blackjack":
            camera_names = ["blackjack_table"]
        else:
            camera_names = []

        for camera_name in camera_names:
            self.monitors[camera_name] = Monitor(
                camera_name,
                self.pipeline.clone(),
                self.monitor_system_prompt,
                meta_analysis_prompt=self.meta_analysis_prompt,
                upscale_models=upscale_models,
            )

    def __call__(self, query: str | None = None) -> str:
        if query is None:
            query = self.default_query

        # join any in-flight memory updates before building the prompt; in
        # practice they finished while the robot was executing the command
        self._wait_for_memory_updates()

        # rebuild the system prompt with current memory and context
        updated_system_prompt = self.controller_system_prompt.format(
            robot_description=self.robot_description,
            tools_definition=self.tools_definition,
            environment_memory=self.environment_memory,
            robot_position=self.robot_position_str,
            react_history=self._history_for_prompt(),
            previous_reasoning=self.last_thinking,
            user_query=query,
        )
        self.pipeline.reset(system_prompt=updated_system_prompt, use_history=True)

        # generate a visual query and collect responses from each monitor
        monitor_prompt = self.pipeline(
            self.controller_to_monitor_prompt, max_new_tokens=8192
        )
        # query all monitors concurrently; each owns its pipeline clone and
        # runs statelessly, so the calls are independent
        active_monitors = []
        for name, monitor in self.monitors.items():
            sim_image = self.simulation_images.get(name)
            if sim_image is None and monitor.current_image is None:
                cprint(
                    f"Skipping monitor {name} - no image available yet",
                    color=GRAY,
                )
                continue
            active_monitors.append((name, monitor, sim_image))

        monitor_responses = list()
        if active_monitors:
            max_workers = self.config.get(
                "max_parallel_monitors", len(active_monitors)
            )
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

        # aggregate responses and generate final output
        monitor_responses_str = "\n".join(monitor_responses)
        response_prompt = self.controller_to_response_prompt.format(
            query_for_monitors=monitor_prompt,
            monitor_responses=monitor_responses_str,
        )
        cprint(f"Monitor responses: {monitor_responses_str}\n", color=CYAN)

        full_response = self.pipeline(response_prompt, max_new_tokens=8192)
        thinking_content = self._extract_thinking_content(full_response)
        if thinking_content:
            self.last_thinking = thinking_content

        # extract the command from <result> tags in the response
        result_match = re.search(r"<result>(.*?)</result>", full_response, re.DOTALL)
        if not result_match:
            raise ValueError(
                "No <result> tags found in the controller response. "
                f"Response started with: {full_response[:500]!r}"
            )
        response = result_match.group(1).strip()
        if thinking_content:
            cprint(f"Controller reasoning: {thinking_content}", color=YELLOW)
        cprint(f"Controller response: {response}", color=YELLOW)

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

        # queued in the background; joined at the start of the next call
        self._update_memory(current_item)

        self.last_interaction = {
            "query": query,
            "monitor_prompt": monitor_prompt,
            "monitor_responses": monitor_responses,
            "thinking_content": thinking_content,
            "command": response,
            # may lag one step behind while the background update runs
            "environment_memory": self.environment_memory,
        }

        return response

    def _extract_thinking_content(self, full_response: str) -> str:
        think_match = re.search(r"<think>(.*?)</think>", full_response, re.DOTALL)
        if think_match:
            return think_match.group(1).strip()
        return ""

    def _generate_robot_description(self, pipeline: Any) -> str | None:
        sdf_file_path = self.config.get("robot_sdf_file")
        if not sdf_file_path or not os.path.exists(sdf_file_path):
            return "Unknown robot."

        robot_data = parse_sdf(sdf_file_path)
        if not robot_data:
            return "Unknown robot."

        detailed_description = format_for_llm(robot_data)

        temp_pipeline = pipeline
        temp_pipeline.reset(
            system_prompt="You are a helpful assistant that creates simplified descriptions of robots based on their technical specifications",
            use_history=False,
        )

        with open(self.config["parser_prompt_file"], "r") as infile:
            parser_prompt = infile.read()

        formatted_prompt = parser_prompt.format(description=detailed_description)
        simplified_description = temp_pipeline(formatted_prompt, max_new_tokens=2048)

        return simplified_description

    def _history_for_prompt(self) -> str:
        # the controller only receives the operation log when memory is
        # enabled; the history is still tracked internally either way so
        # the run logs (action_history.txt, run.jsonl) stay complete
        if not self.use_memory:
            return "History disabled."
        return self._render_react_history()

    def _render_react_history(self) -> str:
        lines = []
        for entry in self._action_history:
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
        try:
            input_prompt = self.memory_update_prompt.format(
                current_step=step,
                registry_summary=self.landmark_memory.summary(),
                current_item=current_item,
            )
            response = self.memory_pipeline(input_prompt, max_new_tokens=8192)
            delta = parse_delta_json(response)
            if delta is None:
                cprint(
                    "Memory update returned unparseable JSON; keeping previous "
                    f"state. Response started with: {response[:200]!r}",
                    color=MAGENTA,
                )
                return
            self.landmark_memory.apply_delta(delta, step)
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

    def _save_memory(self) -> None:
        # atomic write (temp file + rename) so a crash mid-write can never
        # leave a truncated memory file
        if not self.persistent_memory or not self.use_memory:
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
        if not self.use_memory or not hasattr(self, "memory_curator_prompt"):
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

    def close(self) -> None:
        # flush queued memory updates so trailing events are still curated
        self._wait_for_memory_updates()
        self._memory_executor.shutdown(wait=True)
        self._save_memory()

    def get_all_current_images(self) -> list[Image.Image | None]:
        return [monitor.get_current_image() for monitor in self.monitors.values()]

    def record_action_result(self, result: str | None) -> None:
        # fill in the execution result for the most recent action; called by
        # run.py after the interface has executed the command
        if result and self._action_history:
            self._action_history[-1]["result"] = str(result)

    def set_simulation_images(self, images: dict[str, Image.Image]) -> None:
        self.simulation_images = images

    def update_memory_with_event(self, event_info: dict) -> None:
        if (
            not self.use_memory
            or not self.config.get("enable_memory_updates", True)
            or not hasattr(self, "memory_curator_prompt")
        ):
            return

        event_type = event_info.get("type", "unknown")
        event_message = ""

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
        upscale_models: tuple | None = None,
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
        image: Image.Image | None = None,
        n_runs: int = 3,
    ) -> str:
        self._update_image(image=image)

        # upscale into a local copy; current_image keeps the raw frame so a
        # camera dropout never re-upscales an already-upscaled image
        image_for_vlm = self.current_image
        if self.upscale_models is not None and image_for_vlm is not None:
            model_4x, processor_4x, model_2x, processor_2x = self.upscale_models
            image_for_vlm = upscale_image(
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

    def _update_image(self, image: Image.Image | None = None) -> None:
        if image is not None:
            self.set_current_image(image)

    def get_current_image(self) -> Image.Image | None:
        if self.current_image is not None:
            return self.current_image.copy()
        else:
            return None

    def set_current_image(self, image: Image.Image) -> None:
        self.current_image = image
