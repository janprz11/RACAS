# -*- coding: ascii -*-
"""R5: Step-level logging schema.

Defines the versioned schema for per-step JSONL records and provides
utilities for writing, validating, and consolidating them.

Schema version 1.0 fields (see closed_loop_study_requirements.md, R5):

  Identity and timing:
    run_id, step, sim_time, wall_time, per_module_latency, token_counts, retries

  Ground truth (simulation only):
    robot_pose, robot_velocity, settle_status, target_pose, target_velocity,
    landmark_poses

  Agent inputs:
    proprioceptive_state, visual_query, image_refs, monitor_descriptions,
    rendered_prompts (hash + content-addressed store), previous_reasoning,
    rendered_history, rendered_registry, registry_version

  Agent outputs:
    raw_responses, think_content, parsed_action, action_distribution,
    parse_status

  State:
    registry_snapshot, curator_delta, curator_merge_result,
    curator_timing

  Execution:
    hal_command, action_magnitudes, before_pose, after_pose, executed_result

  Events:
    perturbations applied
"""

import hashlib
import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"


class StepRecord:
    """Accumulates data for a single step and serialises to a dict."""

    def __init__(self, run_id: str, step: int) -> None:
        self._data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "type": "step",
            "run_id": run_id,
            "step": step,
            "wall_time_start": time.time(),
        }
        self._latencies: dict[str, float] = {}
        self._token_counts: dict[str, dict[str, int]] = {}

    # -- timing helpers -------------------------------------------------------

    def start_timer(self, label: str) -> None:
        self._latencies[label + "_start"] = time.time()

    def stop_timer(self, label: str) -> None:
        start = self._latencies.pop(label + "_start", None)
        if start is not None:
            self._latencies[label + "_s"] = round(time.time() - start, 4)

    def record_tokens(self, role: str, prompt: int, completion: int) -> None:
        self._token_counts[role] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
        }

    # -- section setters ------------------------------------------------------

    def set_ground_truth(
        self,
        robot_pose: dict[str, Any] | None = None,
        robot_velocity: dict[str, Any] | None = None,
        settle_status: dict[str, Any] | None = None,
        target_pose: dict[str, Any] | None = None,
        target_velocity: dict[str, Any] | None = None,
        landmark_poses: dict[str, Any] | None = None,
    ) -> None:
        self._data["ground_truth"] = {
            "robot_pose": robot_pose,
            "robot_velocity": robot_velocity,
            "settle_status": settle_status,
            "target_pose": target_pose,
            "target_velocity": target_velocity,
            "landmark_poses": landmark_poses,
        }

    def set_agent_inputs(
        self,
        proprioceptive_state: str | None = None,
        visual_query: str | None = None,
        image_refs: list[str] | None = None,
        monitor_descriptions: list[str] | None = None,
        previous_reasoning: str | None = None,
        rendered_history: str | None = None,
        rendered_registry: str | None = None,
        registry_version: int | None = None,
    ) -> None:
        self._data["agent_inputs"] = {
            "proprioceptive_state": proprioceptive_state,
            "visual_query": visual_query,
            "image_refs": image_refs,
            "monitor_descriptions": monitor_descriptions,
            "previous_reasoning": previous_reasoning,
            "rendered_history": rendered_history,
            "rendered_registry": rendered_registry,
            "registry_version": registry_version,
        }

    def set_agent_outputs(
        self,
        raw_responses: dict[str, str] | None = None,
        think_content: str | None = None,
        parsed_action: str | None = None,
        action_distribution: dict[str, float] | None = None,
        parse_status: str | None = None,
    ) -> None:
        self._data["agent_outputs"] = {
            "raw_responses": raw_responses,
            "think_content": think_content,
            "parsed_action": parsed_action,
            "action_distribution": action_distribution,
            "parse_status": parse_status,
        }

    def set_state(
        self,
        registry_snapshot: dict[str, Any] | None = None,
        curator_delta: dict[str, Any] | None = None,
        curator_merge_result: str | None = None,
        curator_start_time: float | None = None,
        curator_end_time: float | None = None,
    ) -> None:
        self._data["state"] = {
            "registry_snapshot": registry_snapshot,
            "curator_delta": curator_delta,
            "curator_merge_result": curator_merge_result,
            "curator_start_time": curator_start_time,
            "curator_end_time": curator_end_time,
        }

    def set_execution(
        self,
        hal_command: str | None = None,
        action_magnitudes: dict[str, Any] | None = None,
        before_pose: dict[str, Any] | None = None,
        after_pose: dict[str, Any] | None = None,
        executed_result: str | None = None,
        frame_counts: dict[str, int] | None = None,
    ) -> None:
        self._data["execution"] = {
            "hal_command": hal_command,
            "action_magnitudes": action_magnitudes,
            "before_pose": before_pose,
            "after_pose": after_pose,
            "executed_result": executed_result,
            "frame_counts": frame_counts,
        }

    def set_events(self, perturbations: list[dict[str, Any]] | None = None) -> None:
        self._data["events"] = {
            "perturbations": perturbations or [],
        }

    def set(self, key: str, value: Any) -> None:
        """Set an arbitrary top-level key (for extensibility)."""
        self._data[key] = value

    # -- finalise and emit ----------------------------------------------------

    def finalise(self) -> dict[str, Any]:
        """Produce the final dict for serialisation."""
        self._data["wall_time_end"] = time.time()
        self._data["wall_time_s"] = round(
            self._data["wall_time_end"] - self._data["wall_time_start"], 4
        )
        self._data["latencies"] = {
            k: v for k, v in self._latencies.items() if not k.endswith("_start")
        }
        self._data["token_counts"] = self._token_counts
        return self._data


class EpisodeSummary:
    """R5 episode summary record."""

    def __init__(
        self,
        run_id: str,
        outcome: str,
        termination_reason: str,
        steps: int,
        censored: bool = False,
        initial_state: dict[str, Any] | None = None,
    ) -> None:
        self._data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "type": "episode_summary",
            "run_id": run_id,
            "outcome": outcome,
            "termination_reason": termination_reason,
            "steps": steps,
            "censored": censored,
            "initial_state": initial_state or {},
            "wall_time": time.time(),
        }

    def to_dict(self) -> dict[str, Any]:
        return self._data


class StepLogger:
    """Manages the JSONL log file for a run."""

    def __init__(self, log_dir: str, run_id: str) -> None:
        self.log_dir = log_dir
        self.run_id = run_id
        os.makedirs(log_dir, exist_ok=True)
        self.jsonl_path = os.path.join(log_dir, "steps.jsonl")

    def write_step(self, record: StepRecord) -> None:
        data = record.finalise()
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(data, default=str) + "\n")

    def write_summary(self, summary: EpisodeSummary) -> None:
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(summary.to_dict(), default=str) + "\n")

    def write_raw(self, record: dict[str, Any]) -> None:
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")


def validate_step_record(record: dict[str, Any]) -> list[str]:
    """Check a step record dict against the schema. Returns issues."""
    issues: list[str] = []
    if record.get("schema_version") != SCHEMA_VERSION:
        issues.append(
            f"Schema version mismatch: {record.get('schema_version')} "
            f"!= {SCHEMA_VERSION}"
        )
    if record.get("type") != "step":
        issues.append(f"Expected type='step', got {record.get('type')!r}")
    for required in ["run_id", "step"]:
        if required not in record:
            issues.append(f"Missing required field: {required}")
    return issues


def content_hash(text: str) -> str:
    """SHA-256 hash of text content for content-addressed storage."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_step_state(jsonl_path: str, step: int) -> dict[str, Any]:
    """R8: load sim + agent state at a given step from a JSONL run log.

    Returns a dict with keys suitable for passing to
    ``IsaacSimInterface.reset_state()`` and ``Mindstorm.reset_state()``::

        {
            "robot_pose": {...},
            "target_pose": {...},
            "registry_snapshot": {...},
            "action_history": [...],
            "previous_reasoning": "...",
            "step": int,
        }

    Raises ``ValueError`` if the step is not found.
    """
    with open(jsonl_path) as f:
        for line in f:
            record = json.loads(line)
            if record.get("type") != "step":
                continue
            if record.get("step") == step:
                gt = record.get("ground_truth", {}) or {}
                state = record.get("state", {}) or {}
                agent_in = record.get("agent_inputs", {}) or {}
                return {
                    "robot_pose": gt.get("robot_pose"),
                    "target_pose": gt.get("target_pose"),
                    "registry_snapshot": state.get("registry_snapshot"),
                    "action_history": record.get("action_history"),
                    "rendered_history": agent_in.get("rendered_history"),
                    "previous_reasoning": agent_in.get(
                        "previous_reasoning"
                    ),
                    "step": step,
                }
    raise ValueError(f"Step {step} not found in {jsonl_path}")


def consolidate_to_parquet(
    jsonl_path: str, parquet_path: str | None = None
) -> str:
    """Read steps.jsonl and write a consolidated Parquet file.

    Nested dicts and lists are stored as JSON strings in the Parquet
    columns to avoid schema explosion from deeply nested structures.

    Returns the path of the written Parquet file.
    """
    import pandas as pd

    if parquet_path is None:
        parquet_path = jsonl_path.replace(".jsonl", ".parquet")

    records: list[dict[str, Any]] = []
    with open(jsonl_path) as f:
        for line in f:
            record = json.loads(line)
            flat: dict[str, Any] = {}
            for key, value in record.items():
                if isinstance(value, (dict, list)):
                    flat[key] = json.dumps(value, default=str)
                else:
                    flat[key] = value
            records.append(flat)

    df = pd.DataFrame(records)
    df.to_parquet(parquet_path, engine="pyarrow", index=False)
    logger.info("Consolidated %d records to %s", len(records), parquet_path)
    return parquet_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3 or sys.argv[1] != "consolidate":
        print(
            "Usage: python step_log.py consolidate <log_dir> [output.parquet]"
        )
        sys.exit(1)

    log_dir = sys.argv[2]
    _jsonl = os.path.join(log_dir, "steps.jsonl")
    _pq = sys.argv[3] if len(sys.argv) > 3 else None
    out = consolidate_to_parquet(_jsonl, _pq)
    print(f"Written: {out}")
