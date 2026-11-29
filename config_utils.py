# -*- coding: ascii -*-
"""R1: experiment configuration, validation, and reproducibility utilities."""

import hashlib
import json
import logging
import os
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

# Keys that every study config must set explicitly.  base.yaml defaults
# are not considered sufficient for study configs because changes to
# base.yaml would silently alter the experiment.
REQUIRED_STUDY_KEYS: list[str] = [
    "algorithm",
    "model",
    "interface",
    "n_monitor_runs",
    "use_memory",
    "use_registry",
    "use_action_history",
    "use_previous_reasoning",
    "persistent_memory",
    "parse_mode",
    "parse_max_reasks",
    "num_episodes",
    "max_instructions",
]


def validate_config(config: dict[str, Any], strict: bool = False) -> list[str]:
    """Check config for missing or unknown keys.

    Returns a list of warning/error messages.  When *strict* is True,
    raises ValueError on the first error.
    """
    issues: list[str] = []

    # required keys
    for key in REQUIRED_STUDY_KEYS:
        if key not in config:
            msg = f"Missing required config key: {key}"
            issues.append(msg)

    # decoding block
    if "decoding" not in config:
        issues.append("Missing 'decoding' block")
    elif not isinstance(config.get("decoding"), dict):
        issues.append("'decoding' must be a mapping")

    # settle block (only required for Isaac Sim)
    if config.get("interface") == "isaac_sim" and "settle" not in config:
        issues.append("Missing 'settle' block (required for isaac_sim)")

    # R7: sim_delay block
    delay = config.get("sim_delay")
    if delay is not None and isinstance(delay, dict):
        mode = delay.get("mode", "zero")
        if mode not in ("zero", "fixed", "scaled_latency"):
            issues.append(
                f"sim_delay.mode must be 'zero', 'fixed', or "
                f"'scaled_latency', got {mode!r}"
            )

    # R9: task block
    task = config.get("task")
    if task is not None and isinstance(task, dict):
        task_type = task.get("type")
        valid_types = (None, "visual_approach", "station_keeping")
        if task_type not in valid_types:
            issues.append(
                f"task.type must be one of {valid_types}, got {task_type!r}"
            )

    # prompt files
    prompt_keys = [
        "controller_system_prompt_file",
        "monitor_system_prompt_file",
        "controller_to_monitor_prompt_file",
        "controller_to_response_prompt_file",
        "tools_definition_file",
        "memory_update_prompt_file",
        "memory_curator_prompt_file",
    ]
    for key in prompt_keys:
        path = config.get(key)
        if path and not os.path.isfile(path):
            issues.append(f"Prompt file not found: {key}={path!r}")

    if strict and issues:
        raise ValueError(
            "Config validation failed:\n" + "\n".join(f"  - {i}" for i in issues)
        )
    return issues


def config_hash(config: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of the config dict.

    Keys are sorted recursively so that dict ordering is irrelevant.
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_id(config: dict[str, Any], repetition: int = 0) -> str:
    """Deterministic run ID from (config_hash, repetition).

    Format: first 12 hex chars of hash + '_r' + repetition index.
    """
    h = config_hash(config)
    return f"{h[:12]}_r{repetition:03d}"


def prompt_hashes(config: dict[str, Any]) -> dict[str, str]:
    """SHA-256 hashes of every prompt template file referenced in config."""
    prompt_keys = [
        "controller_system_prompt_file",
        "monitor_system_prompt_file",
        "controller_to_monitor_prompt_file",
        "controller_to_response_prompt_file",
        "tools_definition_file",
        "default_query_file",
        "memory_update_prompt_file",
        "meta_analysis_prompt_file",
        "command_execution_event_file",
        "object_detection_event_file",
        "memory_curator_prompt_file",
        "parser_prompt_file",
    ]
    hashes: dict[str, str] = {}
    for key in prompt_keys:
        path = config.get(key)
        if path and os.path.isfile(path):
            with open(path, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            hashes[key] = h
    return hashes


def git_info() -> dict[str, Any]:
    """Capture git commit, branch, and dirty-tree flag."""
    info: dict[str, Any] = {}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=5
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, timeout=5
        ).strip()
        # dirty-tree: non-empty output means uncommitted changes
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, timeout=5
        ).strip()
        info["dirty"] = bool(status)
    except (FileNotFoundError, subprocess.SubprocessError):
        info["error"] = "git not available"
    return info


def library_versions() -> dict[str, str]:
    """Capture versions of key libraries."""
    versions: dict[str, str] = {"python": sys.version}
    for name in [
        "torch",
        "transformers",
        "openai",
        "omegaconf",
        "hydra",
        "numpy",
        "PIL",
    ]:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass
    return versions


def save_run_metadata(
    run_log_dir: str,
    config: dict[str, Any],
) -> None:
    """Save resolved config, git info, prompt hashes, and library versions.

    Everything is written inside the run's log directory so that each run
    is fully self-describing.
    """
    os.makedirs(run_log_dir, exist_ok=True)

    # resolved config
    config_path = os.path.join(run_log_dir, "resolved_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)

    # metadata
    meta = {
        "config_hash": config_hash(config),
        "git": git_info(),
        "prompt_hashes": prompt_hashes(config),
        "library_versions": library_versions(),
    }
    meta_path = os.path.join(run_log_dir, "run_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Run metadata saved to %s", run_log_dir)
