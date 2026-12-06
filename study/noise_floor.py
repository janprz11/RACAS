# -*- coding: ascii -*-
"""R15: Noise-floor runner.

Repeats an identical initial state M times under configurable frozen
and free components and decoding settings.  Outputs per-component
variability plus the raw runs.  Batched through R11a.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import random
import time
from typing import Any, Callable

from study.batch_runner import (
    BatchCall,
    JobQueue,
    report_throughput,
    run_batch,
)
from step_log import StepLogger, StepRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Variability computation
# ---------------------------------------------------------------------------

def compute_variability(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-component variability from noise-floor results.

    Parameters
    ----------
    results
        List of dicts, each with at least ``"action"`` and optionally
        ``"action_distribution"`` (dict mapping action name to prob)
        and ``"thinking_content"`` (str).

    Returns
    -------
    dict with variability statistics.
    """
    if not results:
        return {
            "n_repetitions": 0,
            "action_counts": {},
            "action_entropy": 0.0,
            "n_unique_actions": 0,
            "n_unique_reasonings": 0,
        }

    # action frequency
    actions = [r.get("action") for r in results if r.get("action")]
    counts = dict(collections.Counter(actions))
    n = len(actions) if actions else 1

    # entropy of action frequencies
    entropy = 0.0
    for c in counts.values():
        p = c / n
        if p > 0:
            entropy -= p * math.log(p)

    # unique reasoning traces
    reasonings = [
        r.get("thinking_content", "") for r in results
    ]
    n_unique_reasonings = len(set(reasonings))

    stats: dict[str, Any] = {
        "n_repetitions": len(results),
        "action_counts": counts,
        "action_entropy": round(entropy, 6),
        "n_unique_actions": len(counts),
        "n_unique_reasonings": n_unique_reasonings,
    }

    # distribution statistics (if R3 readout was used)
    distributions = [
        r["action_distribution"]
        for r in results
        if r.get("action_distribution")
    ]
    if distributions:
        all_actions = sorted(distributions[0].keys())
        mean_dist: dict[str, float] = {a: 0.0 for a in all_actions}
        for d in distributions:
            for a in all_actions:
                mean_dist[a] += d.get(a, 0.0)
        for a in all_actions:
            mean_dist[a] /= len(distributions)

        # per-action variance
        var_dist: dict[str, float] = {a: 0.0 for a in all_actions}
        for d in distributions:
            for a in all_actions:
                diff = d.get(a, 0.0) - mean_dist[a]
                var_dist[a] += diff * diff
        for a in all_actions:
            var_dist[a] /= len(distributions)

        stats["mean_distribution"] = {
            a: round(v, 6) for a, v in mean_dist.items()
        }
        stats["distribution_variance"] = {
            a: round(v, 8) for a, v in var_dist.items()
        }

    return stats


# ---------------------------------------------------------------------------
# State source helpers
# ---------------------------------------------------------------------------

def _load_state_from_log(
    logged_run: str,
    logged_step: int,
) -> dict[str, Any]:
    """Load state from a logged run (R8 replay)."""
    from step_log import load_step_state
    jsonl_path = os.path.join(logged_run, "steps.jsonl")
    if not os.path.exists(jsonl_path):
        # try the path directly
        jsonl_path = logged_run
    return load_step_state(jsonl_path, logged_step)


def _sample_state(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Sample initial conditions from the configured task."""
    from tasks import make_task
    task = make_task(config)
    if task is None:
        raise ValueError(
            "noise_floor source='sample' requires a task to be configured"
        )
    rng = random.Random(seed)
    ic = task.sample_initial_conditions(rng)
    return {
        "robot_pose": ic["robot_pose"],
        "target_pose": ic.get("target_pose"),
        "registry_snapshot": None,
        "action_history": None,
        "previous_reasoning": None,
        "step": 0,
    }


# ---------------------------------------------------------------------------
# Noise-floor runner
# ---------------------------------------------------------------------------

def run_noise_floor(
    config: dict[str, Any],
    mindstorm: Any,
    interface: Any | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run the noise-floor measurement (R15).

    Parameters
    ----------
    config
        Full experiment config dict.
    mindstorm
        A ``Mindstorm`` instance.
    interface
        Simulation interface (None for headless / test runs).
    progress_callback
        Optional ``(index, total)`` callback after each repetition.

    Returns
    -------
    dict with ``variability``, ``throughput``, and ``log_dir``.
    """
    nf_cfg = config.get("noise_floor", {}) or {}
    n_reps = int(nf_cfg.get("n_repetitions", 10))
    freeze_monitors = nf_cfg.get("freeze_monitors", False)
    freeze_reasoning = nf_cfg.get("freeze_reasoning", False)
    use_r3 = nf_cfg.get("use_r3_readout", False)
    source = nf_cfg.get("source", "sample")
    seed = int(nf_cfg.get("seed", 42))

    # generate per-repetition decoding seeds
    decoding_seeds = nf_cfg.get("decoding_seeds")
    if decoding_seeds is None:
        rng = random.Random(seed)
        decoding_seeds = [rng.randint(0, 2**31 - 1) for _ in range(n_reps)]

    # resolve the initial state
    if source == "sample":
        state = _sample_state(config, seed)
    elif source == "logged":
        logged_run = nf_cfg.get("logged_run")
        logged_step = nf_cfg.get("logged_step")
        if logged_run is None or logged_step is None:
            raise ValueError(
                "noise_floor source='logged' requires "
                "'logged_run' and 'logged_step'"
            )
        state = _load_state_from_log(logged_run, int(logged_step))
    elif source == "explicit":
        state = nf_cfg.get("state", {})
        if not state or "robot_pose" not in state:
            raise ValueError(
                "noise_floor source='explicit' requires "
                "'state.robot_pose' in config"
            )
    else:
        raise ValueError(f"Unknown noise_floor source: {source!r}")

    logger.info(
        "R15: noise-floor with %d repetitions (freeze_monitors=%s, "
        "freeze_reasoning=%s)",
        n_reps, freeze_monitors, freeze_reasoning,
    )

    # output directory
    log_dir = nf_cfg.get("log_dir") or os.path.join(
        "logs", f"noise_floor_{int(time.time())}"
    )
    os.makedirs(log_dir, exist_ok=True)
    queue = JobQueue(log_dir)
    step_logger = StepLogger(log_dir, "noise_floor")

    # save config
    with open(os.path.join(log_dir, "noise_floor_config.json"), "w") as f:
        json.dump(nf_cfg, f, indent=2, default=str)

    # set up simulation state once
    if interface is not None:
        reset_fn = getattr(interface, "reset_state", None)
        if reset_fn is not None:
            reset_fn(
                robot_pose=state.get("robot_pose"),
                target_pose=state.get("target_pose"),
            )
        # capture images once
        get_images = getattr(interface, "get_images", None)
        if get_images is not None:
            images = get_images()
            mindstorm.set_simulation_images(images)

    # frozen monitor descriptions (computed on first rep if freeze_monitors)
    frozen_monitor_descs: list[str] | None = None

    raw_results: list[dict[str, Any]] = []
    all_batch_results = []

    for rep in range(n_reps):
        job_id = f"nf_{rep:04d}"

        if queue.is_completed(job_id):
            logger.info("R15: skipping completed rep %d/%d", rep + 1, n_reps)
            continue

        # reset agent state for each repetition (same state every time)
        mindstorm.reset_state(
            registry_dict=state.get("registry_snapshot"),
            action_history=state.get("action_history"),
            previous_reasoning=state.get("previous_reasoning"),
            step=int(state.get("step", 0)),
        )

        # per-rep decoding seed
        dec_seed = decoding_seeds[rep] if rep < len(decoding_seeds) else None
        if dec_seed is not None:
            global_decoding = config.get("decoding", {}) or {}
            ctrl_decoding = config.get("decoding_controller") or global_decoding
            rep_decoding = dict(ctrl_decoding)
            rep_decoding["seed"] = dec_seed
            mindstorm.pipeline.set_decoding_params(rep_decoding)

        t0 = time.monotonic()

        if freeze_monitors and frozen_monitor_descs is not None:
            # skip monitors, inject frozen descriptions and run controller
            # directly via run_batch
            response, li = _run_controller_only(
                mindstorm, frozen_monitor_descs,
            )
        else:
            # full pipeline: monitors + controller
            response = mindstorm()
            li = mindstorm.last_interaction

            if freeze_monitors and frozen_monitor_descs is None:
                frozen_monitor_descs = li.get("monitor_responses")

        elapsed = time.monotonic() - t0

        result_entry = {
            "rep": rep,
            "action": li.get("command"),
            "thinking_content": li.get("thinking_content"),
            "action_distribution": li.get("action_distribution"),
            "latency_s": elapsed,
            "decoding_seed": dec_seed,
        }
        raw_results.append(result_entry)

        # log
        rec = StepRecord("noise_floor", rep)
        rec.set("type", "noise_floor")
        rec.set("repetition", rep)
        rec.set("decoding_seed", dec_seed)

        rec.set_agent_inputs(
            visual_query=li.get("monitor_prompt"),
            monitor_descriptions=li.get("monitor_responses"),
            previous_reasoning=li.get("previous_reasoning"),
            rendered_registry=li.get("environment_memory"),
            registry_version=li.get("registry_version"),
        )
        rec.set_agent_outputs(
            raw_responses={"controller": li.get("full_response")},
            think_content=li.get("thinking_content"),
            parsed_action=li.get("command"),
            action_distribution=li.get("action_distribution"),
            parse_status=li.get("parse_status"),
        )
        if li.get("action_distribution_detail"):
            rec.set(
                "action_distribution_detail",
                li["action_distribution_detail"],
            )

        rec.set("noise_floor_latency_s", elapsed)
        step_logger.write_step(rec)

        queue.mark_completed(job_id, {
            "action": li.get("command"),
            "latency_s": elapsed,
        })

        if progress_callback is not None:
            progress_callback(rep, n_reps)

    # restore default decoding params
    global_decoding = config.get("decoding", {}) or {}
    ctrl_decoding = config.get("decoding_controller") or global_decoding
    mindstorm.pipeline.set_decoding_params(ctrl_decoding)

    # compute variability
    variability = compute_variability(raw_results)

    # write summary
    summary = {
        "type": "noise_floor_summary",
        "variability": variability,
        "raw_results": raw_results,
        "state": {
            "robot_pose": state.get("robot_pose"),
            "target_pose": state.get("target_pose"),
            "step": state.get("step", 0),
        },
        "log_dir": log_dir,
        "timestamp": time.time(),
    }
    step_logger.write_raw(summary)
    logger.info("R15: noise-floor complete -- %s", variability)

    return {
        "variability": variability,
        "raw_results": raw_results,
        "log_dir": log_dir,
    }


# ---------------------------------------------------------------------------
# Helper: controller-only call with frozen monitor descriptions
# ---------------------------------------------------------------------------

def _run_controller_only(
    mindstorm: Any,
    frozen_monitor_descs: list[str],
) -> tuple[str, dict[str, Any]]:
    """Run only the controller with pre-computed monitor descriptions.

    Replicates the second half of ``Mindstorm.__call__()`` without
    running the monitors.  The mindstorm's state (registry, history,
    previous reasoning) must already be set.
    """
    import hashlib

    query = mindstorm.default_query

    # M1: curator barrier
    mindstorm._wait_for_memory_updates()
    registry_version_used = mindstorm._registry_version

    # M2: previous reasoning
    previous_reasoning = (
        mindstorm.last_thinking if mindstorm.use_previous_reasoning
        else "(previous reasoning disabled)"
    )

    # rebuild system prompt
    updated_system_prompt = mindstorm.controller_system_prompt.format(
        robot_description=mindstorm.robot_description,
        tools_definition=mindstorm.tools_definition,
        environment_memory=mindstorm.environment_memory,
        robot_position=mindstorm.robot_position_str,
        react_history=mindstorm._history_for_prompt(),
        previous_reasoning=previous_reasoning,
        user_query=query,
    )
    mindstorm.pipeline.reset(
        system_prompt=updated_system_prompt, use_history=True,
    )

    # skip the monitor call -- use a dummy visual query and frozen descs
    monitor_prompt = "(frozen monitors)"
    monitor_responses_str = "\n".join(frozen_monitor_descs)

    valid = mindstorm._get_valid_actions()
    example_action = next(
        (a for a in sorted(valid) if "rotate_left" in a), sorted(valid)[0]
    )
    example_forward = next(
        (a for a in sorted(valid) if "move_forward" in a), sorted(valid)[0]
    )
    response_prompt = mindstorm.controller_to_response_prompt.format(
        query_for_monitors=monitor_prompt,
        monitor_responses=monitor_responses_str,
        example_action=example_action,
        example_forward_action=example_forward,
    )

    full_response = mindstorm.pipeline(
        response_prompt, max_new_tokens=8192, prefill=True,
    )
    thinking_content = mindstorm._extract_thinking_content(full_response)
    if thinking_content:
        mindstorm.last_thinking = thinking_content

    response, parse_status = mindstorm._parse_action(full_response)

    # R3: action readout (if enabled on the mindstorm)
    action_distribution = None
    action_distribution_detail = None
    if mindstorm._r3_enabled and mindstorm._r3_token_map is not None:
        from study.action_readout import readout as _readout
        readout_payload = list(mindstorm.pipeline.history[:-1])
        action_distribution_result = _readout(
            vlm=mindstorm.pipeline,
            payload=readout_payload,
            action_names=sorted(mindstorm._get_valid_actions()),
            token_map=mindstorm._r3_token_map,
            mode=mindstorm._r3_mode,
            n_samples=mindstorm._r3_n_samples,
            existing_reasoning=thinking_content,
        )
        action_distribution = action_distribution_result.mean_probabilities
        import dataclasses
        action_distribution_detail = dataclasses.asdict(
            action_distribution_result
        )

    # update mindstorm state (same as __call__)
    mindstorm.react_step += 1
    mindstorm._action_history.append(
        {"step": mindstorm.react_step, "command": response, "result": None}
    )

    mindstorm.last_interaction = {
        "query": query,
        "monitor_prompt": monitor_prompt,
        "monitor_responses": frozen_monitor_descs,
        "thinking_content": thinking_content,
        "command": response,
        "parse_status": parse_status,
        "previous_reasoning": previous_reasoning,
        "registry_version": registry_version_used,
        "environment_memory": mindstorm.environment_memory,
        "full_response": full_response,
        "system_prompt_hash": hashlib.sha256(
            updated_system_prompt.encode("utf-8")
        ).hexdigest(),
        "action_distribution": action_distribution,
        "action_distribution_detail": action_distribution_detail,
    }

    return response, mindstorm.last_interaction
