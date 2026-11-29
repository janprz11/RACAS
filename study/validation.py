# -*- coding: ascii -*-
"""R19: Validation checks.

Post-hoc validation of logged experiment data: schema validation,
state completeness, R3 readout versus sampling, and determinism.

Usage::

    from validation import validate_schema, validate_all

    issues = validate_schema("logs/20261026T120000")
    result = validate_all("logs/20261026T120000")
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

_STEP_REQUIRED_TOP = {
    "schema_version", "type", "run_id", "step",
    "wall_time_start", "wall_time_end", "wall_time_s",
}

_STEP_REQUIRED_SECTIONS = {
    "agent_inputs", "agent_outputs",
}

_AGENT_INPUTS_REQUIRED = {
    "previous_reasoning", "registry_version",
}

_AGENT_OUTPUTS_REQUIRED = {
    "parsed_action", "parse_status",
}

_EPISODE_SUMMARY_REQUIRED = {
    "schema_version", "type", "run_id", "outcome",
    "termination_reason", "steps", "censored",
}

# Fields required for state completeness (prompt reconstruction)
_COMPLETENESS_AGENT_INPUTS = {
    "previous_reasoning", "rendered_history", "rendered_registry",
    "registry_version", "visual_query",
}


# ---------------------------------------------------------------------------
# 1. Schema validation
# ---------------------------------------------------------------------------

def validate_schema(log_dir: str) -> list[dict[str, Any]]:
    """Check every record in steps.jsonl against the R5 schema.

    Returns a list of issue dicts (empty = all valid).  Each issue has
    keys: ``record_index``, ``step``, ``type``, ``field``, ``issue``.
    """
    jsonl_path = os.path.join(log_dir, "steps.jsonl")
    issues: list[dict[str, Any]] = []

    with open(jsonl_path) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                issues.append({
                    "record_index": idx,
                    "step": None,
                    "type": None,
                    "field": None,
                    "issue": f"Invalid JSON: {e}",
                })
                continue

            rec_type = record.get("type")
            step = record.get("step")

            if rec_type == "step":
                issues.extend(
                    _validate_step_record(record, idx, step)
                )
            elif rec_type == "episode_summary":
                issues.extend(
                    _validate_episode_summary(record, idx)
                )
            # Other types (probe_summary, noise_floor_summary) are not
            # schema-validated -- they are extension records.

    return issues


def validate_schema_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate a list of already-parsed records (for testing)."""
    issues: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        rec_type = record.get("type")
        step = record.get("step")
        if rec_type == "step":
            issues.extend(_validate_step_record(record, idx, step))
        elif rec_type == "episode_summary":
            issues.extend(_validate_episode_summary(record, idx))
    return issues


def _validate_step_record(
    record: dict[str, Any],
    idx: int,
    step: Any,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    def _issue(field: str, msg: str) -> None:
        issues.append({
            "record_index": idx,
            "step": step,
            "type": "step",
            "field": field,
            "issue": msg,
        })

    # Top-level required fields
    for field in _STEP_REQUIRED_TOP:
        if field not in record:
            _issue(field, f"Missing required field: {field}")

    # Schema version check
    if record.get("schema_version") != "1.0":
        _issue(
            "schema_version",
            f"Expected '1.0', got {record.get('schema_version')!r}",
        )

    # Required sections
    for section in _STEP_REQUIRED_SECTIONS:
        if section not in record or not isinstance(record.get(section), dict):
            _issue(section, f"Missing or non-dict section: {section}")

    # Fields within agent_inputs
    ai = record.get("agent_inputs")
    if isinstance(ai, dict):
        for field in _AGENT_INPUTS_REQUIRED:
            if field not in ai:
                _issue(
                    f"agent_inputs.{field}",
                    f"Missing required field in agent_inputs: {field}",
                )

    # Fields within agent_outputs
    ao = record.get("agent_outputs")
    if isinstance(ao, dict):
        for field in _AGENT_OUTPUTS_REQUIRED:
            if field not in ao:
                _issue(
                    f"agent_outputs.{field}",
                    f"Missing required field in agent_outputs: {field}",
                )

    return issues


def _validate_episode_summary(
    record: dict[str, Any],
    idx: int,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for field in _EPISODE_SUMMARY_REQUIRED:
        if field not in record:
            issues.append({
                "record_index": idx,
                "step": None,
                "type": "episode_summary",
                "field": field,
                "issue": f"Missing required field: {field}",
            })
    return issues


# ---------------------------------------------------------------------------
# 2. State completeness
# ---------------------------------------------------------------------------

def validate_completeness(log_dir: str) -> list[dict[str, Any]]:
    """Verify logged state is sufficient for prompt reconstruction.

    Checks that every step record contains the fields needed to
    reconstruct the exact inputs to every module (R5 acceptance).
    Does NOT replay -- it verifies field presence only.

    Returns a list of issue dicts (empty = complete).
    """
    jsonl_path = os.path.join(log_dir, "steps.jsonl")
    issues: list[dict[str, Any]] = []

    with open(jsonl_path) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("type") != "step":
                continue

            step = record.get("step")

            def _issue(field: str, msg: str) -> None:
                issues.append({
                    "record_index": idx,
                    "step": step,
                    "field": field,
                    "issue": msg,
                })

            # system_prompt_hash must be present for cross-run comparison
            if "system_prompt_hash" not in record:
                _issue("system_prompt_hash", "Missing system_prompt_hash")

            # agent_inputs must have all completeness fields
            ai = record.get("agent_inputs")
            if not isinstance(ai, dict):
                _issue("agent_inputs", "Missing agent_inputs section")
            else:
                for field in _COMPLETENESS_AGENT_INPUTS:
                    if field not in ai:
                        _issue(
                            f"agent_inputs.{field}",
                            f"Missing completeness field: {field}",
                        )

            # state.registry_snapshot must be present
            state = record.get("state")
            if not isinstance(state, dict):
                _issue("state", "Missing state section")
            elif "registry_snapshot" not in state:
                _issue(
                    "state.registry_snapshot",
                    "Missing registry_snapshot for state reconstruction",
                )

            # action_history custom field must be present
            if "action_history" not in record:
                _issue("action_history", "Missing action_history custom field")

    return issues


# ---------------------------------------------------------------------------
# 3. R3 readout vs sampling validation
# ---------------------------------------------------------------------------

def validate_readout_vs_sampling(
    readout_distributions: list[dict[str, float]],
    sampled_actions: list[str],
    action_names: list[str],
    tv_threshold: float = 0.15,
) -> dict[str, Any]:
    """Compare R3 readout distributions against empirical frequencies.

    Parameters
    ----------
    readout_distributions
        List of dicts mapping action names to probabilities (from R3).
    sampled_actions
        List of action names from free generation on the same states.
    action_names
        Sorted list of all valid action names.
    tv_threshold
        Total variation distance threshold for pass/fail.

    Returns
    -------
    Dict with: ``empirical``, ``mean_readout``, ``per_action_discrepancy``,
    ``total_variation``, ``kl_divergence``, ``passed``.
    """
    n_samples = len(sampled_actions)

    # Empirical frequency distribution
    counts = Counter(sampled_actions)
    empirical: dict[str, float] = {}
    for action in action_names:
        empirical[action] = counts.get(action, 0) / max(n_samples, 1)

    # Mean readout distribution
    mean_readout: dict[str, float] = {a: 0.0 for a in action_names}
    n_readouts = len(readout_distributions)
    if n_readouts > 0:
        for dist in readout_distributions:
            for action in action_names:
                mean_readout[action] += dist.get(action, 0.0)
        for action in action_names:
            mean_readout[action] /= n_readouts

    # Per-action absolute discrepancy
    discrepancy: dict[str, float] = {}
    for action in action_names:
        discrepancy[action] = abs(mean_readout[action] - empirical[action])

    # Total variation distance: 0.5 * sum(|p - q|)
    tv = 0.5 * sum(discrepancy.values())

    # KL divergence: D(readout || empirical) with Laplace smoothing
    epsilon = 1e-8
    kl = 0.0
    for action in action_names:
        p = mean_readout[action] + epsilon
        q = empirical[action] + epsilon
        kl += p * math.log(p / q)

    return {
        "empirical": empirical,
        "mean_readout": mean_readout,
        "per_action_discrepancy": discrepancy,
        "total_variation": tv,
        "kl_divergence": kl,
        "n_readouts": n_readouts,
        "n_samples": n_samples,
        "tv_threshold": tv_threshold,
        "passed": tv <= tv_threshold,
    }


# ---------------------------------------------------------------------------
# 4. Determinism check
# ---------------------------------------------------------------------------

def validate_determinism(
    log_dir_a: str,
    log_dir_b: str,
) -> list[dict[str, Any]]:
    """Compare two runs and verify system_prompt_hash matches at every step.

    Returns a list of mismatch dicts (empty = deterministic).
    """
    path_a = os.path.join(log_dir_a, "steps.jsonl")
    path_b = os.path.join(log_dir_b, "steps.jsonl")

    steps_a = _load_step_hashes(path_a)
    steps_b = _load_step_hashes(path_b)

    issues: list[dict[str, Any]] = []

    # Check step count mismatch
    if len(steps_a) != len(steps_b):
        issues.append({
            "step": None,
            "issue": (
                f"Step count mismatch: run_a has {len(steps_a)} steps, "
                f"run_b has {len(steps_b)} steps"
            ),
        })

    # Compare hashes at each step
    for i in range(min(len(steps_a), len(steps_b))):
        sa = steps_a[i]
        sb = steps_b[i]
        hash_a = sa.get("system_prompt_hash")
        hash_b = sb.get("system_prompt_hash")

        if hash_a != hash_b:
            issues.append({
                "step": sa.get("step", i),
                "issue": (
                    f"Hash mismatch: "
                    f"{(hash_a or 'None')[:16]}... vs "
                    f"{(hash_b or 'None')[:16]}..."
                ),
                "hash_a": hash_a,
                "hash_b": hash_b,
            })

    return issues


def _load_step_hashes(jsonl_path: str) -> list[dict[str, Any]]:
    """Load step records with their system_prompt_hash."""
    steps: list[dict[str, Any]] = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("type") == "step":
                steps.append({
                    "step": record.get("step"),
                    "system_prompt_hash": record.get("system_prompt_hash"),
                })
    return steps


# ---------------------------------------------------------------------------
# 5. Convenience: validate all
# ---------------------------------------------------------------------------

def validate_all(log_dir: str) -> dict[str, Any]:
    """Run schema + completeness checks on a single log directory.

    Returns a summary dict with ``schema_issues``, ``completeness_issues``,
    and ``passed`` (True if both are empty).
    """
    schema_issues = validate_schema(log_dir)
    completeness_issues = validate_completeness(log_dir)

    return {
        "schema_issues": schema_issues,
        "completeness_issues": completeness_issues,
        "n_schema_issues": len(schema_issues),
        "n_completeness_issues": len(completeness_issues),
        "passed": len(schema_issues) == 0 and len(completeness_issues) == 0,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="R19: Validate experiment logs."
    )
    sub = parser.add_subparsers(dest="command")

    p_schema = sub.add_parser("schema", help="Schema validation")
    p_schema.add_argument("log_dir")

    p_complete = sub.add_parser("completeness", help="State completeness check")
    p_complete.add_argument("log_dir")

    p_determ = sub.add_parser("determinism", help="Cross-run determinism check")
    p_determ.add_argument("log_dir_a")
    p_determ.add_argument("log_dir_b")

    p_all = sub.add_parser("all", help="Run all checks on one log dir")
    p_all.add_argument("log_dir")

    args = parser.parse_args()

    if args.command == "schema":
        issues = validate_schema(args.log_dir)
        _print_issues("Schema validation", issues)
    elif args.command == "completeness":
        issues = validate_completeness(args.log_dir)
        _print_issues("State completeness", issues)
    elif args.command == "determinism":
        issues = validate_determinism(args.log_dir_a, args.log_dir_b)
        _print_issues("Determinism check", issues)
    elif args.command == "all":
        result = validate_all(args.log_dir)
        print(f"Schema issues:       {result['n_schema_issues']}")
        print(f"Completeness issues: {result['n_completeness_issues']}")
        print(f"Passed:              {result['passed']}")
        if not result["passed"]:
            _print_issues("Schema", result["schema_issues"])
            _print_issues("Completeness", result["completeness_issues"])
    else:
        parser.print_help()


def _print_issues(label: str, issues: list[dict[str, Any]]) -> None:
    if not issues:
        print(f"{label}: PASSED (0 issues)")
    else:
        print(f"{label}: FAILED ({len(issues)} issues)")
        for iss in issues[:20]:  # cap output
            step = iss.get("step", "?")
            field = iss.get("field", "")
            msg = iss.get("issue", "")
            print(f"  step {step}: [{field}] {msg}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")


if __name__ == "__main__":
    main()
