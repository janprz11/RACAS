# -*- coding: ascii -*-
"""R17: Data loader and derived quantities.

Loads R5 step-level JSONL logs into pandas DataFrames and computes
per-step derived quantities for the closed-loop dynamics study.

Usage::

    from study.data_loader import load_run, enrich

    steps, episodes, events = load_run("logs/20261026T120000")
    steps = enrich(steps)
"""

import json
import math
import os
import re
from collections import Counter
from typing import Any

import pandas as pd

from landmark_memory import _slugify
from tasks import _planar_range_bearing


# ---------------------------------------------------------------------------
# Column mapping: JSONL nested sections -> flat DataFrame columns
# ---------------------------------------------------------------------------

_SECTION_MAP: dict[str, dict[str, str]] = {
    "ground_truth": {
        "robot_pose": "gt_robot_pose",
        "robot_velocity": "gt_robot_velocity",
        "settle_status": "gt_settle_status",
        "target_pose": "gt_target_pose",
        "target_velocity": "gt_target_velocity",
        "landmark_poses": "gt_landmark_poses",
    },
    "agent_inputs": {
        "proprioceptive_state": "proprioceptive_state",
        "visual_query": "visual_query",
        "image_refs": "image_refs",
        "monitor_descriptions": "monitor_descriptions",
        "previous_reasoning": "previous_reasoning",
        "rendered_history": "rendered_history",
        "rendered_registry": "rendered_registry",
        "registry_version": "registry_version",
    },
    "agent_outputs": {
        "raw_responses": "raw_responses",
        "think_content": "think_content",
        "parsed_action": "action",
        "action_distribution": "action_distribution",
        "parse_status": "parse_status",
    },
    "state": {
        "registry_snapshot": "registry_snapshot",
        "curator_delta": "curator_delta",
        "curator_merge_result": "curator_merge_result",
        "curator_start_time": "curator_start_time",
        "curator_end_time": "curator_end_time",
    },
    "execution": {
        "hal_command": "hal_command",
        "action_magnitudes": "action_magnitudes",
        "before_pose": "before_pose",
        "after_pose": "after_pose",
        "executed_result": "executed_result",
    },
    "events": {
        "perturbations": "perturbations",
    },
}

# Sections that are dicts in the JSONL (need JSON parsing from Parquet)
_DICT_SECTIONS = set(_SECTION_MAP.keys())

# Top-level keys that are always kept as-is
_TOP_LEVEL_KEEP = {
    "schema_version", "type", "run_id", "step",
    "wall_time_start", "wall_time_end", "wall_time_s",
    "latencies", "token_counts",
}


# ---------------------------------------------------------------------------
# Internal: flatten a single record
# ---------------------------------------------------------------------------

def _flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten a step record's nested sections into prefixed columns."""
    flat: dict[str, Any] = {}

    # Copy top-level keys
    for key in _TOP_LEVEL_KEEP:
        if key in record:
            flat[key] = record[key]

    # Flatten known sections
    for section, mapping in _SECTION_MAP.items():
        section_data = record.get(section)
        if isinstance(section_data, dict):
            for src_key, dst_col in mapping.items():
                flat[dst_col] = section_data.get(src_key)
        else:
            # Section missing -- set all columns to None
            for dst_col in mapping.values():
                flat.setdefault(dst_col, None)

    # Copy custom fields (anything not a known section or top-level key)
    for key, value in record.items():
        if key not in _DICT_SECTIONS and key not in _TOP_LEVEL_KEEP:
            flat[key] = value

    return flat


def _parse_json_if_str(value: Any) -> Any:
    """Parse a JSON string back to a Python object if needed."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


# ---------------------------------------------------------------------------
# Loading functions
# ---------------------------------------------------------------------------

def _load_from_jsonl(jsonl_path: str) -> pd.DataFrame:
    """Load a steps.jsonl file into a DataFrame."""
    records: list[dict[str, Any]] = []
    episode_idx = 0

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            record_type = record.get("type", "step")

            if record_type == "step":
                flat = _flatten_record(record)
                flat["episode"] = episode_idx
                records.append(flat)
            elif record_type == "episode_summary":
                record["episode"] = episode_idx
                records.append(record)
                episode_idx += 1
            else:
                # probe_summary, noise_floor_summary, etc.
                records.append(record)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _load_from_parquet(parquet_path: str) -> pd.DataFrame:
    """Load a Parquet file, parsing JSON-string columns back to dicts."""
    df = pd.read_parquet(parquet_path)

    # Columns that were serialised as JSON strings by consolidate_to_parquet
    json_cols = set()
    for mapping in _SECTION_MAP.values():
        json_cols.update(mapping.keys())
    # Also check the flattened column names
    for mapping in _SECTION_MAP.values():
        json_cols.update(mapping.values())

    for col in df.columns:
        if col in json_cols or col in _DICT_SECTIONS:
            df[col] = df[col].apply(_parse_json_if_str)

    return df


def load_run(
    log_dir: str,
    prefer_parquet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load a single run's log directory.

    Returns:
        (steps_df, episodes_df, events_df)

    Parameters:
        log_dir: Path to the run's log directory (containing steps.jsonl).
        prefer_parquet: If True and a .parquet file exists, load from it
            instead of the JSONL (faster for large runs).
    """
    parquet_path = os.path.join(log_dir, "steps.parquet")
    jsonl_path = os.path.join(log_dir, "steps.jsonl")

    if prefer_parquet and os.path.exists(parquet_path):
        df = _load_from_parquet(parquet_path)
    else:
        df = _load_from_jsonl(jsonl_path)

    if df.empty:
        empty_steps = pd.DataFrame()
        empty_episodes = pd.DataFrame()
        empty_events = pd.DataFrame(columns=["run_id", "step"])
        return empty_steps, empty_episodes, empty_events

    # Split by record type
    steps_df = df[df["type"] == "step"].copy().reset_index(drop=True)
    episodes_df = df[df["type"] == "episode_summary"].copy().reset_index(drop=True)
    events_df = _extract_events(steps_df)

    # Add log_dir for identification
    steps_df["log_dir"] = log_dir
    episodes_df["log_dir"] = log_dir

    return steps_df, episodes_df, events_df


def load_runs(
    log_dirs: list[str],
    prefer_parquet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load multiple runs and concatenate them.

    Each DataFrame gets a ``log_dir`` column for identification.
    """
    all_steps: list[pd.DataFrame] = []
    all_episodes: list[pd.DataFrame] = []
    all_events: list[pd.DataFrame] = []

    for log_dir in log_dirs:
        steps, episodes, events = load_run(log_dir, prefer_parquet=prefer_parquet)
        all_steps.append(steps)
        all_episodes.append(episodes)
        all_events.append(events)

    steps_df = pd.concat(all_steps, ignore_index=True) if all_steps else pd.DataFrame()
    episodes_df = pd.concat(all_episodes, ignore_index=True) if all_episodes else pd.DataFrame()
    events_df = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame(columns=["run_id", "step"])

    return steps_df, episodes_df, events_df


def _extract_events(steps: pd.DataFrame) -> pd.DataFrame:
    """Explode perturbation events into a separate DataFrame."""
    rows: list[dict[str, Any]] = []
    for _, step in steps.iterrows():
        perturbations = step.get("perturbations")
        if not perturbations or not isinstance(perturbations, list):
            continue
        for event in perturbations:
            if isinstance(event, dict):
                rows.append({
                    "run_id": step.get("run_id"),
                    "step": step.get("step"),
                    **event,
                })
    if not rows:
        return pd.DataFrame(columns=["run_id", "step"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------

def add_task_coordinates(steps: pd.DataFrame) -> pd.DataFrame:
    """Add ``range_m`` and ``bearing_deg`` columns from ground truth poses.

    Falls back to precomputed task coordinates in the ``task`` custom
    field when available.  Steps without ground truth get NaN.
    """
    range_vals: list[float] = []
    bearing_vals: list[float] = []

    for _, row in steps.iterrows():
        # Fast path: precomputed task coordinates
        task_info = row.get("task")
        if isinstance(task_info, dict):
            tc = task_info.get("task_coordinates")
            if isinstance(tc, dict) and "range_m" in tc:
                range_vals.append(tc["range_m"])
                bearing_vals.append(tc.get("bearing_deg", float("nan")))
                continue

        # Compute from ground truth poses
        rp = row.get("gt_robot_pose")
        tp = row.get("gt_target_pose")
        if isinstance(rp, dict) and isinstance(tp, dict):
            try:
                rho, beta = _planar_range_bearing(rp, tp)
                range_vals.append(rho)
                bearing_vals.append(beta)
                continue
            except (KeyError, TypeError):
                pass

        range_vals.append(float("nan"))
        bearing_vals.append(float("nan"))

    return steps.assign(range_m=range_vals, bearing_deg=bearing_vals)


def _match_landmarks(
    gt_landmarks: dict[str, Any],
    registry_landmarks: dict[str, Any],
    gt_to_registry_map: dict[str, str] | None = None,
) -> tuple[set[str], dict[str, str]]:
    """Match ground truth landmarks to registry landmarks.

    Returns:
        (matched_gt_ids, registry_to_gt_map)
        where registry_to_gt_map maps registry IDs to ground truth IDs.
    """
    matched_gt: set[str] = set()
    reg_to_gt: dict[str, str] = {}

    if gt_to_registry_map:
        # Explicit mapping: gt_name -> registry_id
        for gt_name, reg_id in gt_to_registry_map.items():
            if gt_name in gt_landmarks and reg_id in registry_landmarks:
                matched_gt.add(gt_name)
                reg_to_gt[reg_id] = gt_name
    else:
        # Fuzzy matching: slugify GT names and match against registry keys
        gt_slugs: dict[str, str] = {}  # slug -> gt_name
        for gt_name in gt_landmarks:
            slug = _slugify(gt_name)
            gt_slugs[slug] = gt_name

        for reg_id in registry_landmarks:
            reg_slug = _slugify(reg_id)
            if reg_slug in gt_slugs:
                gt_name = gt_slugs[reg_slug]
                matched_gt.add(gt_name)
                reg_to_gt[reg_id] = gt_name

    return matched_gt, reg_to_gt


def add_observer_errors(
    steps: pd.DataFrame,
    gt_to_registry_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Add observer-error columns comparing registry to ground truth.

    Columns added: ``registry_size``, ``hallucinated_landmarks``,
    ``missed_landmarks``, ``duplicated_landmarks``.
    """
    sizes: list[Any] = []
    hallucinated: list[Any] = []
    missed: list[Any] = []
    duplicated: list[Any] = []

    for _, row in steps.iterrows():
        registry = row.get("registry_snapshot")
        gt_lm = row.get("gt_landmark_poses")

        if not isinstance(registry, dict) or not isinstance(gt_lm, dict):
            sizes.append(float("nan"))
            hallucinated.append(float("nan"))
            missed.append(float("nan"))
            duplicated.append(float("nan"))
            continue

        landmarks = registry.get("landmarks", {})
        n_reg = len(landmarks)
        sizes.append(n_reg)

        matched_gt, reg_to_gt = _match_landmarks(
            gt_lm, landmarks, gt_to_registry_map
        )

        hallucinated.append(n_reg - len(reg_to_gt))
        missed.append(len(gt_lm) - len(matched_gt))

        # Duplicated: GT IDs matched by more than one registry entry
        gt_counts = Counter(reg_to_gt.values())
        n_dup = sum(c - 1 for c in gt_counts.values() if c > 1)
        duplicated.append(n_dup)

    return steps.assign(
        registry_size=sizes,
        hallucinated_landmarks=hallucinated,
        missed_landmarks=missed,
        duplicated_landmarks=duplicated,
    )


_REVERSAL_PAIRS = {
    ("move_forward", "move_backward"),
    ("move_backward", "move_forward"),
    ("rotate_left", "rotate_right"),
    ("rotate_right", "rotate_left"),
}


def add_reversal_flags(steps: pd.DataFrame) -> pd.DataFrame:
    """Add ``reversal`` and ``abab_member`` columns.

    A reversal at step *t* means the action undoes the previous action.
    ABAB membership marks steps in alternating runs of length >= 4.

    Flags reset at episode boundaries (detected via the ``episode`` column
    or ``run_id`` changes).
    """
    n = len(steps)
    reversals = [False] * n
    abab = [False] * n

    if n == 0:
        return steps.assign(reversal=reversals, abab_member=abab)

    actions = steps["action"].tolist()

    # Determine episode grouping
    if "episode" in steps.columns:
        groups = steps["episode"].tolist()
    elif "run_id" in steps.columns:
        groups = steps["run_id"].tolist()
    else:
        groups = [0] * n

    for i in range(1, n):
        if groups[i] != groups[i - 1]:
            continue  # episode boundary
        a_prev = actions[i - 1]
        a_curr = actions[i]
        if (a_prev, a_curr) in _REVERSAL_PAIRS:
            reversals[i] = True

    # ABAB: alternating runs of length >= 4 within an episode
    for i in range(3, n):
        if groups[i] != groups[i - 1] or groups[i] != groups[i - 2] or groups[i] != groups[i - 3]:
            continue
        if (actions[i - 3] == actions[i - 1]
                and actions[i - 2] == actions[i]
                and (actions[i - 3], actions[i - 2]) in _REVERSAL_PAIRS):
            for j in range(i - 3, i + 1):
                abab[j] = True

    return steps.assign(reversal=reversals, abab_member=abab)


def add_action_entropy(steps: pd.DataFrame) -> pd.DataFrame:
    """Add ``action_entropy`` column from the R3 action distribution.

    Shannon entropy H = -sum(p * log(p)) in nats.
    Steps without a distribution get NaN.
    """
    def _entropy(dist: Any) -> float:
        if not isinstance(dist, dict) or not dist:
            return float("nan")
        total = sum(dist.values())
        if total <= 0:
            return float("nan")
        h = 0.0
        for p in dist.values():
            p_norm = p / total
            if p_norm > 0:
                h -= p_norm * math.log(p_norm)
        return h

    return steps.assign(
        action_entropy=steps["action_distribution"].apply(_entropy)
    )


# Action names for intent extraction
_VALID_ACTIONS = {
    "move_forward", "move_backward", "rotate_left", "rotate_right",
    "move_forward_small", "move_forward_large",
    "move_backward_small", "move_backward_large",
    "rotate_left_small", "rotate_left_large",
    "rotate_right_small", "rotate_right_large",
    "task_complete",
}

_INTENT_RE = re.compile(
    r"(?:I (?:will|should|need to|am going to)|I'll|let me|plan to)\s+"
    r"(move_forward|move_backward|rotate_left|rotate_right"
    r"|move_forward_small|move_forward_large"
    r"|move_backward_small|move_backward_large"
    r"|rotate_left_small|rotate_left_large"
    r"|rotate_right_small|rotate_right_large"
    r"|task_complete)",
    re.IGNORECASE,
)


def add_intended_action(steps: pd.DataFrame) -> pd.DataFrame:
    """Add ``intended_action`` column extracted from previous reasoning.

    Best-effort heuristic: looks for action names near intent phrases
    (\"I should\", \"I will\", etc.) in ``previous_reasoning``.
    Returns None where no clear intent is found.
    """
    def _extract(reasoning: Any) -> str | None:
        if not isinstance(reasoning, str) or not reasoning:
            return None
        m = _INTENT_RE.search(reasoning)
        if m:
            return m.group(1).lower()
        # Fallback: check for action names mentioned anywhere in reasoning
        # (less confident, but captures "move_forward is the right choice")
        for action in _VALID_ACTIONS:
            if action in reasoning.lower():
                return action
        return None

    return steps.assign(
        intended_action=steps["previous_reasoning"].apply(_extract)
    )


def enrich(
    steps: pd.DataFrame,
    gt_to_registry_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Apply all derived-quantity functions to a steps DataFrame."""
    steps = add_task_coordinates(steps)
    steps = add_observer_errors(steps, gt_to_registry_map=gt_to_registry_map)
    steps = add_reversal_flags(steps)
    steps = add_action_entropy(steps)
    steps = add_intended_action(steps)
    return steps
