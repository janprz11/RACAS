#!/usr/bin/env python
# -*- coding: ascii -*-

import argparse
import csv
import glob
import json
import numpy as np
import os
import random
import re
from scipy.stats import mannwhitneyu
from typing import Any

# the three Isaac Sim conditions of 2026-09-15; the run log CSV and the
# distance log are both appended at run end, so their rows share an order and
# a run directory is matched to its row through the elapsed time
CONDITIONS = {
    "memory": {
        "label": "full",
        "run_log": "results/isaac_sim_sim100_memory/mindstorm_run_log.csv",
        "distance_log": "results/isaac_sim_sim100_memory/distance_log.csv",
        "log_glob": "logs/2026-09-15T*_sim100_memory_j*",
        "has_memory": True,
    },
    "no_memory": {
        "label": "no memory",
        "run_log": "results/isaac_sim_sim100_no_memory/mindstorm_run_log.csv",
        "distance_log": "results/isaac_sim_sim100_no_memory/distance_log.csv",
        "log_glob": "logs/2026-09-15T*_sim100_no_memory_j*",
        "has_memory": False,
    },
    "fw_only_memory": {
        "label": "single camera",
        "run_log": "results/isaac_sim_sim100_fw_only_memory/mindstorm_run_log.csv",
        "distance_log": "results/isaac_sim_sim100_fw_only_memory/distance_log.csv",
        "log_glob": "logs/2026-09-15T*_sim100_fw_only_memory_j*",
        "has_memory": True,
    },
}
OPPOSITES = {
    "rotate_left": "rotate_right",
    "rotate_right": "rotate_left",
    "move_forward": "move_backward",
    "move_backward": "move_forward",
}
STALL_STEPS = 20

# a landmark entry in the controller-facing memory block
REGISTRY_ENTRY = re.compile(
    r"^- (?P<id>[a-z0-9_]+) \((?P<desc>.*?)\) - "
    r"(?P<status>IN VIEW|last seen (?P<age>\d+) steps? ago|STALE)"
    r"(?:, (?P<camera>\w+))?",
    re.M,
)
# words in the reasoning trace that signal a consultation of the memory
MEMORY_WORDS = re.compile(
    r"\b(memory|remembered|registry|stored|previously|earlier|"
    r"known (?:landmark|location|area|cluster|position|extinguisher))\b",
    re.I,
)
# phrases by which the reasoning leans on a sighting that is not current
REMEMBERED_SIGHTING = re.compile(
    r"\b(?:one|two|three|four|five|\d+) steps? ago\b|"
    r"(?:seen|observed|noted|reported|sighted) (?:only )?(?:one|a|\d+) steps? (?:ago|earlier|before)|"
    r"previously (?:observed|seen|noted|reported|identified|sighted)|"
    r"(?:most )?recently (?:observed|seen|sighted)|last (?:seen|observed|sighted)|"
    r"recent memory|earlier (?:sighting|observation|candidate)|"
    r"prior (?:sighting|candidate|observation)|"
    r"(?:not|no longer) (?:currently |presently )?(?:in|within) (?:the |any )?(?:current |present )?"
    r"(?:view|frame|field of view)|out of view|"
    r"none of (?:those|these|the) landmarks",
    re.I,
)
# registry ids that denote the target or a target candidate: they name the
# extinguisher or a red cylindrical item, and are not a neighbour named
# through it (e.g. "yellow_extinguisher_panel")
TARGET_ID = re.compile(r"extinguisher|red_\w*(cylind|item|candidate|object|vertical)")
NEIGHBOUR_ID = re.compile(
    r"panel|guard|bracket|post|upright|marker|rail|fixture|column|plate|sign|base"
)
# visual query indicators
QUERY_EXPLORE = re.compile(
    r"which wall|unexplored|blocked or outside|outside the field|"
    r"if not visible|not yet (?:inspected|seen|examined)|"
    r"guide (?:further )?exploration|where to (?:explore|look|search)|"
    r"areas? (?:that )?(?:remain|still)|(?:further|next) (?:exploration|search)",
    re.I,
)
QUERY_APPROACH = re.compile(
    r"approach direction|safest (?:planar )?approach|path toward|route toward|"
    r"forward-left|forward-right|traversable|"
    r"obstacles? (?:along|on|in) the (?:path|route|way)|approach route",
    re.I,
)
QUERY_ALIGN = re.compile(
    r"far left|far right|center-left|center-right|"
    r"horizontal (?:image )?(?:position|location)|image position|"
    r"left/center/right|left, center|centre",
    re.I,
)
QUERY_CONFIDENCE = re.compile(r"confidence", re.I)
QUERY_PRIOR = re.compile(
    r"\b(previous(?:ly)?|earlier|remembered|memory|known|last step|"
    r"recently (?:observed|seen|reported)|prior)\b",
    re.I,
)
# first standalone visibility verdict in a monitor response; an explicit
# negative opening before any verdict word also counts as "not visible"
VERDICT = re.compile(r"\b(visible|uncertain)\b", re.I)
NEGATIVE_OPENING = re.compile(
    r"cannot (?:clearly |confidently )?(?:see|identify|confirm|find)|"
    r"no (?:wall-mounted |identifiable |recognizable )?(?:fire )?extinguisher|"
    r"unable to (?:see|identify)|not (?:visible|present|identifiable)",
    re.I,
)
NEGATION = re.compile(r"\b(not|no|none|never|cannot|nor|without|unable)\b", re.I)


def action_metrics(commands: list[str]) -> dict[str, float]:
    # loop statistics over the executed command sequence
    n = len(commands)
    reversals = sum(
        1 for i in range(1, n) if OPPOSITES.get(commands[i]) == commands[i - 1]
    )
    oscillation = sum(
        1
        for i in range(3, n)
        if commands[i] == commands[i - 2]
        and commands[i - 1] == commands[i - 3]
        and commands[i] != commands[i - 1]
    )
    longest = current = 0
    previous = None
    for command in commands:
        if command.startswith("rotate") and command == previous:
            current += 1
        elif command.startswith("rotate"):
            current = 1
        else:
            current = 0
        longest = max(longest, current)
        previous = command
    return {
        "reversal_frac": reversals / n,
        "oscillation_frac": oscillation / n,
        "max_same_rotation_run": longest,
        "rotation_frac": sum(c.startswith("rotate") for c in commands) / n,
    }


def citation_metrics(steps: list[dict[str, Any]]) -> dict[str, float]:
    # how often the controller's reasoning consults the landmark registry
    n = len(steps)
    cited = absent = named = 0
    changed_cited = changed_uncited = n_cited = n_uncited = 0
    previous = None
    for step in steps:
        registry = parse_registry(step["environment_memory"])
        info = cite_info(step, registry)
        if info["cites"]:
            cited += 1
            n_cited += 1
            changed_cited += previous is not None and step["command"] != previous
        else:
            n_uncited += 1
            changed_uncited += previous is not None and step["command"] != previous
        absent += info["absent"]
        named += bool(info["named"])
        previous = step["command"]
    return {
        "cite_frac": cited / n,
        "named_id_frac": named / n,
        "absent_cite_frac": absent / n,
        "change_after_cite": changed_cited / max(n_cited, 1),
        "change_without_cite": changed_uncited / max(n_uncited, 1),
    }


def cite_info(
    step: dict[str, Any], registry: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    # a step cites the registry when its reasoning uses a memory word or names
    # a landmark id; the citation is "absent" when a named landmark is not in
    # view or the reasoning says the remembered landmarks are out of view
    thinking = step["thinking_content"]
    named = [lid for lid in registry if lid in thinking]
    cites = bool(named) or bool(MEMORY_WORDS.search(thinking))
    absent_ids = [lid for lid in named if registry[lid]["status"] != "in_view"]
    absent = cites and (bool(absent_ids) or bool(REMEMBERED_SIGHTING.search(thinking)))
    return {"cites": cites, "absent": absent, "named": named, "absent_ids": absent_ids}


def classify_visibility(response: str) -> str:
    # the first standalone verdict word decides; a negation shortly before
    # "visible" (e.g. "not visible", "no ... visible") makes it negative
    body = response.split(":", 1)[1] if ":" in response[:25] else response
    match = VERDICT.search(body)
    if match is None:
        return "not_visible" if NEGATIVE_OPENING.search(body) else "unknown"
    if NEGATIVE_OPENING.search(body[: match.start()]):
        return "not_visible"
    if match.group(1).lower() == "uncertain":
        return "uncertain"
    # negation anywhere in the same sentence (back to the last full stop or
    # line break) turns the verdict negative
    sentence_start = max(
        body.rfind(".", 0, match.start()), body.rfind("\n", 0, match.start())
    )
    before = body[sentence_start + 1 : match.start()]
    if NEGATION.search(before):
        return "not_visible"
    return "visible"


def curator_metrics(steps: list[dict[str, Any]]) -> dict[str, Any]:
    # registry growth, re-sightings and duplicated target entries
    seen: dict[str, dict[str, Any]] = dict()
    status: dict[str, str] = dict()
    resightings = reidentifications = 0
    for step in steps:
        registry = parse_registry(step["environment_memory"])
        for lid, entry in registry.items():
            if lid not in seen:
                seen[lid] = {
                    "description": entry["description"],
                    "step": step["iteration"],
                    "camera": entry["camera"],
                }
            elif entry["status"] == "in_view" and status.get(lid) != "in_view":
                resightings += 1
                # a return from "stale" means more than RECENT_WINDOW steps
                # out of view, i.e. a genuine re-identification
                reidentifications += status.get(lid) == "stale"
            status[lid] = entry["status"]
    target_ids = [lid for lid in seen if is_target_entry(lid)]
    return {
        "n_landmarks": len(seen),
        "n_resightings": resightings,
        "n_reidentifications": reidentifications,
        "n_target_ids": len(target_ids),
        "target_ids": target_ids,
        "first_sightings": seen,
    }


def failure_metrics(run: dict[str, Any]) -> dict[str, Any]:
    # ground-truth distance course and stall detection for a run
    n = run["n"]
    distances = run["distances"][: n + 1]
    visible = [step_visible(step) for step in run["steps"]]
    visible_steps = [i + 1 for i, v in enumerate(visible) if v]
    commands = [step["command"] for step in run["steps"]]
    osc_visible = sum(
        1
        for i in range(3, n)
        if visible[i]
        and commands[i] == commands[i - 2]
        and commands[i - 1] == commands[i - 3]
        and commands[i] != commands[i - 1]
    )
    # longest run of consecutive steps that leave the distance unchanged
    # although at least three of them were translations (rotations in place
    # legitimately keep the distance constant)
    longest = current = 0
    stall_start = None
    run_start = 0
    for i in range(1, len(distances)):
        if round(distances[i], 3) == round(distances[i - 1], 3):
            current += 1
            translations = sum(c.startswith("move") for c in commands[run_start:i])
            if current > longest and translations >= 3:
                longest = current
                stall_start = run_start
        else:
            current = 0
            run_start = i
    min_index = int(np.argmin(distances))
    return {
        "start_distance": distances[0],
        "min_distance": distances[min_index],
        "min_distance_step": min_index,
        "final_distance": distances[-1],
        "max_distance": max(distances),
        "n_visible_steps": len(visible_steps),
        "first_visible_step": visible_steps[0] if visible_steps else None,
        "last_visible_step": visible_steps[-1] if visible_steps else None,
        "oscillation_steps_while_visible": osc_visible,
        "stall": longest >= STALL_STEPS,
        "stall_start_step": stall_start if longest >= STALL_STEPS else None,
        "stall_length": longest,
    }


def format_table(summary: dict[str, dict[str, tuple[float, float]]]) -> str:
    # LaTeX rows for the paper table; (mean, se) per condition, "--" when the
    # metric is undefined for a condition
    rows = [
        ("Reversal of previous action (\\% steps)", "reversal_frac", 100),
        ("A--B--A--B oscillation (\\% steps)", "oscillation_frac", 100),
        ("Reasoning cites the registry (\\% steps)", "cite_frac", 100),
        (
            "\\quad relying on a landmark out of view (\\% steps)",
            "absent_cite_frac",
            100,
        ),
        ("Landmarks recorded per run", "n_landmarks", 1),
        (
            "Re-identifications after $>$3 steps out of view, per run",
            "n_reidentifications",
            1,
        ),
        (
            "Query names a registry landmark, search / approach (\\%)",
            "registry_search",
            100,
        ),
        (
            "Query refers to prior observations, search / approach (\\%)",
            "prior_search",
            100,
        ),
        (
            "Query asks for approach guidance, search / approach (\\%)",
            "approach_search",
            100,
        ),
    ]
    lines = list()
    for label, metric, scale in rows:
        cells = list()
        for cond in ["memory", "no_memory", "fw_only_memory"]:
            if metric.endswith("_search"):
                pair = (
                    summary[cond].get(metric),
                    summary[cond].get(metric.replace("_search", "_approach")),
                )
                if pair[0] is None or pair[1] is None:
                    cells.append("--")
                else:
                    cells.append(f"{pair[0][0] * scale:.0f} / {pair[1][0] * scale:.0f}")
                continue
            value = summary[cond].get(metric)
            if value is None:
                cells.append("--")
            elif scale == 100:
                cells.append(f"{value[0] * scale:.0f} $\\pm$ {value[1] * scale:.0f}")
            else:
                cells.append(f"{value[0]:.1f} $\\pm$ {value[1]:.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def is_target_entry(landmark_id: str) -> bool:
    # the id names the extinguisher or a red cylindrical candidate itself
    # rather than a neighbour named through it
    return bool(TARGET_ID.search(landmark_id)) and not NEIGHBOUR_ID.search(landmark_id)


def load_runs(cond: str) -> list[dict[str, Any]]:
    # one dict per run with its steps, outcome and matched distance course
    spec = CONDITIONS[cond]
    with open(spec["run_log"], "r") as infile:
        log_rows = list(csv.DictReader(infile))
    with open(spec["distance_log"], "r") as infile:
        distance_rows = [
            [float(x) for x in line.strip().split(",")]
            for line in infile
            if line.strip()
        ]
    assert len(log_rows) == len(distance_rows), cond
    runs = list()
    for directory in sorted(glob.glob(spec["log_glob"])):
        with open(os.path.join(directory, "run.jsonl"), "r") as infile:
            records = [json.loads(line) for line in infile if line.strip()]
        summary = records[-1]
        assert summary.get("type") == "summary", directory
        matches = [
            i
            for i, row in enumerate(log_rows)
            if abs(float(row["elapsed_s"]) - summary["elapsed_s"]) < 0.05
        ]
        assert len(matches) == 1, (directory, matches)
        j = int(re.search(r"_j(\d+)$", directory).group(1))
        runs.append(
            {
                "cond": cond,
                "j": j,
                "dir": directory,
                "steps": records[:-1],
                "n": summary["total_iterations"],
                "outcome": summary["outcome"],
                "distances": distance_rows[matches[0]],
            }
        )
    runs.sort(key=lambda run: run["j"])
    return runs


def main(args: dict[str, Any] = dict()) -> None:
    out_dir = args.get("out_dir", "results")
    os.makedirs(out_dir, exist_ok=True)
    runs_by_cond = {cond: load_runs(cond) for cond in CONDITIONS}

    # per-run metrics
    per_run = list()
    for cond, runs in runs_by_cond.items():
        for run in runs:
            row = {
                "condition": cond,
                "j": run["j"],
                "steps": run["n"],
                "outcome": run["outcome"],
            }
            row.update(action_metrics([step["command"] for step in run["steps"]]))
            row.update(query_metrics(run["steps"], CONDITIONS[cond]["has_memory"]))
            if CONDITIONS[cond]["has_memory"]:
                row.update(citation_metrics(run["steps"]))
                curator = curator_metrics(run["steps"])
                run["first_sightings"] = curator.pop("first_sightings")
                row["target_ids"] = ";".join(curator.pop("target_ids"))
                row.update(curator)
            row.update(failure_metrics(run))
            per_run.append(row)
    write_csv(os.path.join(out_dir, "sim_trace_per_run.csv"), per_run)

    # per-condition summary with Mann-Whitney U tests against full RACAS
    metrics = [
        k
        for k in per_run[0]
        if k not in ("condition", "j", "outcome", "target_ids")
        and isinstance(per_run[0][k], (int, float, bool))
    ]
    summary: dict[str, dict[str, tuple[float, float]]] = {c: dict() for c in CONDITIONS}
    summary_rows = list()
    for metric in metrics:
        values = {
            cond: [
                float(r[metric])
                for r in per_run
                if r["condition"] == cond and r.get(metric) not in (None, "")
            ]
            for cond in CONDITIONS
        }
        for cond in CONDITIONS:
            if not values[cond]:
                continue
            mean, se = mean_se(values[cond])
            summary[cond][metric] = (mean, se)
            p = None
            if (
                cond != "memory"
                and values["memory"]
                and len(set(values[cond] + values["memory"])) > 1
            ):
                p = mannwhitneyu(
                    values["memory"], values[cond], alternative="two-sided"
                ).pvalue
            summary_rows.append(
                {
                    "metric": metric,
                    "condition": cond,
                    "n": len(values[cond]),
                    "mean": mean,
                    "se": se,
                    "p_vs_memory": p,
                }
            )
    write_csv(os.path.join(out_dir, "sim_trace_summary.csv"), summary_rows)
    with open(os.path.join(out_dir, "sim_trace_table.tex"), "w") as outfile:
        outfile.write(format_table(summary))

    # query examples and the two manual-coding samples
    write_query_examples(
        runs_by_cond["memory"], os.path.join(out_dir, "sim_query_examples.txt")
    )
    memory_runs = runs_by_cond["memory"] + runs_by_cond["fw_only_memory"]
    write_manual_samples(
        memory_runs, out_dir, args.get("seed", 0), args.get("sample_size", 30)
    )
    for name, column in [
        ("sim_landmark_sample.csv", "present"),
        ("sim_cite_sample.csv", "follows_memory"),
    ]:
        rate = read_manual_sample(os.path.join(out_dir, name), column)
        if rate is not None:
            print(f"{name}: {column} rate = {rate[0]:.2f} ({rate[1]}/{rate[2]} coded)")

    # console report
    for cond in CONDITIONS:
        print(f"\n== {cond}")
        for metric in metrics:
            if metric in summary[cond]:
                mean, se = summary[cond][metric]
                print(f"  {metric:32s} {mean:8.3f} +/- {se:.3f}")
    print("\n== failed runs")
    for row in per_run:
        if row["outcome"] != "completed":
            print(
                f"  {row['condition']:15s} j{row['j']:<3d} min={row['min_distance']:.2f}@{row['min_distance_step']}"
                f" final={row['final_distance']:.2f} max={row['max_distance']:.2f}"
                f" visible={row['n_visible_steps']} first={row['first_visible_step']}"
                f" osc_vis={row['oscillation_steps_while_visible']} stall={row['stall']}@{row['stall_start_step']}"
            )
    for row in summary_rows:
        if row["p_vs_memory"] is not None and row["metric"] in (
            "reversal_frac",
            "oscillation_frac",
            "query_prior_frac",
            "cite_frac",
            "n_landmarks",
        ):
            print(
                f"p {row['metric']} memory vs {row['condition']}: {row['p_vs_memory']:.4f}"
            )


def mean_se(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    se = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else 0.0
    return float(array.mean()), se


def parse_args() -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Mine the Isaac Sim run traces for mechanistic statistics."
    )
    parser.add_argument("--out_dir", default="results", help="output directory")
    parser.add_argument("--seed", type=int, default=0, help="manual sample seed")
    parser.add_argument(
        "--sample_size", type=int, default=30, help="manual sample size"
    )
    return vars(parser.parse_args())


def parse_registry(block: str) -> dict[str, dict[str, Any]]:
    # the landmark entries of a controller-facing memory block
    registry = dict()
    for match in REGISTRY_ENTRY.finditer(block):
        status = match.group("status")
        if status == "IN VIEW":
            kind, age = "in_view", 0
        elif status == "STALE":
            kind, age = "stale", None
        else:
            kind, age = "recent", int(match.group("age"))
        registry[match.group("id")] = {
            "description": match.group("desc"),
            "status": kind,
            "age": age,
            "camera": match.group("camera"),
        }
    return registry


def query_metrics(steps: list[dict[str, Any]], has_memory: bool) -> dict[str, float]:
    # what the controller asks the monitors, split by task phase; the phase
    # of a step is "approach" when a monitor reported the target visible at
    # the previous step, since that is what the controller knew when it
    # composed the query
    counts = {"search": dict(), "approach": dict()}
    n_phase = {"search": 0, "approach": 0}
    registry_named = prior = 0
    phase_prior = {"search": 0, "approach": 0}
    phase_registry = {"search": 0, "approach": 0}
    queries = list()
    previous_visible = False
    for step in steps:
        phase = "approach" if previous_visible else "search"
        query = step["monitor_prompt"]
        queries.append(query)
        n_phase[phase] += 1
        for key, pattern in [
            ("explore", QUERY_EXPLORE),
            ("approach", QUERY_APPROACH),
            ("align", QUERY_ALIGN),
            ("confidence", QUERY_CONFIDENCE),
        ]:
            counts[phase][key] = counts[phase].get(key, 0) + bool(pattern.search(query))
        has_prior = bool(QUERY_PRIOR.search(query))
        prior += has_prior
        phase_prior[phase] += has_prior
        if has_memory:
            registry = parse_registry(step["environment_memory"])
            named = any(registry_words_in(lid, query) for lid in registry)
            registry_named += named
            phase_registry[phase] += named
        previous_visible = step_visible(step)
    n = len(steps)
    result = {
        "unique_query_frac": len(set(queries)) / n,
        "query_prior_frac": prior / n,
        "search_phase_frac": n_phase["search"] / n,
    }
    if has_memory:
        result["query_registry_frac"] = registry_named / n
    for phase in ("search", "approach"):
        for key in ("explore", "approach", "align", "confidence"):
            value = (
                counts[phase].get(key, 0) / n_phase[phase] if n_phase[phase] else None
            )
            result[f"{key}_{phase}"] = value
        result[f"prior_{phase}"] = (
            phase_prior[phase] / n_phase[phase] if n_phase[phase] else None
        )
        if has_memory:
            result[f"registry_{phase}"] = (
                phase_registry[phase] / n_phase[phase] if n_phase[phase] else None
            )
    return result


def read_manual_sample(path: str, column: str) -> tuple[float, int, int] | None:
    # rate of "yes" answers among the coded rows of a manual sample
    if not os.path.exists(path):
        return None
    with open(path, "r") as infile:
        rows = list(csv.DictReader(infile))
    coded = [r for r in rows if r.get(column, "").strip().lower() in ("yes", "no")]
    if not coded:
        return None
    yes = sum(r[column].strip().lower() == "yes" for r in coded)
    return yes / len(coded), yes, len(coded)


def registry_words_in(landmark_id: str, text: str) -> bool:
    # a landmark is named when every word of its id (digits dropped) occurs
    # in the text, e.g. "storage_rack_orange" and "orange storage rack"
    words = [w for w in landmark_id.split("_") if not w.isdigit()]
    lowered = text.lower()
    return bool(words) and all(re.search(rf"\b{w}", lowered) for w in words)


def step_visible(step: dict[str, Any]) -> bool:
    return any(
        classify_visibility(response) == "visible"
        for response in step["monitor_responses"]
    )


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = list()
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_manual_samples(
    runs: list[dict[str, Any]], out_dir: str, seed: int, size: int
) -> None:
    # draw the two samples for manual coding; existing files are kept so the
    # judgements already entered survive a re-run
    rng = random.Random(seed)
    landmark_path = os.path.join(out_dir, "sim_landmark_sample.csv")
    if not os.path.exists(landmark_path):
        pool = list()
        for run in runs:
            for lid, info in run["first_sightings"].items():
                # the block at step t reflects the monitors of step t-1
                monitor_step = max(info["step"] - 1, 1)
                pool.append(
                    {
                        "condition": run["cond"],
                        "j": run["j"],
                        "landmark_id": lid,
                        "description": info["description"],
                        "camera": info["camera"],
                        "first_block_step": info["step"],
                        "monitor_step": monitor_step,
                        "image": os.path.join(
                            run["dir"], f"iter_{monitor_step:03d}.png"
                        ),
                        "present": "",
                        "note": "",
                    }
                )
        sample = rng.sample(pool, min(size, len(pool)))
        write_csv(landmark_path, sample)
    cite_path = os.path.join(out_dir, "sim_cite_sample.csv")
    if not os.path.exists(cite_path):
        pool = list()
        for run in runs:
            previous = None
            for step in run["steps"]:
                registry = parse_registry(step["environment_memory"])
                info = cite_info(step, registry)
                if info["absent"]:
                    pool.append(
                        {
                            "condition": run["cond"],
                            "j": run["j"],
                            "step": step["iteration"],
                            "command": step["command"],
                            "previous_command": previous,
                            "absent_ids": ";".join(info["absent_ids"]),
                            "thinking": step["thinking_content"],
                            "follows_memory": "",
                            "note": "",
                        }
                    )
                previous = step["command"]
        sample = rng.sample(pool, min(size, len(pool)))
        write_csv(cite_path, sample)


def write_query_examples(runs: list[dict[str, Any]], path: str) -> None:
    # one search-phase and one approach-phase query from the first run that
    # has both, for quoting in the paper
    for run in runs:
        previous_visible = False
        search = approach = None
        for step in run["steps"]:
            if previous_visible and approach is None:
                approach = step
            elif not previous_visible and search is None and step["iteration"] > 1:
                search = step
            previous_visible = step_visible(step)
        if search and approach:
            with open(path, "w") as outfile:
                outfile.write(
                    f"# {run['dir']}\n\n## search phase, step {search['iteration']}\n"
                )
                outfile.write(search["monitor_prompt"] + "\n\n")
                outfile.write(f"## approach phase, step {approach['iteration']}\n")
                outfile.write(approach["monitor_prompt"] + "\n")
            return


if __name__ == "__main__":
    main(parse_args())
