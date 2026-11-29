# -*- coding: ascii -*-
"""R18: Sanity summaries.

Computes aggregate statistics and optional plots from R17 DataFrames
for quick sanity-checking of experiment runs.

Usage::

    from study.data_loader import load_run, enrich
    from sanity_summary import compute_summary, print_summary, plot_summary

    steps, episodes, events = load_run("logs/20261026T120000")
    steps = enrich(steps)
    summary = compute_summary(steps, episodes)
    print_summary(summary)
    plot_summary(steps, episodes, output_dir="plots/")
"""

import argparse
import math
import os
import sys
from typing import Any

import pandas as pd

from study.data_loader import add_reversal_flags


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------

def compute_summary(
    steps: pd.DataFrame,
    episodes: pd.DataFrame,
) -> dict[str, Any]:
    """Compute all sanity-check statistics from R17 DataFrames.

    Returns a flat dict with named statistics.  Works on empty DataFrames
    (returns zero/NaN values).
    """
    summary: dict[str, Any] = {}

    # -- Episode-level stats --------------------------------------------------
    n_episodes = len(episodes)
    summary["n_episodes"] = n_episodes

    if n_episodes > 0:
        # Success: outcome == "completed" and termination_reason == "goal"
        success_mask = (
            (episodes["outcome"] == "completed")
            & (episodes["termination_reason"] == "goal")
        )
        summary["n_successes"] = int(success_mask.sum())
        summary["success_rate"] = summary["n_successes"] / n_episodes

        summary["outcome_counts"] = episodes["outcome"].value_counts().to_dict()
        summary["termination_counts"] = (
            episodes["termination_reason"].value_counts().to_dict()
        )
        summary["censored_count"] = int(
            episodes["censored"].sum() if "censored" in episodes.columns else 0
        )

        # Hitting times (episode lengths)
        if "steps" in episodes.columns:
            ep_steps = episodes["steps"].astype(float)
            summary["hitting_time_mean"] = float(ep_steps.mean())
            summary["hitting_time_median"] = float(ep_steps.median())
            summary["hitting_time_std"] = float(ep_steps.std(ddof=1)) if n_episodes > 1 else 0.0
            summary["hitting_time_q25"] = float(ep_steps.quantile(0.25))
            summary["hitting_time_q75"] = float(ep_steps.quantile(0.75))

            success_steps = ep_steps[success_mask]
            summary["hitting_time_success_mean"] = (
                float(success_steps.mean()) if len(success_steps) > 0 else float("nan")
            )

            censored_mask = episodes.get("censored", pd.Series([False] * n_episodes))
            censored_steps = ep_steps[censored_mask.astype(bool)]
            summary["hitting_time_censored_mean"] = (
                float(censored_steps.mean()) if len(censored_steps) > 0 else float("nan")
            )
        else:
            for key in ("hitting_time_mean", "hitting_time_median",
                        "hitting_time_std", "hitting_time_q25",
                        "hitting_time_q75", "hitting_time_success_mean",
                        "hitting_time_censored_mean"):
                summary[key] = float("nan")
    else:
        summary["n_successes"] = 0
        summary["success_rate"] = float("nan")
        summary["outcome_counts"] = {}
        summary["termination_counts"] = {}
        summary["censored_count"] = 0
        for key in ("hitting_time_mean", "hitting_time_median",
                    "hitting_time_std", "hitting_time_q25",
                    "hitting_time_q75", "hitting_time_success_mean",
                    "hitting_time_censored_mean"):
            summary[key] = float("nan")

    # -- Step-level stats -----------------------------------------------------
    n_steps = len(steps)
    summary["n_steps"] = n_steps

    if n_steps > 0:
        # Reversal and ABAB rates
        if "reversal" not in steps.columns:
            steps = add_reversal_flags(steps)
        summary["reversal_rate"] = float(steps["reversal"].mean())
        summary["abab_rate"] = float(steps["abab_member"].mean())

        # Parse failure rate
        if "parse_status" in steps.columns:
            parse_ok = steps["parse_status"] == "ok"
            summary["parse_failure_rate"] = float(1.0 - parse_ok.mean())
        else:
            summary["parse_failure_rate"] = float("nan")

        # Latency
        if "wall_time_s" in steps.columns:
            lat = steps["wall_time_s"].dropna()
            summary["latency_mean_s"] = float(lat.mean()) if len(lat) > 0 else float("nan")
            summary["latency_median_s"] = float(lat.median()) if len(lat) > 0 else float("nan")
            summary["latency_std_s"] = (
                float(lat.std(ddof=1)) if len(lat) > 1 else 0.0
            )
        else:
            summary["latency_mean_s"] = float("nan")
            summary["latency_median_s"] = float("nan")
            summary["latency_std_s"] = float("nan")

        # Token counts
        if "token_counts" in steps.columns:
            total_tokens = []
            for tc in steps["token_counts"]:
                if isinstance(tc, dict):
                    total = sum(
                        v.get("prompt_tokens", 0) + v.get("completion_tokens", 0)
                        for v in tc.values()
                        if isinstance(v, dict)
                    )
                    total_tokens.append(total)
            if total_tokens:
                summary["tokens_per_step_mean"] = sum(total_tokens) / len(total_tokens)
            else:
                summary["tokens_per_step_mean"] = float("nan")
        else:
            summary["tokens_per_step_mean"] = float("nan")
    else:
        summary["reversal_rate"] = float("nan")
        summary["abab_rate"] = float("nan")
        summary["parse_failure_rate"] = float("nan")
        summary["latency_mean_s"] = float("nan")
        summary["latency_median_s"] = float("nan")
        summary["latency_std_s"] = float("nan")
        summary["tokens_per_step_mean"] = float("nan")

    return summary


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_summary(summary: dict[str, Any]) -> None:
    """Pretty-print the summary to stdout."""
    def _fmt(val: Any) -> str:
        if isinstance(val, float):
            if math.isnan(val):
                return "N/A"
            if abs(val) < 1.0:
                return f"{val:.4f}"
            return f"{val:.2f}"
        return str(val)

    print("=" * 60)
    print("  SANITY SUMMARY")
    print("=" * 60)

    print("\n--- Episodes ---")
    print(f"  Total episodes:       {summary.get('n_episodes', 0)}")
    print(f"  Successes:            {summary.get('n_successes', 0)}")
    print(f"  Success rate:         {_fmt(summary.get('success_rate', float('nan')))}")
    print(f"  Censored:             {summary.get('censored_count', 0)}")
    if summary.get("outcome_counts"):
        print(f"  Outcomes:             {summary['outcome_counts']}")
    if summary.get("termination_counts"):
        print(f"  Termination reasons:  {summary['termination_counts']}")

    print("\n--- Hitting Times (steps) ---")
    print(f"  Mean:                 {_fmt(summary.get('hitting_time_mean'))}")
    print(f"  Median:               {_fmt(summary.get('hitting_time_median'))}")
    print(f"  Std:                  {_fmt(summary.get('hitting_time_std'))}")
    print(f"  Q25 / Q75:           {_fmt(summary.get('hitting_time_q25'))} / {_fmt(summary.get('hitting_time_q75'))}")
    print(f"  Mean (success):       {_fmt(summary.get('hitting_time_success_mean'))}")
    print(f"  Mean (censored):      {_fmt(summary.get('hitting_time_censored_mean'))}")

    print("\n--- Action Quality ---")
    print(f"  Total steps:          {summary.get('n_steps', 0)}")
    print(f"  Reversal rate:        {_fmt(summary.get('reversal_rate'))}")
    print(f"  ABAB rate:            {_fmt(summary.get('abab_rate'))}")
    print(f"  Parse failure rate:   {_fmt(summary.get('parse_failure_rate'))}")

    print("\n--- Performance ---")
    print(f"  Latency mean (s):     {_fmt(summary.get('latency_mean_s'))}")
    print(f"  Latency median (s):   {_fmt(summary.get('latency_median_s'))}")
    print(f"  Latency std (s):      {_fmt(summary.get('latency_std_s'))}")
    print(f"  Tokens/step mean:     {_fmt(summary.get('tokens_per_step_mean'))}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# Plots (matplotlib, optional)
# ---------------------------------------------------------------------------

def plot_summary(
    steps: pd.DataFrame,
    episodes: pd.DataFrame,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Generate sanity-check plots.

    Requires matplotlib.  If *output_dir* is given, saves each plot as
    a PNG and returns a dict of name -> file path.  Otherwise returns
    a dict of name -> matplotlib Figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures: dict[str, Any] = {}

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    # Ensure reversal flags exist
    if "reversal" not in steps.columns and len(steps) > 0:
        steps = add_reversal_flags(steps)

    # 1. Hitting-time histogram
    if len(episodes) > 0 and "steps" in episodes.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        ep_steps = episodes["steps"].astype(float)
        if "censored" in episodes.columns:
            success_mask = ~episodes["censored"].astype(bool)
            ax.hist(
                [ep_steps[success_mask], ep_steps[~success_mask]],
                bins=20,
                label=["Completed", "Censored"],
                stacked=True,
            )
            ax.legend()
        else:
            ax.hist(ep_steps, bins=20)
        ax.set_xlabel("Steps per episode")
        ax.set_ylabel("Count")
        ax.set_title("Hitting-Time Distribution")
        fig.tight_layout()
        figures["hitting_time"] = _save_or_return(fig, "hitting_time", output_dir)

    # 2. Reversal rate over time (rolling window)
    if len(steps) > 0 and "reversal" in steps.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        window = min(50, max(1, len(steps) // 10))
        rolling = steps["reversal"].astype(float).rolling(window, min_periods=1).mean()
        ax.plot(rolling.values, linewidth=0.8)
        ax.set_xlabel("Step (global)")
        ax.set_ylabel("Reversal rate (rolling)")
        ax.set_title(f"Reversal Rate (window={window})")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        figures["reversal_rate"] = _save_or_return(fig, "reversal_rate", output_dir)

    # 3. Parse status distribution
    if len(steps) > 0 and "parse_status" in steps.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = steps["parse_status"].value_counts()
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_xlabel("Parse status")
        ax.set_ylabel("Count")
        ax.set_title("Parse Status Distribution")
        fig.tight_layout()
        figures["parse_status"] = _save_or_return(fig, "parse_status", output_dir)

    # 4. Latency per step
    if len(steps) > 0 and "wall_time_s" in steps.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        lat = steps["wall_time_s"].dropna()
        ax.scatter(range(len(lat)), lat.values, s=4, alpha=0.5)
        ax.set_xlabel("Step (global)")
        ax.set_ylabel("Latency (s)")
        ax.set_title("Per-Step Latency")
        fig.tight_layout()
        figures["latency"] = _save_or_return(fig, "latency", output_dir)

    # 5. Token counts per step
    if len(steps) > 0 and "token_counts" in steps.columns:
        totals = []
        for tc in steps["token_counts"]:
            if isinstance(tc, dict):
                total = sum(
                    v.get("prompt_tokens", 0) + v.get("completion_tokens", 0)
                    for v in tc.values()
                    if isinstance(v, dict)
                )
                totals.append(total)
            else:
                totals.append(0)
        if any(t > 0 for t in totals):
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(totals, linewidth=0.8)
            ax.set_xlabel("Step (global)")
            ax.set_ylabel("Total tokens")
            ax.set_title("Tokens per Step")
            fig.tight_layout()
            figures["tokens"] = _save_or_return(fig, "tokens", output_dir)

    plt.close("all")
    return figures


def _save_or_return(fig: Any, name: str, output_dir: str | None) -> Any:
    """Save figure to output_dir or return it."""
    if output_dir is not None:
        path = os.path.join(output_dir, f"{name}.png")
        fig.savefig(path, dpi=150)
        return path
    return fig


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="R18: Print sanity summaries for a run."
    )
    parser.add_argument("log_dir", help="Path to the run's log directory")
    parser.add_argument(
        "--plots", action="store_true", help="Generate plots (requires matplotlib)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory to save plots (default: <log_dir>/summary_plots)",
    )
    args = parser.parse_args()

    # Import here so the module can be imported without data_loader's deps
    from study.data_loader import enrich, load_run

    steps, episodes, _ = load_run(args.log_dir)
    if len(steps) > 0:
        steps = enrich(steps)

    summary = compute_summary(steps, episodes)
    print_summary(summary)

    if args.plots:
        plot_dir = args.output_dir or os.path.join(args.log_dir, "summary_plots")
        paths = plot_summary(steps, episodes, output_dir=plot_dir)
        print(f"\nPlots saved to: {plot_dir}")
        for name, path in paths.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
