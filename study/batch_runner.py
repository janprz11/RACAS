# -*- coding: ascii -*-
"""R11a: Batched probing and noise-floor infrastructure.

Provides batch model-call execution, batched R3 readout, a file-backed
job queue with crash recovery, and throughput reporting.

On the HF Transformers backend the calls are executed sequentially
(memory-bandwidth bound on the DGX Spark).  The batch API is an
abstraction that will benefit from a vLLM/SGLang backend later.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class BatchCall:
    """One model call in a batch."""

    payload: list[dict[str, Any]]
    """Chat messages (same format as ``_send_payload``)."""

    role: str
    """``"controller"``, ``"monitor"``, or ``"curator"``."""

    max_tokens: int = 8192
    """Maximum new tokens to generate."""

    prefill: bool = False
    """Whether to use the assistant prefill (``<think>`` prefix)."""

    decoding_overrides: dict[str, Any] | None = None
    """Per-call overrides for temperature, top_p, seed, etc.
    Applied temporarily during this call only."""

    metadata: dict[str, Any] | None = None
    """Arbitrary data passed through to the result."""


@dataclasses.dataclass
class BatchResult:
    """Result of one model call in a batch."""

    response: str
    """The decoded model response."""

    prompt_tokens: int
    """Number of input tokens."""

    completion_tokens: int
    """Number of generated tokens."""

    latency_s: float
    """Wall-clock time for this call in seconds."""

    call_index: int
    """Position in the original batch (0-based)."""

    metadata: dict[str, Any] | None = None
    """Passed through from the corresponding ``BatchCall``."""


# ---------------------------------------------------------------------------
# Batch execution
# ---------------------------------------------------------------------------

def run_batch(
    vlm: Any,
    calls: list[BatchCall],
    progress_callback: Callable[[int, int, BatchResult], None] | None = None,
) -> list[BatchResult]:
    """Execute a batch of model calls sequentially.

    Parameters
    ----------
    vlm
        A VLM instance with ``_send_payload`` and ``set_decoding_params``.
    calls
        List of ``BatchCall`` objects.
    progress_callback
        Optional ``(index, total, result)`` callback after each call.

    Returns
    -------
    list[BatchResult] in the same order as *calls*.
    """
    if not calls:
        return []

    results: list[BatchResult] = []
    saved_decoding = getattr(vlm, "_decoding_params", {})

    for i, call in enumerate(calls):
        # Apply per-call decoding overrides if specified
        if call.decoding_overrides is not None:
            vlm.set_decoding_params(call.decoding_overrides)

        t0 = time.monotonic()
        try:
            with vlm._lock:
                resp = vlm._send_payload(
                    call.payload,
                    max_new_tokens=call.max_tokens,
                    prefill=call.prefill,
                    return_token_counts=True,
                )
            decoded, prompt_tokens, completion_tokens = resp
        finally:
            # Restore original decoding params
            if call.decoding_overrides is not None:
                vlm.set_decoding_params(saved_decoding)

        elapsed = time.monotonic() - t0

        result = BatchResult(
            response=decoded,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=elapsed,
            call_index=i,
            metadata=call.metadata,
        )
        results.append(result)

        logger.info(
            "R11a: batch call %d/%d done (%.1fs, %d tokens)",
            i + 1, len(calls), elapsed, completion_tokens,
        )
        if progress_callback is not None:
            progress_callback(i, len(calls), result)

    return results


# ---------------------------------------------------------------------------
# Batched R3 readout
# ---------------------------------------------------------------------------

def run_batch_readout(
    vlm: Any,
    calls: list[BatchCall],
    action_names: list[str],
    token_map: dict[str, int | None],
    readout_mode: str = "single",
    n_samples: int = 1,
) -> list:
    """Batched R3 readout for multiple states.

    For each call, generates the controller response to obtain reasoning,
    then runs ``action_readout.readout()`` to extract the distribution.

    Parameters
    ----------
    vlm
        A local VLM instance.
    calls
        Batch of controller calls (should have ``prefill=True``).
    action_names
        Sorted list of valid action names.
    token_map
        Output of ``action_readout.check_single_token_actions()``.
    readout_mode
        ``"single"``, ``"rao_blackwell"``, or ``"no_reasoning"``.
    n_samples
        Number of reasoning samples for ``rao_blackwell``.

    Returns
    -------
    list[ReadoutResult] in the same order as *calls*.
    """
    from study.action_readout import readout as _readout

    # First, generate all responses to get reasoning traces
    batch_results = run_batch(vlm, calls)

    readout_results = []
    for br, call in zip(batch_results, calls):
        # Extract reasoning from the response
        think_match = re.search(
            r"<think>(.*?)</think>", br.response, re.DOTALL,
        )
        reasoning = think_match.group(1).strip() if think_match else ""

        # Run the readout using the original payload (before assistant
        # response was generated -- the call payload is exactly that)
        result = _readout(
            vlm=vlm,
            payload=call.payload,
            action_names=action_names,
            token_map=token_map,
            mode=readout_mode,
            n_samples=n_samples,
            existing_reasoning=reasoning,
        )
        readout_results.append(result)
        logger.info(
            "R11a: readout %d/%d done: %s",
            len(readout_results), len(calls), result.mean_probabilities,
        )

    return readout_results


# ---------------------------------------------------------------------------
# Job queue
# ---------------------------------------------------------------------------

class JobQueue:
    """File-backed job queue with crash recovery.

    Tracks completed job IDs in a JSONL status file.  On resume,
    completed IDs are skipped.  Writes are append-only for crash safety.
    """

    def __init__(self, status_dir: str) -> None:
        os.makedirs(status_dir, exist_ok=True)
        self._status_file = os.path.join(status_dir, "job_status.jsonl")
        self._completed: dict[str, dict[str, Any]] = self._load_completed()

    def is_completed(self, job_id: str) -> bool:
        """Check whether a job has already been completed."""
        return job_id in self._completed

    def mark_completed(
        self, job_id: str, summary: dict[str, Any] | None = None,
    ) -> None:
        """Mark a job as completed and persist to the status file."""
        record = {
            "job_id": job_id,
            "status": "completed",
            "timestamp": time.time(),
            "summary": summary or {},
        }
        with open(self._status_file, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._completed[job_id] = record

    def completed_count(self) -> int:
        """Number of completed jobs."""
        return len(self._completed)

    def _load_completed(self) -> dict[str, dict[str, Any]]:
        """Load completed job IDs from the status file."""
        completed: dict[str, dict[str, Any]] = {}
        if not os.path.exists(self._status_file):
            return completed
        with open(self._status_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if record.get("status") == "completed":
                        completed[record["job_id"]] = record
                except (json.JSONDecodeError, KeyError):
                    logger.warning("R11a: skipping malformed status line")
        return completed


# ---------------------------------------------------------------------------
# Throughput reporting
# ---------------------------------------------------------------------------

def report_throughput(results: list[BatchResult]) -> dict[str, float]:
    """Compute throughput statistics from a batch run.

    Returns a dict with total_calls, total_time_s, total_tokens,
    tokens_per_second, and calls_per_minute.
    """
    if not results:
        return {
            "total_calls": 0,
            "total_time_s": 0.0,
            "total_tokens": 0,
            "tokens_per_second": 0.0,
            "calls_per_minute": 0.0,
        }
    total_time = sum(r.latency_s for r in results)
    total_tokens = sum(r.completion_tokens for r in results)
    return {
        "total_calls": len(results),
        "total_time_s": total_time,
        "total_tokens": total_tokens,
        "tokens_per_second": total_tokens / total_time if total_time > 0 else 0.0,
        "calls_per_minute": len(results) / (total_time / 60) if total_time > 0 else 0.0,
    }
