# -*- coding: ascii -*-
"""R3: Action-distribution readout.

Computes the Controller's probability distribution over admissible
actions at the ``<result>`` token slot, using logits from a local model.
The readout is purely observational -- it never changes the action the
loop actually takes.

Reasoning modes
---------------
- ``single``        Use the reasoning the controller produced this step.
- ``rao_blackwell``  Sample *N* independent reasoning traces, compute a
                     distribution for each, store all *N*.
- ``no_reasoning``   Skip reasoning; prefill directly to ``<result>``.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ActionDistribution:
    """Distribution over actions for a single reasoning trace."""

    raw_logits: dict[str, float]
    """action_name -> raw logit (unnormalised).  For multi-token scoring
    this is the total log-probability, not a single logit value."""

    probabilities: dict[str, float]
    """action_name -> softmax probability (sums to 1 over actions)."""

    method: str
    """``"single_token"`` or ``"multi_token"``."""

    reasoning_text: str | None
    """The ``<think>`` content used for this sample (``None`` for
    ``no_reasoning`` mode)."""


@dataclasses.dataclass
class ReadoutResult:
    """Aggregate readout result for one step."""

    mode: str
    """``"single"``, ``"rao_blackwell"``, or ``"no_reasoning"``."""

    samples: list[ActionDistribution]
    """Length 1 for single/no_reasoning, *N* for rao_blackwell."""

    mean_probabilities: dict[str, float]
    """Averaged over samples."""

    label_permutation: list[str] | None
    """If label-bias test was active, the permutation used."""


# ---------------------------------------------------------------------------
# Tokenisation check (called once at startup)
# ---------------------------------------------------------------------------

def check_single_token_actions(
    processor: Any,
    action_names: list[str],
    prefill_context: str,
) -> dict[str, int | None]:
    """Check whether each action name is a single token in context.

    Parameters
    ----------
    processor
        The HuggingFace processor / tokenizer.
    action_names
        Sorted list of valid action names.
    prefill_context
        A representative string ending with ``<result>`` -- the exact
        byte sequence that precedes the action name in the generated
        output.

    Returns
    -------
    dict mapping action name to its token ID (if single-token) or
    ``None`` (if multi-token).
    """
    # Tokenise the prefix once.
    prefix_ids = processor.tokenizer.encode(
        prefill_context, add_special_tokens=False,
    )
    prefix_len = len(prefix_ids)

    result: dict[str, int | None] = {}
    for name in action_names:
        ids = processor.tokenizer.encode(
            prefill_context + name, add_special_tokens=False,
        )
        action_ids = ids[prefix_len:]
        if len(action_ids) == 1:
            result[name] = action_ids[0]
            logger.info("R3: action %r is single-token (id=%d)", name, action_ids[0])
        else:
            result[name] = None
            logger.info(
                "R3: action %r is multi-token (%d tokens: %s)",
                name, len(action_ids), action_ids,
            )
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _softmax(values: list[float]) -> list[float]:
    """Numerically stable softmax over a list of floats."""
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


def _build_continuation(reasoning_text: str | None) -> str:
    """Build the assistant continuation string up to ``<result>``."""
    if reasoning_text is None:
        # no_reasoning mode: empty think block
        return "<think>\n</think>\n<result>"
    return f"<think>\n{reasoning_text}\n</think>\n<result>"


def _tokenise_action_in_context(
    processor: Any,
    continuation_base: str,
    action_name: str,
) -> list[int]:
    """Return the token IDs for *action_name* when appended to
    *continuation_base* (the continuation up to and including
    ``<result>``)."""
    base_ids = processor.tokenizer.encode(
        continuation_base, add_special_tokens=False,
    )
    full_ids = processor.tokenizer.encode(
        continuation_base + action_name, add_special_tokens=False,
    )
    return full_ids[len(base_ids):]


# ---------------------------------------------------------------------------
# Distribution extraction
# ---------------------------------------------------------------------------

def extract_distribution(
    vlm: Any,
    payload: list[dict[str, Any]],
    reasoning_text: str | None,
    action_names: list[str],
    token_map: dict[str, int | None],
) -> ActionDistribution:
    """Extract the action distribution for one reasoning sample.

    Parameters
    ----------
    vlm
        An ``AbstractQwenVLM`` instance (must have ``_forward_logits``).
    payload
        Chat messages up to and including the user prompt (no assistant
        response).
    reasoning_text
        The ``<think>`` content for this sample, or ``None`` for
        no-reasoning mode.
    action_names
        Sorted list of valid action names.
    token_map
        Output of :func:`check_single_token_actions`.

    Returns
    -------
    ActionDistribution
    """
    import torch  # lazy import

    continuation_base = _build_continuation(reasoning_text)
    all_single = all(token_map.get(n) is not None for n in action_names)

    if all_single:
        # ----- single-token path: one forward pass -----
        logits = vlm._forward_logits(payload, continuation_base)
        raw: dict[str, float] = {}
        for name in action_names:
            tid = token_map[name]
            raw[name] = logits[tid].item()

        probs_list = _softmax([raw[n] for n in action_names])
        probs = {n: p for n, p in zip(action_names, probs_list)}
        return ActionDistribution(
            raw_logits=raw,
            probabilities=probs,
            method="single_token",
            reasoning_text=reasoning_text,
        )

    # ----- multi-token path: one forward pass per action -----
    log_probs: dict[str, float] = {}
    for name in action_names:
        action_token_ids = _tokenise_action_in_context(
            vlm._processor, continuation_base, name,
        )
        if not action_token_ids:
            logger.warning("R3: action %r has 0 tokens -- skipping", name)
            log_probs[name] = float("-inf")
            continue

        # Build continuation with the full action included.
        full_continuation = continuation_base + name
        logits = vlm._forward_logits(payload, full_continuation)

        # We need log-probs at each position where an action token was
        # generated.  A single forward pass over the full sequence gives
        # logits at every position.  However, _forward_logits only
        # returns the *last* position's logits.  For multi-token we need
        # logits at multiple positions, so we call a special helper that
        # returns all logits for the action-token span.
        lp = _score_action_tokens(
            vlm, payload, continuation_base, name, action_token_ids,
        )
        log_probs[name] = lp

    probs_list = _softmax([log_probs[n] for n in action_names])
    probs = {n: p for n, p in zip(action_names, probs_list)}
    return ActionDistribution(
        raw_logits=log_probs,
        probabilities=probs,
        method="multi_token",
        reasoning_text=reasoning_text,
    )


def _score_action_tokens(
    vlm: Any,
    payload: list[dict[str, Any]],
    continuation_base: str,
    action_name: str,
    action_token_ids: list[int],
) -> float:
    """Score a multi-token action via a single forward pass.

    Builds the full continuation (reasoning + ``<result>`` + action),
    runs one forward pass over the whole sequence, and gathers the
    log-probability of each action token at its corresponding position.

    Returns the total log-probability (sum of per-token log-probs).
    """
    import torch  # lazy import

    full_continuation = continuation_base + action_name

    # Build base prompt via chat template, then tokenise continuation
    # separately to avoid the template modifying <think>/<result> tags.
    base_inputs = vlm._processor.apply_chat_template(
        list(payload),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
        add_generation_prompt=True,
    )
    base_ids = base_inputs["input_ids"][0]
    cont_ids = vlm._processor.tokenizer.encode(
        full_continuation, add_special_tokens=False, return_tensors="pt",
    )[0]
    input_ids = torch.cat([base_ids, cont_ids]).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    inputs = {k: v.to(vlm._model.device) for k, v in inputs.items()}

    seq_len = input_ids.shape[1]
    n_action_tokens = len(action_token_ids)

    with vlm._lock:
        with torch.no_grad():
            outputs = vlm._model.forward(**inputs)

    # logits shape: (1, seq_len, vocab_size)
    logits = outputs.logits[0].float()  # (seq_len, vocab_size)

    # The action tokens are the last n_action_tokens tokens of the
    # input.  For token at position i, its log-prob is determined by
    # the logits at position i-1.
    total_log_prob = 0.0
    for k in range(n_action_tokens):
        pos = seq_len - n_action_tokens + k  # position of the k-th action token
        logit_pos = pos - 1  # logits at pos-1 predict token at pos
        token_id = input_ids[0, pos].item()
        log_softmax = torch.log_softmax(logits[logit_pos], dim=-1)
        total_log_prob += log_softmax[token_id].item()

    return total_log_prob


# ---------------------------------------------------------------------------
# Top-level readout
# ---------------------------------------------------------------------------

def readout(
    vlm: Any,
    payload: list[dict[str, Any]],
    action_names: list[str],
    token_map: dict[str, int | None],
    mode: str = "single",
    n_samples: int = 8,
    existing_reasoning: str | None = None,
    label_permutation: list[str] | None = None,
) -> ReadoutResult:
    """Compute the action-distribution readout.

    Parameters
    ----------
    vlm
        An ``AbstractQwenVLM`` instance.
    payload
        Chat messages up to and including the user prompt.
    action_names
        Sorted list of valid action names.
    token_map
        Output of :func:`check_single_token_actions`.
    mode
        ``"single"``, ``"rao_blackwell"``, or ``"no_reasoning"``.
    n_samples
        Number of reasoning samples for ``rao_blackwell``.
    existing_reasoning
        The ``<think>`` content from the current step (used by
        ``single`` mode).
    label_permutation
        If provided, the action names in this order are used.

    Returns
    -------
    ReadoutResult
    """
    if label_permutation is not None:
        action_names = list(label_permutation)

    if mode == "single":
        sample = extract_distribution(
            vlm, payload, existing_reasoning, action_names, token_map,
        )
        samples = [sample]

    elif mode == "rao_blackwell":
        import re
        samples = []
        for i in range(n_samples):
            logger.info("R3: rao_blackwell sample %d/%d", i + 1, n_samples)
            # Generate a reasoning trace by calling the model
            with vlm._lock:
                response = vlm._send_payload(
                    payload, max_new_tokens=8192, prefill=True,
                )
            # Extract the thinking content
            think_match = re.search(
                r"<think>(.*?)</think>", response, re.DOTALL,
            )
            reasoning = think_match.group(1).strip() if think_match else ""
            sample = extract_distribution(
                vlm, payload, reasoning, action_names, token_map,
            )
            samples.append(sample)

    elif mode == "no_reasoning":
        sample = extract_distribution(
            vlm, payload, None, action_names, token_map,
        )
        samples = [sample]

    else:
        raise ValueError(f"Unknown readout mode: {mode!r}")

    # Compute mean probabilities across samples
    mean_probs: dict[str, float] = {n: 0.0 for n in action_names}
    for s in samples:
        for n in action_names:
            mean_probs[n] += s.probabilities.get(n, 0.0)
    for n in action_names:
        mean_probs[n] /= len(samples)

    return ReadoutResult(
        mode=mode,
        samples=samples,
        mean_probabilities=mean_probs,
        label_permutation=label_permutation,
    )
