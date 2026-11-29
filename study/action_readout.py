# -*- coding: ascii -*-

from __future__ import annotations

import dataclasses
import logging
import math
import random
import re as _re
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ActionDistribution:
    # distribution over actions for a single reasoning trace

    raw_logits: dict[str, float]
    # action_name -> raw logit (unnormalised); for multi-token scoring
    # this is the total log-probability, not a single logit value

    probabilities: dict[str, float]
    # action_name -> softmax probability (sums to 1 over actions)

    method: str
    # "single_token" or "multi_token"

    reasoning_text: str | None
    # the <think> content used for this sample (None for no_reasoning mode)


@dataclasses.dataclass
class ReadoutResult:
    # aggregate readout result for one step

    mode: str
    # "single", "rao_blackwell", or "no_reasoning"

    samples: list[ActionDistribution]
    # length 1 for single/no_reasoning, N for rao_blackwell

    mean_probabilities: dict[str, float]
    # averaged over samples

    label_permutation: list[str] | None
    # if label-bias test was active, the permutation used


# ---------------------------------------------------------------------------
# tokenisation check (called once at startup)
# ---------------------------------------------------------------------------

def check_single_token_actions(
    processor: Any,
    action_names: list[str],
    prefill_context: str,
) -> dict[str, int | None]:
    # check whether each action name is a single token in context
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


def tokenize_actions(
    processor: Any,
    action_names: list[str],
    prefill_context: str,
) -> dict[str, list[int]]:
    # tokenize each action name in context; returns full ID sequences
    prefix_ids = processor.tokenizer.encode(
        prefill_context, add_special_tokens=False,
    )
    prefix_len = len(prefix_ids)
    result: dict[str, list[int]] = {}
    for name in action_names:
        ids = processor.tokenizer.encode(
            prefill_context + name, add_special_tokens=False,
        )
        result[name] = ids[prefix_len:]
    return result


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _softmax(values: list[float]) -> list[float]:
    # numerically stable softmax over a list of floats
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


def _build_continuation(reasoning_text: str | None) -> str:
    # builds the assistant continuation string up to <result>
    if reasoning_text is None:
        # no_reasoning mode: empty think block
        return "<think>\n</think>\n<result>"
    return f"<think>\n{reasoning_text}\n</think>\n<result>"


def _tokenise_action_in_context(
    processor: Any,
    continuation_base: str,
    action_name: str,
) -> list[int]:
    # returns the token IDs for action_name when appended to continuation_base
    base_ids = processor.tokenizer.encode(
        continuation_base, add_special_tokens=False,
    )
    full_ids = processor.tokenizer.encode(
        continuation_base + action_name, add_special_tokens=False,
    )
    return full_ids[len(base_ids):]


# ---------------------------------------------------------------------------
# distribution extraction
# ---------------------------------------------------------------------------

def extract_distribution(
    vlm: Any,
    payload: list[dict[str, Any]],
    reasoning_text: str | None,
    action_names: list[str],
    token_map: dict[str, int | None],
) -> ActionDistribution:
    # extracts the action distribution for one reasoning sample
    import torch  # lazy import

    continuation_base = _build_continuation(reasoning_text)
    all_single = all(token_map.get(n) is not None for n in action_names)

    if all_single:
        # single-token path: one forward pass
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

    # multi-token path: one forward pass per action
    log_probs: dict[str, float] = {}
    for name in action_names:
        action_token_ids = _tokenise_action_in_context(
            vlm._processor, continuation_base, name,
        )
        if not action_token_ids:
            logger.warning("R3: action %r has 0 tokens -- skipping", name)
            log_probs[name] = float("-inf")
            continue

        # builds continuation with the full action included
        full_continuation = continuation_base + name
        logits = vlm._forward_logits(payload, full_continuation)

        # needs log-probs at each position where an action token was
        # generated; a single forward pass over the full sequence gives
        # logits at every position, but _forward_logits only returns the
        # last position's logits; for multi-token we call a special
        # helper that returns all logits for the action-token span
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
    # scores a multi-token action via a single forward pass; returns the
    # total log-probability (sum of per-token log-probs)
    import torch  # lazy import

    full_continuation = continuation_base + action_name

    # builds base prompt via chat template; tokenises continuation
    # separately to avoid the template modifying <think>/<result> tags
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

    # the action tokens are the last n_action_tokens tokens of the
    # input; for token at position i, its log-prob is determined by
    # the logits at position i-1
    total_log_prob = 0.0
    for k in range(n_action_tokens):
        pos = seq_len - n_action_tokens + k  # position of the k-th action token
        logit_pos = pos - 1  # logits at pos-1 predict token at pos
        token_id = input_ids[0, pos].item()
        log_softmax = torch.log_softmax(logits[logit_pos], dim=-1)
        total_log_prob += log_softmax[token_id].item()

    return total_log_prob


# ---------------------------------------------------------------------------
# chat-completion logprobs extraction (API backends)
# ---------------------------------------------------------------------------

def _locate_action_tokens(
    logprobs_content: list[dict[str, Any]],
) -> tuple[int, int, str] | None:
    # finds the action name's token range in the logprobs stream; returns
    # (start_idx, end_idx, action_name) or None if not found
    text = ""
    token_starts: list[int] = []
    for entry in logprobs_content:
        token_starts.append(len(text))
        text += entry.get("token", "")

    m = _re.search(r"<result>\s*([\w]+)", text)
    if m is None:
        return None

    action_name = m.group(1)
    action_char_start = m.start(1)
    action_char_end = m.end(1)

    start_idx: int | None = None
    end_idx = len(logprobs_content)
    for i, cs in enumerate(token_starts):
        tok_len = len(logprobs_content[i].get("token", ""))
        ce = cs + tok_len
        if start_idx is None and ce > action_char_start:
            start_idx = i
        if cs >= action_char_end:
            end_idx = i
            break

    if start_idx is None:
        return None
    return start_idx, end_idx, action_name


def extract_distribution_from_chat_logprobs(
    logprobs_content: list[dict[str, Any]],
    action_names: list[str],
    action_token_seqs: dict[str, list[int]],
    reasoning_text: str | None = None,
) -> ActionDistribution | None:
    # builds an action distribution from chat-completion logprobs; for
    # the generated action the total log-probability is exact (sum of
    # per-token logprobs); for alternatives the probability is estimated
    # using top_logprobs at the first diverging token
    loc = _locate_action_tokens(logprobs_content)
    if loc is None:
        logger.warning("R3-chat: could not locate action tokens in logprobs")
        return None

    start_idx, end_idx, generated_action = loc
    if generated_action not in action_token_seqs:
        logger.warning(
            "R3-chat: generated action %r not in action set", generated_action,
        )
        return None

    n_action_tokens = end_idx - start_idx
    generated_ids = [
        logprobs_content[start_idx + k]["token_id"]
        for k in range(n_action_tokens)
    ]

    log_probs: dict[str, float] = {}

    for action_name in action_names:
        action_ids = action_token_seqs[action_name]

        if action_name == generated_action:
            # exact total log-probability from per-token logprobs
            lp = sum(
                logprobs_content[start_idx + k]["logprob"]
                for k in range(n_action_tokens)
            )
            log_probs[action_name] = lp
            continue

        # walks the token sequence: shared-prefix tokens reuse the
        # generated logprobs; at the first divergence, checks
        # top_logprobs for the alternative token and distributes the
        # remaining probability uniformly among sibling actions
        lp = 0.0
        n_compare = min(n_action_tokens, len(action_ids))
        diverged = False

        for k in range(n_compare):
            pos = start_idx + k
            if k < len(action_ids) and action_ids[k] == generated_ids[k]:
                lp += logprobs_content[pos]["logprob"]
            else:
                # divergence: looks in top_logprobs for the target token
                target_id = action_ids[k] if k < len(action_ids) else None
                found = False
                if target_id is not None:
                    for entry in logprobs_content[pos].get("top_logprobs", []):
                        if entry.get("token_id") == target_id:
                            lp += entry["logprob"]
                            found = True
                            break
                if not found:
                    lp += -50.0  # floor value

                # uniform split over sibling actions that share the
                # prefix through this position
                prefix = action_ids[: k + 1]
                siblings = sum(
                    1 for n in action_names
                    if action_token_seqs[n][: k + 1] == prefix
                )
                if siblings > 1:
                    lp -= math.log(siblings)

                diverged = True
                break

        if not diverged and len(action_ids) != n_action_tokens:
            lp += -50.0

        log_probs[action_name] = lp

    probs_list = _softmax([log_probs[n] for n in action_names])
    probs = dict(zip(action_names, probs_list))

    return ActionDistribution(
        raw_logits=log_probs,
        probabilities=probs,
        method="chat_logprobs",
        reasoning_text=reasoning_text,
    )


# ---------------------------------------------------------------------------
# top-level readout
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
    action_token_seqs: dict[str, list[int]] | None = None,
    controller_logprobs: dict[str, Any] | None = None,
) -> ReadoutResult:
    # computes the action-distribution readout
    if label_permutation is not None:
        action_names = list(label_permutation)

    # API-based path (chat-completion logprobs)
    if action_token_seqs is not None and hasattr(vlm, "_readout_generate"):
        return _readout_via_chat_logprobs(
            vlm, payload, action_names, action_token_seqs,
            mode, n_samples, existing_reasoning,
            label_permutation, controller_logprobs,
        )

    # local-model path (direct logit access)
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
            # generates a reasoning trace by calling the model
            with vlm._lock:
                response = vlm._send_payload(
                    payload, max_new_tokens=8192, prefill=True,
                )
            # extracts the thinking content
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

    # computes mean probabilities across samples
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


def _readout_via_chat_logprobs(
    vlm: Any,
    payload: list[dict[str, Any]],
    action_names: list[str],
    action_token_seqs: dict[str, list[int]],
    mode: str,
    n_samples: int,
    existing_reasoning: str | None,
    label_permutation: list[str] | None,
    controller_logprobs: dict[str, Any] | None,
) -> ReadoutResult:
    # readout implementation for API backends using chat-completion logprobs
    samples: list[ActionDistribution] = []

    if mode == "single":
        content = (controller_logprobs or {}).get("content") or []
        if content:
            sample = extract_distribution_from_chat_logprobs(
                content, action_names, action_token_seqs,
                reasoning_text=existing_reasoning,
            )
        else:
            logger.warning("R3-chat: no controller logprobs; making new call")
            sample = None

        if sample is None:
            response, lp_data = vlm._readout_generate(payload)
            content = (lp_data or {}).get("content") or []
            think_match = _re.search(
                r"<think>(.*?)</think>", response, _re.DOTALL,
            )
            reasoning = think_match.group(1).strip() if think_match else ""
            sample = extract_distribution_from_chat_logprobs(
                content, action_names, action_token_seqs,
                reasoning_text=reasoning,
            )

        if sample is not None:
            samples.append(sample)

    elif mode == "rao_blackwell":
        for i in range(n_samples):
            logger.info("R3-chat: rao_blackwell sample %d/%d", i + 1, n_samples)
            response, lp_data = vlm._readout_generate(payload)
            content = (lp_data or {}).get("content") or []
            think_match = _re.search(
                r"<think>(.*?)</think>", response, _re.DOTALL,
            )
            reasoning = think_match.group(1).strip() if think_match else ""
            sample = extract_distribution_from_chat_logprobs(
                content, action_names, action_token_seqs,
                reasoning_text=reasoning,
            )
            if sample is not None:
                samples.append(sample)

    elif mode == "no_reasoning":
        response, lp_data = vlm._readout_generate(payload)
        content = (lp_data or {}).get("content") or []
        sample = extract_distribution_from_chat_logprobs(
            content, action_names, action_token_seqs,
            reasoning_text=None,
        )
        if sample is not None:
            samples.append(sample)

    else:
        raise ValueError(f"Unknown readout mode: {mode!r}")

    if not samples:
        logger.warning("R3-chat: no valid samples; returning uniform")
        uniform_p = 1.0 / len(action_names)
        return ReadoutResult(
            mode=mode,
            samples=[],
            mean_probabilities={n: uniform_p for n in action_names},
            label_permutation=label_permutation,
        )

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
