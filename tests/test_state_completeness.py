# -*- coding: ascii -*-
"""R5 acceptance: state completeness test.

From the logs alone, reconstruct the exact inputs to every module at every
step, and replaying them through the mock backend reproduces the same
prompts byte-for-byte.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from step_log import StepLogger, StepRecord, validate_step_record

# ---------------------------------------------------------------------------
# Fixtures (shared with test_mindstorm_flags.py)
# ---------------------------------------------------------------------------

PROMPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts",
)
SIM_PROMPTS_DIR = os.path.join(PROMPTS_DIR, "prompts_dingo_simulation")


def _prompt_path(name: str) -> str:
    return os.path.join(PROMPTS_DIR, name)


def _sim_prompt_path(name: str) -> str:
    return os.path.join(SIM_PROMPTS_DIR, name)


def _make_config(**overrides) -> dict:
    cfg = {
        "model": "MockVLM",
        "interface": "isaac_sim",
        "n_monitor_runs": 1,
        "use_memory": True,
        "use_registry": False,
        "use_action_history": True,
        "use_previous_reasoning": True,
        "persistent_memory": False,
        "clear_action_history": False,
        "parse_mode": "strict",
        "parse_max_reasks": 1,
        "decoding": {"temperature": None, "top_p": None, "seed": None},
        "settle": {"enabled": False},
        "tools_definition_file": _sim_prompt_path("tools.json"),
        "controller_system_prompt_file": _sim_prompt_path(
            "controller_system_prompt.txt"
        ),
        "monitor_system_prompt_file": _prompt_path("monitor_system_prompt.txt"),
        "controller_to_monitor_prompt_file": _prompt_path(
            "controller_to_monitor_prompt.txt"
        ),
        "controller_to_response_prompt_file": _prompt_path(
            "controller_to_response_prompt.txt"
        ),
        "default_query_file": _sim_prompt_path("default_query.txt"),
        "memory_update_prompt_file": _prompt_path("memory_update_prompt.txt"),
        "meta_analysis_prompt_file": _prompt_path("meta_analysis_prompt.txt"),
        "command_execution_event_file": _prompt_path(
            "command_execution_event.txt"
        ),
        "object_detection_event_file": _prompt_path(
            "object_detection_event.txt"
        ),
        "memory_curator_prompt_file": _prompt_path("memory_curator.txt"),
        "sim_cameras": [],
    }
    cfg.update(overrides)
    return cfg


def _make_mock_vlm_class(responses=None):
    from backbone import MockVLM

    class _ConfiguredMockVLM(MockVLM):
        def __init__(self, **kwargs):
            if responses is not None:
                kwargs["responses"] = responses
            super().__init__(**kwargs)

    return _ConfiguredMockVLM


def _make_mindstorm(config_overrides=None, responses=None):
    overrides = dict(config_overrides or {})
    overrides.setdefault("model", "MockVLM")
    cfg = _make_config(**overrides)

    mock_cls = _make_mock_vlm_class(responses)
    with patch("mindstorm.MockVLM", mock_cls):
        from mindstorm import Mindstorm
        ms = Mindstorm(cfg)

    return ms


# ---------------------------------------------------------------------------
# The completeness test
# ---------------------------------------------------------------------------


class TestStateCompleteness(unittest.TestCase):
    """R5 acceptance: logged state is sufficient to reconstruct prompts."""

    # Mock responses: two pipeline calls per step (visual query + controller
    # response).  With sim_cameras=[] there are no monitor calls.
    RESPONSES = [
        # step 1: visual query, controller response
        "What do you see?",
        "<think>I should move forward</think><result>move_forward</result>",
        # step 2: visual query, controller response
        "Check for obstacles",
        "<think>Now rotate right</think><result>rotate_right</result>",
        # step 3: visual query, controller response
        "Look around",
        "<think>Move forward again</think><result>move_forward</result>",
    ]

    def test_prompt_reconstruction(self):
        """Run 3 steps, log, reconstruct state, replay, compare hashes."""
        num_steps = 3

        with tempfile.TemporaryDirectory() as tmpdir:
            # --- Phase 1: run steps and log via StepLogger ---
            ms1 = _make_mindstorm(responses=list(self.RESPONSES))
            step_logger = StepLogger(tmpdir, run_id="completeness_test")

            captured_hashes = []

            for step_idx in range(1, num_steps + 1):
                response = ms1()

                li = ms1.last_interaction
                captured_hashes.append(li["system_prompt_hash"])

                rec = StepRecord("completeness_test", step_idx)
                rec.set_agent_inputs(
                    proprioceptive_state=ms1.robot_position_str,
                    visual_query=li.get("monitor_prompt"),
                    image_refs=[],
                    monitor_descriptions=li.get("monitor_responses"),
                    previous_reasoning=li.get("previous_reasoning"),
                    rendered_history=ms1._render_react_history(),
                    rendered_registry=li.get("environment_memory"),
                    registry_version=li.get("registry_version"),
                )
                rec.set("system_prompt_hash", li.get("system_prompt_hash"))
                rec.set_agent_outputs(
                    raw_responses={"controller": li.get("full_response")},
                    think_content=li.get("thinking_content"),
                    parsed_action=li.get("command"),
                    parse_status=li.get("parse_status"),
                )
                rec.set_state(
                    registry_snapshot=ms1.landmark_memory.to_dict(),
                )
                rec.set(
                    "action_history",
                    list(ms1._action_history),
                )

                ms1.record_action_result("ok")
                step_logger.write_step(rec)

            ms1.close()

            # --- Phase 2: read logs, reconstruct state, replay ---
            with open(step_logger.jsonl_path) as f:
                logged_steps = [json.loads(line) for line in f]

            self.assertEqual(len(logged_steps), num_steps)

            for i, logged in enumerate(logged_steps):
                step_idx = i + 1
                ai = logged["agent_inputs"]

                # create a fresh Mindstorm for each step to avoid state
                # leakage between replay steps
                ms2 = _make_mindstorm(responses=list(self.RESPONSES))

                # reconstruct agent state from logs
                if i > 0:
                    prev = logged_steps[i - 1]
                    # action_history is stored as a top-level custom field
                    prev_history = prev.get("action_history")
                    prev_state = prev.get("state", {}) or {}
                    ms2.reset_state(
                        registry_dict=prev_state.get("registry_snapshot"),
                        action_history=prev_history,
                        previous_reasoning=ai["previous_reasoning"],
                        step=i,
                    )
                    # need to set previous reasoning again since reset_state
                    # uses it for the initial_reasoning snapshot, but the
                    # actual last_thinking needs to match what was injected
                    ms2.last_thinking = ai["previous_reasoning"]
                else:
                    # first step: default initial state, just ensure
                    # previous reasoning matches
                    ms2.last_thinking = ai["previous_reasoning"]

                ms2.robot_position_str = ai["proprioceptive_state"] or ""

                # set the mock to return the same responses as this step
                # (2 calls per step: visual query + controller response)
                step_responses = self.RESPONSES[i * 2:(i + 1) * 2]
                ms2.pipeline._responses = list(step_responses)
                ms2.pipeline._call_count = 0

                _ = ms2()

                # verify: the system prompt hash must match byte-for-byte
                replay_hash = ms2.last_interaction["system_prompt_hash"]
                self.assertEqual(
                    replay_hash,
                    captured_hashes[i],
                    f"System prompt hash mismatch at step {step_idx}: "
                    f"replay={replay_hash[:12]}... vs "
                    f"original={captured_hashes[i][:12]}...",
                )

                # also verify against the logged hash
                self.assertEqual(
                    replay_hash,
                    logged["system_prompt_hash"],
                    f"System prompt hash mismatch with log at step {step_idx}",
                )

                ms2.close()

    def test_schema_validation(self):
        """Every logged step record passes schema validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ms = _make_mindstorm(responses=list(self.RESPONSES))
            step_logger = StepLogger(tmpdir, run_id="schema_test")

            for step_idx in range(1, 4):
                response = ms()
                li = ms.last_interaction

                rec = StepRecord("schema_test", step_idx)
                rec.set_agent_inputs(
                    proprioceptive_state=ms.robot_position_str,
                    visual_query=li.get("monitor_prompt"),
                    image_refs=[],
                    monitor_descriptions=li.get("monitor_responses"),
                    previous_reasoning=li.get("previous_reasoning"),
                    rendered_history=ms._render_react_history(),
                    rendered_registry=li.get("environment_memory"),
                    registry_version=li.get("registry_version"),
                )
                rec.set_agent_outputs(
                    raw_responses={"controller": li.get("full_response")},
                    think_content=li.get("thinking_content"),
                    parsed_action=li.get("command"),
                    parse_status=li.get("parse_status"),
                )
                rec.set_state(
                    registry_snapshot=ms.landmark_memory.to_dict(),
                )

                ms.record_action_result("ok")
                step_logger.write_step(rec)

            ms.close()

            with open(step_logger.jsonl_path) as f:
                for line in f:
                    record = json.loads(line)
                    issues = validate_step_record(record)
                    self.assertEqual(
                        issues,
                        [],
                        f"Validation issues: {issues}",
                    )


if __name__ == "__main__":
    unittest.main()
