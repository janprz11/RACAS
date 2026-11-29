# -*- coding: ascii -*-
"""Tests for config_utils.py -- validation, hashing, run IDs."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_utils import (
    config_hash,
    library_versions,
    run_id,
    save_run_metadata,
    validate_config,
)

PROMPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts",
)
SIM_PROMPTS_DIR = os.path.join(PROMPTS_DIR, "prompts_dingo_simulation")


def _minimal_config(**overrides):
    cfg = {
        "algorithm": "mindstorm",
        "model": "ChatGPT56Sol",
        "interface": "isaac_sim",
        "n_monitor_runs": 1,
        "use_memory": True,
        "use_registry": True,
        "use_action_history": True,
        "use_previous_reasoning": True,
        "persistent_memory": False,
        "parse_mode": "strict",
        "parse_max_reasks": 1,
        "num_episodes": 10,
        "max_instructions": 100,
        "decoding": {"temperature": 0.7, "top_p": 1.0, "seed": 42},
        "settle": {"enabled": False},
        "controller_system_prompt_file": os.path.join(
            SIM_PROMPTS_DIR, "controller_system_prompt.txt"
        ),
        "monitor_system_prompt_file": os.path.join(
            PROMPTS_DIR, "monitor_system_prompt.txt"
        ),
        "controller_to_monitor_prompt_file": os.path.join(
            PROMPTS_DIR, "controller_to_monitor_prompt.txt"
        ),
        "controller_to_response_prompt_file": os.path.join(
            PROMPTS_DIR, "controller_to_response_prompt.txt"
        ),
        "tools_definition_file": os.path.join(
            SIM_PROMPTS_DIR, "tools.json"
        ),
        "memory_update_prompt_file": os.path.join(
            PROMPTS_DIR, "memory_update_prompt.txt"
        ),
        "memory_curator_prompt_file": os.path.join(
            PROMPTS_DIR, "memory_curator.txt"
        ),
    }
    cfg.update(overrides)
    return cfg


class TestValidateConfig:

    def test_valid_config_no_issues(self):
        cfg = _minimal_config()
        issues = validate_config(cfg)
        assert len(issues) == 0

    def test_missing_required_key(self):
        cfg = _minimal_config()
        del cfg["model"]
        issues = validate_config(cfg)
        assert any("model" in i for i in issues)

    def test_strict_raises(self):
        cfg = _minimal_config()
        del cfg["algorithm"]
        try:
            validate_config(cfg, strict=True)
            assert False, "should have raised ValueError"
        except ValueError as e:
            assert "algorithm" in str(e)

    def test_missing_decoding_block(self):
        cfg = _minimal_config()
        del cfg["decoding"]
        issues = validate_config(cfg)
        assert any("decoding" in i for i in issues)

    def test_missing_settle_for_isaac_sim(self):
        cfg = _minimal_config()
        del cfg["settle"]
        issues = validate_config(cfg)
        assert any("settle" in i for i in issues)

    def test_settle_not_required_for_other_interfaces(self):
        cfg = _minimal_config(interface="dingo_ros2")
        del cfg["settle"]
        issues = validate_config(cfg)
        assert not any("settle" in i for i in issues)


class TestConfigHash:

    def test_deterministic(self):
        cfg = _minimal_config()
        h1 = config_hash(cfg)
        h2 = config_hash(cfg)
        assert h1 == h2

    def test_differs_on_change(self):
        cfg1 = _minimal_config(num_episodes=10)
        cfg2 = _minimal_config(num_episodes=20)
        assert config_hash(cfg1) != config_hash(cfg2)

    def test_order_independent(self):
        cfg1 = {"a": 1, "b": 2}
        cfg2 = {"b": 2, "a": 1}
        assert config_hash(cfg1) == config_hash(cfg2)


class TestRunId:

    def test_format(self):
        cfg = _minimal_config()
        rid = run_id(cfg, repetition=0)
        assert rid.endswith("_r000")
        assert len(rid) == 17  # 12 hex + '_r' + '000'

    def test_different_repetitions(self):
        cfg = _minimal_config()
        r0 = run_id(cfg, repetition=0)
        r1 = run_id(cfg, repetition=1)
        assert r0 != r1
        # same config prefix
        assert r0[:12] == r1[:12]


class TestSaveRunMetadata:

    def test_files_created(self):
        cfg = _minimal_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            save_run_metadata(tmpdir, cfg)
            assert os.path.isfile(os.path.join(tmpdir, "resolved_config.json"))
            assert os.path.isfile(os.path.join(tmpdir, "run_metadata.json"))

            with open(os.path.join(tmpdir, "run_metadata.json")) as f:
                meta = json.load(f)
            assert "config_hash" in meta
            assert "git" in meta
            assert "prompt_hashes" in meta
            assert "library_versions" in meta


class TestLibraryVersions:

    def test_python_present(self):
        v = library_versions()
        assert "python" in v
