# -*- coding: ascii -*-
"""R14: Caching, replay and component freezing.

Content-addressed cache of module outputs, per-component freeze mode for
variance attribution, and a counterfactual runner for re-running the
controller with modified inputs.

Usage::

    from cache import ContentCache, ComponentFreezer, CounterfactualRunner

    cache = ContentCache()
    key = ContentCache.make_key({"prompt": "...", "action": "..."})
    cache.put(key, {"response": "move_forward"})
    assert cache.get(key) == {"response": "move_forward"}

    freezer = ComponentFreezer(config)
    if freezer.should_freeze("monitor"):
        output = freezer.get_cached("monitor", key)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Content-addressed cache
# ---------------------------------------------------------------------------

class ContentCache:
    """Content-addressed cache of module outputs keyed by exact inputs.

    Supports in-memory caching and optional on-disk persistence.
    """

    def __init__(self, cache_dir: str | None = None) -> None:
        self._memory: dict[str, Any] = {}
        self._cache_dir = cache_dir
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)

    @staticmethod
    def make_key(inputs: dict[str, Any]) -> str:
        """SHA-256 of JSON-serialized inputs (deterministic)."""
        canonical = json.dumps(inputs, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def has(self, key: str) -> bool:
        if key in self._memory:
            return True
        if self._cache_dir is not None:
            return os.path.exists(self._disk_path(key))
        return False

    def get(self, key: str) -> Any | None:
        """Retrieve a cached value, or ``None`` if not found."""
        if key in self._memory:
            return self._memory[key]
        if self._cache_dir is not None:
            path = self._disk_path(key)
            if os.path.exists(path):
                with open(path) as f:
                    value = json.load(f)
                self._memory[key] = value
                return value
        return None

    def put(self, key: str, value: Any) -> None:
        """Store a value in the cache."""
        self._memory[key] = value
        if self._cache_dir is not None:
            path = self._disk_path(key)
            with open(path, "w") as f:
                json.dump(value, f, sort_keys=True, default=str)

    def clear(self) -> None:
        """Clear the in-memory cache."""
        self._memory.clear()

    def _disk_path(self, key: str) -> str:
        return os.path.join(self._cache_dir, f"{key}.json")

    def __len__(self) -> int:
        return len(self._memory)


# ---------------------------------------------------------------------------
# Component freezer
# ---------------------------------------------------------------------------

class ComponentFreezer:
    """Freeze one or more pipeline modules for variance attribution.

    When a module is frozen, its output is served from the cache
    (populated on the first call or from a logged run).  Modules that
    are not frozen operate normally.
    """

    # Valid module names
    MODULES = {"monitor", "controller", "curator"}

    def __init__(self, config: dict[str, Any]) -> None:
        cache_cfg = config.get("cache", {}) or {}
        freeze_cfg = cache_cfg.get("freeze", {}) or {}
        self._freeze_flags: dict[str, bool] = {
            m: bool(freeze_cfg.get(m, False)) for m in self.MODULES
        }
        cache_dir = cache_cfg.get("cache_dir", None)
        self._cache = ContentCache(cache_dir)

    def should_freeze(self, module: str) -> bool:
        """Return ``True`` if *module* is frozen."""
        return self._freeze_flags.get(module, False)

    def get_cached(self, module: str, inputs_key: str) -> Any | None:
        """Return cached output for *module*, or ``None``."""
        full_key = f"{module}:{inputs_key}"
        return self._cache.get(full_key)

    def cache_output(
        self, module: str, inputs_key: str, output: Any
    ) -> None:
        """Store output in the cache for *module*."""
        full_key = f"{module}:{inputs_key}"
        self._cache.put(full_key, output)

    @property
    def any_frozen(self) -> bool:
        """Return ``True`` if any module is frozen."""
        return any(self._freeze_flags.values())

    @property
    def cache(self) -> ContentCache:
        """Access the underlying cache."""
        return self._cache


# ---------------------------------------------------------------------------
# Counterfactual runner
# ---------------------------------------------------------------------------

class CounterfactualRunner:
    """R14: Re-run the controller on a logged step with modified inputs.

    Loads a step from a JSONL log, optionally modifies agent inputs
    (monitor descriptions, action history, previous reasoning, step number),
    then re-runs the controller through a provided Mindstorm instance.

    The Mindstorm must use the same model and prompt templates as the
    original run for meaningful results.
    """

    def __init__(
        self,
        config: dict[str, Any],
        mindstorm: Any = None,
    ) -> None:
        self.config = config
        self.mindstorm = mindstorm
        cf_cfg = (config.get("cache", {}) or {}).get("counterfactual", {}) or {}
        self.source_run: str | None = cf_cfg.get("source_run", None)
        self.source_step: int | None = cf_cfg.get("source_step", None)
        self.modifications: dict[str, Any] = cf_cfg.get("modifications", {}) or {}

    def load_step(
        self, jsonl_path: str, step: int
    ) -> dict[str, Any] | None:
        """Load a specific step record from a JSONL file."""
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("type") == "step" and record.get("step") == step:
                    return record
        return None

    def apply_modifications(
        self,
        record: dict[str, Any],
        modifications: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply modifications to a step record's agent inputs.

        Supported modification keys:
            ``monitor_descriptions``: replace monitor descriptions
            ``action_history``: replace action history
            ``previous_reasoning``: replace previous reasoning
            ``step``: change the step number
            ``registry_snapshot``: replace the registry
        """
        mods = modifications or self.modifications
        record = json.loads(json.dumps(record))  # deep copy

        ai = record.get("agent_inputs", {})
        if "monitor_descriptions" in mods:
            ai["monitor_descriptions"] = mods["monitor_descriptions"]
        if "previous_reasoning" in mods:
            ai["previous_reasoning"] = mods["previous_reasoning"]
        record["agent_inputs"] = ai

        if "action_history" in mods:
            record["action_history"] = mods["action_history"]
        if "step" in mods:
            record["step"] = mods["step"]

        state = record.get("state", {})
        if "registry_snapshot" in mods:
            state["registry_snapshot"] = mods["registry_snapshot"]
        record["state"] = state

        return record

    def run(
        self,
        jsonl_path: str | None = None,
        step: int | None = None,
        modifications: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a counterfactual experiment.

        Returns a dict with ``original`` and ``counterfactual`` records,
        plus comparison metrics.
        """
        path = jsonl_path or self.source_run
        target_step = step if step is not None else self.source_step
        if path is None or target_step is None:
            raise ValueError(
                "source_run and source_step must be specified"
            )

        original = self.load_step(path, target_step)
        if original is None:
            raise ValueError(
                f"Step {target_step} not found in {path}"
            )

        modified = self.apply_modifications(
            original, modifications or self.modifications
        )

        result: dict[str, Any] = {
            "original_step": target_step,
            "original_action": (
                original.get("agent_outputs", {}).get("parsed_action")
            ),
            "modifications_applied": list(
                (modifications or self.modifications).keys()
            ),
            "original_record": original,
            "modified_record": modified,
        }

        # If a mindstorm is provided, replay the modified record
        if self.mindstorm is not None:
            ms = self.mindstorm
            state = modified.get("state", {}) or {}
            ai = modified.get("agent_inputs", {}) or {}
            ms.reset_state(
                registry_dict=state.get("registry_snapshot"),
                action_history=modified.get("action_history"),
                previous_reasoning=ai.get("previous_reasoning"),
                step=modified.get("step", 0),
            )
            ms.last_thinking = ai.get("previous_reasoning", "")
            ms.robot_position_str = ai.get("proprioceptive_state", "")

            response = ms()
            li = ms.last_interaction
            result["counterfactual_action"] = li.get("command")
            result["counterfactual_thinking"] = li.get("thinking_content")
            result["action_changed"] = (
                result["original_action"] != result["counterfactual_action"]
            )
        else:
            result["counterfactual_action"] = None
            result["action_changed"] = None

        return result
