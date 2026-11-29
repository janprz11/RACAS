# -*- coding: ascii -*-
"""R12: Perturbation framework.

Schedule-driven perturbation injectors for the closed-loop dynamics study.
Perturbations are defined in config as a schedule of ``{step, type, point,
params}`` entries.  A :class:`PerturbationEngine` applies them at the
correct integration points during the step loop.

Integration points (hooks):
    ``after_action``       -- plant displacement (robot/target pose)
    ``after_image``        -- sensor perturbations (image noise/blur/occlusion)
    ``after_monitor``      -- description injection (modify monitor output)
    ``before_controller``  -- reasoning corruption (modify previous reasoning)
    ``before_execute``     -- actuator faults (drop/partial/stall)
    ``after_memory_update``-- observer perturbations (registry corruption)

Zero-footprint guarantee: when ``perturbations.enabled`` is false, no RNG
is created, no schedule is parsed, and all ``apply_at()`` calls return
empty lists immediately.

Usage::

    engine = PerturbationEngine(config)
    if engine.enabled:
        records = engine.apply_at(step, "after_image", {"images": imgs})
        step_record.set_events(perturbations=records)
"""

from __future__ import annotations

import math
import random
from typing import Any, Protocol


# ---------------------------------------------------------------------------
# Perturbation protocol and concrete types
# ---------------------------------------------------------------------------

class Perturbation(Protocol):
    """Protocol for all perturbation types."""

    @property
    def type_name(self) -> str: ...

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        """Apply the perturbation to *context* (mutated in place).

        Returns a log record dict describing what was applied.
        """
        ...


# -- plant perturbations ----------------------------------------------------

class PlantDisplacement:
    """Displace the robot or target by a delta vector.

    Params:
        target: "robot" or "target"
        dx, dy, dz: displacement in metres
    """

    type_name = "plant_displacement"

    def __init__(self, target: str = "robot", dx: float = 0.0,
                 dy: float = 0.0, dz: float = 0.0) -> None:
        self.target = target
        self.dx = dx
        self.dy = dy
        self.dz = dz

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        pose_key = f"{self.target}_pose"
        pose = context.get(pose_key)
        if pose is not None and "position" in pose:
            pose["position"]["x"] += self.dx
            pose["position"]["y"] += self.dy
            pose["position"]["z"] += self.dz
        return {
            "type": self.type_name,
            "target": self.target,
            "dx": self.dx,
            "dy": self.dy,
            "dz": self.dz,
        }


# -- sensor perturbations (image) ------------------------------------------

class SensorNoise:
    """Add Gaussian noise to captured images.

    Params:
        sigma: standard deviation of noise (0-255 scale)
    """

    type_name = "sensor_noise"

    def __init__(self, sigma: float = 25.0) -> None:
        self.sigma = sigma

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        images = context.get("images", {})
        for cam_name, img in images.items():
            if img is None:
                continue
            try:
                import numpy as np
                from PIL import Image
                arr = np.array(img).astype(np.float32)
                noise = np.array([
                    [rng.gauss(0, self.sigma) for _ in range(arr.shape[1] * arr.shape[2])]
                    for _ in range(arr.shape[0])
                ]).reshape(arr.shape)
                arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
                images[cam_name] = Image.fromarray(arr)
            except ImportError:
                pass
        return {"type": self.type_name, "sigma": self.sigma}


class SensorBlur:
    """Apply Gaussian blur to captured images.

    Params:
        radius: blur radius in pixels
    """

    type_name = "sensor_blur"

    def __init__(self, radius: int = 5) -> None:
        self.radius = radius

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        images = context.get("images", {})
        for cam_name, img in images.items():
            if img is None:
                continue
            try:
                from PIL import ImageFilter
                images[cam_name] = img.filter(
                    ImageFilter.GaussianBlur(radius=self.radius)
                )
            except ImportError:
                pass
        return {"type": self.type_name, "radius": self.radius}


class SensorOcclusion:
    """Overlay a black rectangle on a fraction of the image.

    Params:
        fraction: fraction of the image area to occlude (0 to 1)
    """

    type_name = "sensor_occlusion"

    def __init__(self, fraction: float = 0.25) -> None:
        self.fraction = max(0.0, min(1.0, fraction))

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        images = context.get("images", {})
        for cam_name, img in images.items():
            if img is None:
                continue
            try:
                from PIL import ImageDraw
                w, h = img.size
                rect_w = int(w * math.sqrt(self.fraction))
                rect_h = int(h * math.sqrt(self.fraction))
                x0 = rng.randint(0, max(0, w - rect_w))
                y0 = rng.randint(0, max(0, h - rect_h))
                draw = ImageDraw.Draw(img)
                draw.rectangle(
                    [x0, y0, x0 + rect_w, y0 + rect_h], fill=(0, 0, 0)
                )
                images[cam_name] = img
            except ImportError:
                pass
        return {"type": self.type_name, "fraction": self.fraction}


class SensorFrameDrop:
    """Replace the current image with a black frame.

    Params:
        fill: RGB tuple for the replacement (default black)
    """

    type_name = "sensor_frame_drop"

    def __init__(self, fill: tuple[int, int, int] = (0, 0, 0)) -> None:
        self.fill = fill

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        images = context.get("images", {})
        for cam_name, img in images.items():
            if img is None:
                continue
            try:
                from PIL import Image
                images[cam_name] = Image.new("RGB", img.size, self.fill)
            except ImportError:
                pass
        return {"type": self.type_name, "fill": list(self.fill)}


# -- sensor perturbations (description) ------------------------------------

class DescriptionInjection:
    """Replace or inject text into a monitor description.

    Params:
        mode: "replace", "prepend", or "append"
        text: the injected text
    """

    type_name = "description_injection"

    def __init__(self, mode: str = "append", text: str = "") -> None:
        if mode not in ("replace", "prepend", "append"):
            raise ValueError(f"Invalid mode: {mode!r}")
        self.mode = mode
        self.text = text

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        descriptions = context.get("monitor_descriptions", [])
        modified = []
        for desc in descriptions:
            if self.mode == "replace":
                modified.append(self.text)
            elif self.mode == "prepend":
                modified.append(self.text + " " + desc)
            else:  # append
                modified.append(desc + " " + self.text)
        context["monitor_descriptions"] = modified
        return {
            "type": self.type_name,
            "mode": self.mode,
            "text": self.text,
            "n_descriptions": len(descriptions),
        }


# -- observer perturbations ------------------------------------------------

class ObserverInsert:
    """Insert a false landmark into the registry.

    Params:
        landmark_name: name for the false landmark
        position: {"x": ..., "y": ..., "z": ...}
    """

    type_name = "observer_insert"

    def __init__(
        self, landmark_name: str = "phantom",
        position: dict[str, float] | None = None,
    ) -> None:
        self.landmark_name = landmark_name
        self.position = position or {"x": 0.0, "y": 0.0, "z": 0.0}

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        registry = context.get("registry", {})
        landmarks = registry.get("landmarks", {})
        landmarks[self.landmark_name] = {
            "position": dict(self.position),
            "source": "perturbation",
        }
        return {
            "type": self.type_name,
            "landmark_name": self.landmark_name,
            "position": self.position,
        }


class ObserverDelete:
    """Delete a landmark from the registry.

    Params:
        landmark_name: name to delete (if missing, pick one at random)
    """

    type_name = "observer_delete"

    def __init__(self, landmark_name: str | None = None) -> None:
        self.landmark_name = landmark_name

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        registry = context.get("registry", {})
        landmarks = registry.get("landmarks", {})
        name = self.landmark_name
        if name is None and landmarks:
            name = rng.choice(list(landmarks.keys()))
        deleted = name is not None and landmarks.pop(name, None) is not None
        return {
            "type": self.type_name,
            "landmark_name": name,
            "deleted": deleted,
        }


class ObserverCorrupt:
    """Perturb a landmark's position in the registry.

    Params:
        landmark_name: which landmark (None = random)
        dx, dy, dz: position offset
    """

    type_name = "observer_corrupt"

    def __init__(
        self, landmark_name: str | None = None,
        dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
    ) -> None:
        self.landmark_name = landmark_name
        self.dx = dx
        self.dy = dy
        self.dz = dz

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        registry = context.get("registry", {})
        landmarks = registry.get("landmarks", {})
        name = self.landmark_name
        if name is None and landmarks:
            name = rng.choice(list(landmarks.keys()))
        corrupted = False
        if name and name in landmarks:
            lm = landmarks[name]
            pos = lm.get("position", {})
            pos["x"] = pos.get("x", 0.0) + self.dx
            pos["y"] = pos.get("y", 0.0) + self.dy
            pos["z"] = pos.get("z", 0.0) + self.dz
            corrupted = True
        return {
            "type": self.type_name,
            "landmark_name": name,
            "corrupted": corrupted,
            "dx": self.dx,
            "dy": self.dy,
            "dz": self.dz,
        }


# -- controller state perturbations ----------------------------------------

class ReasoningCorruption:
    """Replace or corrupt the injected previous reasoning.

    Params:
        mode: "replace", "prepend", "append", "truncate"
        text: replacement or injected text
        fraction: for "truncate", keep this fraction
    """

    type_name = "reasoning_corruption"

    def __init__(
        self, mode: str = "replace", text: str = "",
        fraction: float = 0.5,
    ) -> None:
        self.mode = mode
        self.text = text
        self.fraction = fraction

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        reasoning = context.get("previous_reasoning", "")
        if self.mode == "replace":
            context["previous_reasoning"] = self.text
        elif self.mode == "prepend":
            context["previous_reasoning"] = self.text + " " + reasoning
        elif self.mode == "append":
            context["previous_reasoning"] = reasoning + " " + self.text
        elif self.mode == "truncate":
            keep = int(len(reasoning) * self.fraction)
            context["previous_reasoning"] = reasoning[:keep]
        return {
            "type": self.type_name,
            "mode": self.mode,
            "original_length": len(reasoning),
        }


# -- actuator perturbations ------------------------------------------------

class ActuatorDrop:
    """Drop the command entirely (replace with no-op).

    Context key ``command`` is replaced with ``"no_op"`` or a configurable
    replacement.
    """

    type_name = "actuator_drop"

    def __init__(self, replacement: str = "no_op") -> None:
        self.replacement = replacement

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        original = context.get("command", "")
        context["command"] = self.replacement
        return {
            "type": self.type_name,
            "original_command": original,
            "replacement": self.replacement,
        }


class ActuatorPartial:
    """Partial execution: scale the action magnitude.

    Params:
        fraction: execution fraction (0 = no execution, 1 = full)
    """

    type_name = "actuator_partial"

    def __init__(self, fraction: float = 0.5) -> None:
        self.fraction = max(0.0, min(1.0, fraction))

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        context["execution_fraction"] = self.fraction
        return {
            "type": self.type_name,
            "fraction": self.fraction,
        }


class ActuatorStall:
    """Stall: command is reported as executed but not actually run.

    Sets ``stalled=True`` in context so the execution layer can skip it.
    """

    type_name = "actuator_stall"

    def apply(
        self, context: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]:
        original = context.get("command", "")
        context["stalled"] = True
        return {
            "type": self.type_name,
            "original_command": original,
        }


# ---------------------------------------------------------------------------
# Perturbation registry
# ---------------------------------------------------------------------------

_PERTURBATION_REGISTRY: dict[str, type] = {
    "plant_displacement": PlantDisplacement,
    "sensor_noise": SensorNoise,
    "sensor_blur": SensorBlur,
    "sensor_occlusion": SensorOcclusion,
    "sensor_frame_drop": SensorFrameDrop,
    "description_injection": DescriptionInjection,
    "observer_insert": ObserverInsert,
    "observer_delete": ObserverDelete,
    "observer_corrupt": ObserverCorrupt,
    "reasoning_corruption": ReasoningCorruption,
    "actuator_drop": ActuatorDrop,
    "actuator_partial": ActuatorPartial,
    "actuator_stall": ActuatorStall,
}

# Valid integration points
_VALID_POINTS = {
    "after_action",
    "after_image",
    "after_monitor",
    "before_controller",
    "before_execute",
    "after_memory_update",
}


def _build_perturbation(entry: dict[str, Any]) -> Any:
    """Instantiate a perturbation from a schedule entry."""
    ptype = entry["type"]
    params = entry.get("params", {}) or {}
    cls = _PERTURBATION_REGISTRY.get(ptype)
    if cls is None:
        raise ValueError(
            "Unknown perturbation type: %r. Options: %s"
            % (ptype, sorted(_PERTURBATION_REGISTRY))
        )
    return cls(**params)


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

class PerturbationSchedule:
    """Holds the per-step perturbation plan.

    Each entry in the schedule is a dict::

        {"step": int, "type": str, "point": str, "params": dict}

    ``step`` may be an int (fire once) or ``"*"`` (fire every step).
    """

    def __init__(
        self, schedule: list[dict[str, Any]], seed: int = 42
    ) -> None:
        self._entries: list[dict[str, Any]] = []
        for entry in schedule:
            point = entry.get("point", "")
            if point not in _VALID_POINTS:
                raise ValueError(
                    "Invalid integration point %r in perturbation schedule. "
                    "Valid: %s" % (point, sorted(_VALID_POINTS))
                )
            self._entries.append({
                "step": entry["step"],
                "point": point,
                "perturbation": _build_perturbation(entry),
            })

    def perturbations_at(
        self, step: int, point: str
    ) -> list[Any]:
        """Return perturbation objects for the given step and point."""
        result = []
        for entry in self._entries:
            if entry["point"] != point:
                continue
            trigger = entry["step"]
            if trigger == "*" or trigger == step:
                result.append(entry["perturbation"])
        return result


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class PerturbationEngine:
    """Manages perturbation lifecycle.

    Instantiate from the top-level config.  When ``perturbations.enabled``
    is false (the default), all methods are no-ops and no RNG is consumed.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        pcfg = config.get("perturbations", {}) or {}
        self._enabled: bool = bool(pcfg.get("enabled", False))
        self._schedule: PerturbationSchedule | None = None
        self._rng: random.Random | None = None

        if not self._enabled:
            return

        schedule = pcfg.get("schedule", []) or []
        seed = int(pcfg.get("seed", 42))
        self._rng = random.Random(seed)
        self._schedule = PerturbationSchedule(schedule, seed)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def apply_at(
        self,
        step: int,
        point: str,
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Apply all perturbations for *(step, point)*.

        Mutates *context* in place.  Returns a list of log record dicts
        (one per applied perturbation).  Returns ``[]`` when disabled.
        """
        if not self._enabled or self._schedule is None:
            return []
        perturbations = self._schedule.perturbations_at(step, point)
        records = []
        for p in perturbations:
            record = p.apply(context, self._rng)
            record["step"] = step
            record["point"] = point
            records.append(record)
        return records


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def validate_perturbation_config(config: dict[str, Any]) -> list[str]:
    """Validate the perturbation configuration.

    Returns a list of error messages (empty = valid).
    """
    errors: list[str] = []
    pcfg = config.get("perturbations", {}) or {}
    enabled = pcfg.get("enabled", False)
    schedule = pcfg.get("schedule", []) or []

    if enabled and not schedule:
        errors.append(
            "perturbations.enabled is true but schedule is empty"
        )
    if not enabled and schedule:
        errors.append(
            "perturbations.enabled is false but schedule is non-empty"
        )
    return errors
