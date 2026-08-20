# -*- coding: ascii -*-

import json
import re
from typing import Any

# asymmetric relations rendered under both endpoints via their inverse
_INVERSE_RELATIONS = {
    "left_of": "right_of",
    "right_of": "left_of",
    "above": "below",
    "below": "above",
    "in_front_of": "behind",
    "behind": "in_front_of",
    "inside": "contains",
    "contains": "inside",
    "on": "under",
    "under": "on",
}

# steps within which a landmark still counts as recently seen
RECENT_WINDOW = 3

# cap on one-line stale entries in the rendered memory block
MAX_STALE_LINES = 15


def _slugify(raw: Any) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(raw).lower()).strip("_")
    return slug


def parse_delta_json(text: str) -> dict | None:
    # tolerate ```json fences and stray prose around the JSON object
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class LandmarkMemory:
    # code-owned registry of landmarks and inter-landmark relations; the
    # curator LLM only supplies deltas, and the controller only ever sees
    # the render() output

    def __init__(self) -> None:
        self.landmarks: dict[str, dict[str, Any]] = dict()
        self.relations: list[dict[str, Any]] = list()
        self.notes = ""

    @staticmethod
    def _egocentric(entry: dict, step: int) -> dict | None:
        ego = entry.get("egocentric")
        if not isinstance(ego, dict):
            return None
        return {
            "bearing": str(ego.get("bearing", "unknown")),
            "distance": str(ego.get("distance", "unknown")),
            "at_step": step,
        }

    def _add_landmark(
        self,
        landmark_id: str,
        description: str,
        camera: str | None,
        ego: dict | None,
        step: int,
    ) -> None:
        self.landmarks[landmark_id] = {
            "description": description,
            "first_seen_step": step,
            "last_seen_step": step,
            "seen_by": camera,
            "sightings": 1,
            "last_egocentric": ego,
        }

    def _record_sighting(
        self, landmark_id: str, camera: str | None, ego: dict | None, step: int
    ) -> None:
        landmark = self.landmarks[landmark_id]
        landmark["last_seen_step"] = step
        landmark["sightings"] += 1
        if camera:
            landmark["seen_by"] = camera
        if ego is not None:
            landmark["last_egocentric"] = ego

    def _relations_for(self, landmark_id: str) -> list[str]:
        lines = []
        for relation in self.relations:
            if relation["a"] == landmark_id:
                lines.append(
                    f"{relation['rel'].replace('_', ' ')} {relation['b']}"
                )
            elif relation["b"] == landmark_id:
                rel = _INVERSE_RELATIONS.get(relation["rel"], relation["rel"])
                lines.append(f"{rel.replace('_', ' ')} {relation['a']}")
        return lines

    def _render_entry(self, landmark_id: str, landmark: dict, when: str) -> str:
        header = f"- {landmark_id} ({landmark['description']}) - {when}"
        if landmark.get("seen_by"):
            header += f", {landmark['seen_by']}"
        detail = []
        ego = landmark.get("last_egocentric")
        if ego:
            detail.append(
                f"was {ego['bearing']}, {ego['distance']} at step {ego['at_step']}"
            )
        rels = self._relations_for(landmark_id)
        if rels:
            detail.append("; ".join(rels))
        if detail:
            return header + "\n  " + ". ".join(detail) + "."
        return header

    def apply_delta(self, delta: dict, step: int) -> None:
        # merge a curator delta; malformed entries are skipped, never raised
        if not isinstance(delta, dict):
            return

        for key in ("new_landmarks", "sightings"):
            entries = delta.get(key)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                landmark_id = _slugify(entry.get("id", ""))
                if not landmark_id:
                    continue
                ego = self._egocentric(entry, step)
                camera = str(entry.get("camera", "")) or None
                if landmark_id in self.landmarks:
                    self._record_sighting(landmark_id, camera, ego, step)
                else:
                    description = str(entry.get("description", "")) or landmark_id
                    self._add_landmark(landmark_id, description, camera, ego, step)

        existing = {(r["a"], r["rel"], r["b"]) for r in self.relations}
        entries = delta.get("new_relations")
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                a = _slugify(entry.get("a", ""))
                b = _slugify(entry.get("b", ""))
                rel = _slugify(entry.get("rel", ""))
                if (
                    not rel
                    or a == b
                    or a not in self.landmarks
                    or b not in self.landmarks
                ):
                    continue
                inverse = _INVERSE_RELATIONS.get(rel, "")
                if (a, rel, b) in existing or (b, inverse, a) in existing:
                    continue
                existing.add((a, rel, b))
                self.relations.append(
                    {"a": a, "rel": rel, "b": b, "basis_step": step}
                )

        notes = delta.get("notes")
        if isinstance(notes, str) and notes.strip():
            self.notes = notes.strip()

    def render(self, current_step: int) -> str:
        # the controller-facing memory block: joins pre-resolved, ages
        # pre-computed, so the controller never does bookkeeping
        if not self.landmarks and not self.notes:
            return "No landmarks recorded yet."

        in_view, recent, stale = [], [], []
        for landmark_id, landmark in self.landmarks.items():
            age = current_step - landmark["last_seen_step"]
            if age <= 0:
                in_view.append((landmark_id, landmark, age))
            elif age <= RECENT_WINDOW:
                recent.append((landmark_id, landmark, age))
            else:
                stale.append((landmark_id, landmark, age))
        recent.sort(key=lambda item: item[2])
        stale.sort(key=lambda item: item[2])

        lines = []
        if self.landmarks:
            lines.append("Known landmarks:")
        for landmark_id, landmark, _ in in_view:
            lines.append(self._render_entry(landmark_id, landmark, "IN VIEW"))
        for landmark_id, landmark, age in recent:
            plural = "s" if age != 1 else ""
            lines.append(
                self._render_entry(
                    landmark_id, landmark, f"last seen {age} step{plural} ago"
                )
            )
        for landmark_id, landmark, age in stale[:MAX_STALE_LINES]:
            rels = "; ".join(self._relations_for(landmark_id))
            rel_str = f" Relations: {rels}." if rels else ""
            lines.append(
                f"- {landmark_id} ({landmark['description']}) - STALE, last seen"
                f" {age} steps ago; position relative to robot uncertain"
                f" (robot has moved since).{rel_str}"
            )
        if len(stale) > MAX_STALE_LINES:
            lines.append(
                f"- ... and {len(stale) - MAX_STALE_LINES} more stale"
                " landmarks omitted."
            )
        if self.notes:
            if lines:
                lines.append("")
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)

    def summary(self) -> str:
        # compact registry listing for the curator's update prompt
        if not self.landmarks:
            return "No known landmarks yet."
        return "\n".join(
            f"- {landmark_id}: {landmark['description']}"
            f" (last seen step {landmark['last_seen_step']})"
            for landmark_id, landmark in self.landmarks.items()
        )

    def to_dict(self) -> dict:
        return {
            "landmarks": self.landmarks,
            "relations": self.relations,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LandmarkMemory":
        rv = cls()
        if isinstance(data, dict):
            if isinstance(data.get("landmarks"), dict):
                rv.landmarks = data["landmarks"]
            if isinstance(data.get("relations"), list):
                rv.relations = data["relations"]
            if isinstance(data.get("notes"), str):
                rv.notes = data["notes"]
        return rv
