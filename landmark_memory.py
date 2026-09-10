# -*- coding: ascii -*-

import json
import re
from typing import Any

# asymmetric relations rendered under both endpoints via their inverse
_INVERSE_RELATIONS = {
    "above": "below",
    "below": "above",
    "inside": "contains",
    "contains": "inside",
    "on": "under",
    "under": "on",
}

# only viewpoint-independent relations are recorded: left_of/right_of/
# in_front_of/behind flip as the robot moves around a landmark pair, so
# they are rejected here and left to the live monitor reports instead
ALLOWED_RELATIONS = {
    "above",
    "below",
    "on",
    "under",
    "inside",
    "contains",
    "next_to",
    "part_of",
}

# axis groups: a new relation for a pair replaces any older relation of
# the same group for that pair (prevents on/under-style contradictions)
_RELATION_GROUPS = {
    "above": "vertical",
    "below": "vertical",
    "on": "support",
    "under": "support",
    "inside": "containment",
    "contains": "containment",
    "next_to": "adjacency",
    "part_of": "composition",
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

    def _add_landmark(
        self,
        landmark_id: str,
        description: str,
        camera: str | None,
        step: int,
    ) -> None:
        self.landmarks[landmark_id] = {
            "description": description,
            "first_seen_step": step,
            "last_seen_step": step,
            "seen_by": camera,
            "sightings": 1,
        }

    def _record_sighting(
        self, landmark_id: str, camera: str | None, step: int
    ) -> None:
        landmark = self.landmarks[landmark_id]
        landmark["last_seen_step"] = step
        landmark["sightings"] += 1
        if camera:
            landmark["seen_by"] = camera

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
                camera = str(entry.get("camera", "")) or None
                if landmark_id in self.landmarks:
                    self._record_sighting(landmark_id, camera, step)
                else:
                    description = str(entry.get("description", "")) or landmark_id
                    self._add_landmark(landmark_id, description, camera, step)

        entries = delta.get("new_relations")
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                a = _slugify(entry.get("a", ""))
                b = _slugify(entry.get("b", ""))
                rel = _slugify(entry.get("rel", ""))
                if (
                    rel not in ALLOWED_RELATIONS
                    or a == b
                    or a not in self.landmarks
                    or b not in self.landmarks
                ):
                    continue
                # replace any relation of the same axis group for this pair
                # (in either direction) so a newer observation wins instead
                # of contradicting the old one
                group = _RELATION_GROUPS[rel]
                self.relations = [
                    r
                    for r in self.relations
                    if not (
                        {r["a"], r["b"]} == {a, b}
                        and _RELATION_GROUPS.get(r["rel"]) == group
                    )
                ]
                self.relations.append(
                    {"a": a, "rel": rel, "b": b, "basis_step": step}
                )

    def render(self, current_step: int) -> str:
        # the controller-facing memory block: joins pre-resolved, ages
        # pre-computed, so the controller never does bookkeeping
        if not self.landmarks:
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
        return "\n".join(lines)

    def summary(self) -> str:
        # compact registry listing for the curator's update prompt; includes
        # each landmark's neighbour relations so the curator can tell a
        # known landmark from a new similar-looking object by its context
        if not self.landmarks:
            return "No known landmarks yet."
        lines = []
        for landmark_id, landmark in self.landmarks.items():
            rels = self._relations_for(landmark_id)[:4]
            rel_str = f"; {', '.join(rels)}" if rels else ""
            lines.append(
                f"- {landmark_id}: {landmark['description']}"
                f" (last seen step {landmark['last_seen_step']}{rel_str})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "landmarks": self.landmarks,
            "relations": self.relations,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LandmarkMemory":
        rv = cls()
        if isinstance(data, dict):
            if isinstance(data.get("landmarks"), dict):
                rv.landmarks = data["landmarks"]
            if isinstance(data.get("relations"), list):
                # drop any viewpoint-dependent relations recorded by
                # older versions (left_of/right_of/in_front_of/behind)
                rv.relations = [
                    r
                    for r in data["relations"]
                    if isinstance(r, dict)
                    and r.get("rel") in ALLOWED_RELATIONS
                ]
        return rv
