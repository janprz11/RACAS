# -*- coding: ascii -*-
"""Tests for landmark_memory.py -- parsing, merging, and rendering."""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from landmark_memory import (
    ALLOWED_RELATIONS,
    LandmarkMemory,
    parse_delta_json,
)


class TestParseDeltaJson:

    def test_plain_json(self):
        text = '{"new_landmarks": []}'
        result = parse_delta_json(text)
        assert result == {"new_landmarks": []}

    def test_fenced_json(self):
        text = '```json\n{"new_landmarks": []}\n```'
        result = parse_delta_json(text)
        assert result == {"new_landmarks": []}

    def test_prose_around_json(self):
        text = 'Here is the update:\n{"sightings": []} and more text'
        result = parse_delta_json(text)
        assert result == {"sightings": []}

    def test_invalid_json(self):
        assert parse_delta_json("no json here") is None

    def test_array_returns_none(self):
        assert parse_delta_json("[1, 2, 3]") is None


class TestLandmarkMemory:

    def _make_memory_with_landmark(self):
        mem = LandmarkMemory()
        delta = {
            "new_landmarks": [
                {"id": "box", "description": "red box", "camera": "cam1"}
            ]
        }
        mem.apply_delta(delta, step=0)
        return mem

    def test_add_landmark(self):
        mem = self._make_memory_with_landmark()
        assert "box" in mem.landmarks
        assert mem.landmarks["box"]["description"] == "red box"
        assert mem.landmarks["box"]["sightings"] == 1

    def test_sighting_increments(self):
        mem = self._make_memory_with_landmark()
        mem.apply_delta({"sightings": [{"id": "box", "camera": "cam2"}]}, step=1)
        assert mem.landmarks["box"]["sightings"] == 2
        assert mem.landmarks["box"]["seen_by"] == "cam2"

    def test_relation_rejected_if_viewpoint_dependent(self):
        mem = self._make_memory_with_landmark()
        mem.apply_delta(
            {"new_landmarks": [{"id": "cone", "description": "cone"}]}, step=0
        )
        mem.apply_delta(
            {"new_relations": [{"a": "box", "rel": "left_of", "b": "cone"}]},
            step=0,
        )
        assert len(mem.relations) == 0

    def test_allowed_relation_recorded(self):
        mem = self._make_memory_with_landmark()
        mem.apply_delta(
            {"new_landmarks": [{"id": "cone", "description": "cone"}]}, step=0
        )
        mem.apply_delta(
            {"new_relations": [{"a": "box", "rel": "above", "b": "cone"}]},
            step=0,
        )
        assert len(mem.relations) == 1
        assert mem.relations[0]["rel"] == "above"

    def test_relation_group_replacement(self):
        mem = self._make_memory_with_landmark()
        mem.apply_delta(
            {"new_landmarks": [{"id": "cone", "description": "cone"}]}, step=0
        )
        mem.apply_delta(
            {"new_relations": [{"a": "box", "rel": "above", "b": "cone"}]},
            step=0,
        )
        # same group (vertical): below should replace above
        mem.apply_delta(
            {"new_relations": [{"a": "box", "rel": "below", "b": "cone"}]},
            step=1,
        )
        assert len(mem.relations) == 1
        assert mem.relations[0]["rel"] == "below"

    def test_render_tiers(self):
        mem = self._make_memory_with_landmark()
        # step 0: box is "IN VIEW" at step 0
        rendered = mem.render(current_step=0)
        assert "IN VIEW" in rendered

        # step 5: box is "STALE"
        rendered = mem.render(current_step=5)
        assert "STALE" in rendered

    def test_from_dict_drops_viewpoint_relations(self):
        data = {
            "landmarks": {"a": {"description": "a", "first_seen_step": 0,
                                "last_seen_step": 0, "seen_by": None,
                                "sightings": 1}},
            "relations": [
                {"a": "a", "rel": "left_of", "b": "b"},
                {"a": "a", "rel": "above", "b": "b"},
            ],
        }
        mem = LandmarkMemory.from_dict(data)
        assert len(mem.relations) == 1
        assert mem.relations[0]["rel"] == "above"

    def test_to_dict_roundtrip(self):
        mem = self._make_memory_with_landmark()
        data = mem.to_dict()
        mem2 = LandmarkMemory.from_dict(data)
        assert mem2.landmarks == mem.landmarks
