"""A list item's own ``id`` wins over the ``id`` of an object nested in it."""

from __future__ import annotations

import json
from pathlib import Path

from sync.schema import probe_schema


def test_work_topics_keep_the_topic_id_not_the_subfield_id():
    topic = {"id": "https://openalex.org/T13706", "score": 0.5, "subfield": {"id": "https://openalex.org/subfields/1408"}, "field": {"id": "https://openalex.org/fields/14"}}
    schema = probe_schema("works", {"id": "https://openalex.org/W1", "topics": [topic]})
    field = next(f for f in schema.fields if f.rel_name == "work_topics")
    assert field.pattern == "id_ref"
    assert (field.id_path or "id") == "id"


def test_an_item_without_an_id_takes_the_nested_one():
    authorship = {"author_position": "first", "author": {"id": "https://openalex.org/A5"}}
    schema = probe_schema("works", {"id": "https://openalex.org/W1", "authorships": [authorship]})
    field = next(f for f in schema.fields if f.rel_name == "work_authorships")
    assert field.id_path == "author.id"


def test_the_committed_schema_keeps_topic_ids():
    committed = json.loads((Path(__file__).resolve().parents[1] / "openalex.schema.json").read_text())
    assert "subfield.id" not in json.dumps(committed)
