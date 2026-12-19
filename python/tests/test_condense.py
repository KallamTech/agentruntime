"""Condensing large tool results (SPEC §8): the shared vectors, and what condensing keeps."""

import json
from pathlib import Path

import pytest

from agentruntime.condense import NOTABLE, condense

VECTORS = json.loads(
    (Path(__file__).parents[2] / "conformance" / "condense" / "vectors.json").read_text()
)["cases"]


@pytest.mark.parametrize("case", VECTORS, ids=[c["name"] for c in VECTORS])
def test_vectors(case):
    assert condense(case["text"], "r1", case["wrapped"]) == case["expect"]


def test_condensed_json_is_still_json_and_keeps_the_notable_item():
    rows = [{"id": i, "status": "paid"} for i in range(40)]
    rows[25]["status"] = "failed: card declined"
    out = condense(json.dumps({"rows": rows}), "r9", False)
    assert out is not None
    head, _, body = out.partition("\n")
    assert head == (
        '[Condensed: long lists and repeated lines shortened. The whole result: recall_result(ref="r9").]'
    )
    kept = json.loads(body)["rows"]
    assert [r if isinstance(r, str) else r["id"] for r in kept] == [
        *range(10),
        "[… 15 items left out]",
        25,
        "[… 11 items left out]",
        37,
        38,
        39,
    ]


def test_notable_is_ascii_only():
    assert NOTABLE.search("Timed Out")
    assert not NOTABLE.search("tracebacK")
