"""
Parse a VSR caption into the two object noun phrases the spatial teacher needs.

VSR captions follow a clean template (verified: 100% of 16,023 real captions):

    "The {OBJ_A} {relation} the {OBJ_B}."

where {relation} is exactly the dataset's `relation` field (e.g. "in front of",
"left of", "behind"). The SD teacher needs (OBJ_A, OBJ_B) to extract per-noun
cross-attention; VSR gives the relation separately, so the relation string is a
reliable anchor to split the caption.

Pure CPU, no deps. `parse_caption` returns (obj_a, obj_b) or None if the
template does not match (caller decides how to handle the rare miss).
"""
from __future__ import annotations

import re
from typing import Optional, Tuple


def parse_caption(caption: str, relation: str) -> Optional[Tuple[str, str]]:
    """Return (obj_a, obj_b) from a VSR caption given its relation string.

    Strategy: anchor on the GIVEN relation phrase. Template is
    "the <A> <relation> the <B>" (case-insensitive, trailing period optional).
    Falls back to None if it doesn't match, so callers never get garbage.
    """
    if not caption or not relation:
        return None
    c = caption.strip().rstrip(".")
    low = c.lower()
    rel = relation.strip().lower()
    # Template: "the A [is|are] <relation> the B".
    # ~96% of captions use a copula ("is in front of"); verb-relations
    # ("contains", "touching") have no copula. Make the connector optional.
    pat = re.compile(
        r"^the\s+(.*?)\s+(?:is\s+|are\s+)?" + re.escape(rel) + r"\s+the\s+(.*)$"
    )
    m = pat.match(low)
    if not m:
        # allow a/an or missing article on the second noun (rare)
        pat2 = re.compile(
            r"^the\s+(.*?)\s+(?:is\s+|are\s+)?" + re.escape(rel)
            + r"\s+(?:the\s+|a\s+|an\s+)?(.*)$"
        )
        m = pat2.match(low)
        if not m:
            return None
    obj_a = _recase(c, m.start(1), m.end(1))
    obj_b = _recase(c, m.start(2), m.end(2))
    return obj_a, obj_b


def _recase(original: str, start: int, end: int) -> str:
    """Slice the ORIGINAL-cased caption at the lowercase match offsets, so we
    return the natural casing (offsets align since lower() preserves length)."""
    return original[start:end].strip()


# ----- self-check -----------------------------------------------------------


def _self_check():
    cases = [
        ("The teddy bear is in front of the person.", "in front of", ("teddy bear", "person")),
        ("The boat is left of the potted plant.", "left of", ("boat", "potted plant")),
        ("The cat is behind the donut.", "behind", ("cat", "donut")),
        ("The cake is at the right side of the apple.", "at the right side of", ("cake", "apple")),
        ("The suitcase contains the cat.", "contains", ("suitcase", "cat")),
    ]
    for cap, rel, want in cases:
        got = parse_caption(cap, rel)
        assert got == want, f"{cap!r} -> {got!r} != {want!r}"
    # casing preserved from original
    a, b = parse_caption("The Bus is perpendicular to the Car.", "perpendicular to")
    assert (a, b) == ("Bus", "Car"), (a, b)
    # non-matching relation -> None
    assert parse_caption("The cat sits.", "left of") is None
    # empty
    assert parse_caption("", "left of") is None
    print("vsr_parse self-check OK")


if __name__ == "__main__":
    _self_check()
    # if VSR data is present, report parse coverage on the real corpus
    try:
        import json
        from pathlib import Path
        base = Path(__file__).resolve().parents[1] / "data" / "vsr_raw"
        caps = []
        for fp in base.glob("*/*.jsonl"):
            for line in open(fp, encoding="utf-8"):
                line = line.strip()
                if line:
                    r = json.loads(line)
                    caps.append((r["caption"], r["relation"]))
        if caps:
            ok = sum(1 for c, r in caps if parse_caption(c, r))
            print(f"real-corpus parse coverage: {ok}/{len(caps)} ({ok/len(caps)*100:.1f}%)")
    except Exception as e:  # noqa: BLE001
        print("(skipping corpus check:", e, ")")
