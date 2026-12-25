"""Type-tagged OpenAlex entity identifiers.

OpenAlex numeric suffixes are unique only within one entity type, so a graph that unions several types must key nodes by type and number. A tag is ``(numeric_id << TYPE_BITS) | type_code``: sorting tags orders by number first, so where no two types share a number the dense node indices match an untagged build. Numbers are not bounded by 2**33 (the placeholder author A9999999999 exists).

CSR builds store the two halves side by side: ``<stem>.id_map.npy`` holds the numbers and ``<stem>.node_types.npy`` the type codes.
"""

from __future__ import annotations

from typing import Final

TYPE_BITS: Final = 3
TYPE_CODES: Final[dict[str, int]] = {"source": 0, "work": 1, "author": 2, "concept": 3, "topic": 4, "funder": 5, "institution": 6, "publisher": 7}
ROLE_PREFIX_TYPES: Final[dict[str, str]] = {"I": "institution", "F": "funder", "P": "publisher"}

# (type, number, tag): shared with other implementations of the same scheme.
TEST_VECTORS: Final[tuple[tuple[str, int, int], ...]] = (
    ("work", 1, 9),
    ("topic", 1, 12),
    ("publisher", 1, 15),
    ("work", 10102, 80817),
    ("topic", 10102, 80820),
    ("author", 9_999_999_999, 79_999_999_994),
)

# relationship type -> (source entity type, target entity type); None means the row's role_prefix types the target.
RELATIONSHIP_ENTITY_TYPES: Final[dict[str, tuple[str, str | None]]] = {
    "work_referenced_works": ("work", "work"),
    "work_authorships": ("work", "author"),
    "work_topics": ("work", "topic"),
    "work_concepts": ("work", "concept"),
    "work_related": ("work", "work"),
    "work_funders": ("work", "funder"),
    "institution_repositories": ("institution", "source"),
    "institution_roles": ("institution", None),
    "publisher_lineage": ("publisher", "publisher"),
    "publisher_roles": ("publisher", None),
    "funder_roles": ("funder", None),
}


def tag(entity_type: str, numeric_id: int) -> int:
    """Tag one numeric ID. Raises KeyError for an unknown type, ValueError for a negative number."""
    if numeric_id < 0:
        raise ValueError(f"negative {entity_type} ID: {numeric_id}")
    return (numeric_id << TYPE_BITS) | TYPE_CODES[entity_type]


def tagged_sql(column: str, entity_type: str | None) -> str:
    """SQL expression for the tag of ``column``. With no entity type, the row's ``role_prefix`` supplies it; an unknown prefix fails the query."""
    number = f'(CAST("{column}" AS UBIGINT) << {TYPE_BITS})'
    if entity_type is not None:
        return f"CAST({number} | {TYPE_CODES[entity_type]} AS UBIGINT)"
    cases = " ".join(f"WHEN '{prefix}' THEN {TYPE_CODES[name]}" for prefix, name in ROLE_PREFIX_TYPES.items())
    return f"CAST({number} | CASE role_prefix {cases} ELSE error('unknown role_prefix') END AS UBIGINT)"
