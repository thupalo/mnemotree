"""Learned sparse (SPLADE-style) postings: an inverted index in plain SQLite.

A chunk's sparse vector is stored as one row per active vocabulary term,
``(namespace, term, chunk_rowid, weight)``, keyed so that a query reads only the
postings of its own terms in its own namespace. Scoring is the exact dot product
of query and document weights, as the encoders are trained for; nothing is
normalized and there is no approximate pruning.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

from ..errors import ProviderError

# Term IDs are vocabulary indexes; this bound only keeps them inside SQLite's integer.
MAX_TERM_ID = 2**31 - 1

# WITHOUT ROWID clusters the postings by (namespace, term), so a query term is one
# contiguous range. The second index serves the delete trigger.
SPARSE_TABLE = (
    (
        "CREATE TABLE IF NOT EXISTS evidence_sparse("
        "namespace TEXT NOT NULL, term INTEGER NOT NULL, chunk_rowid INTEGER NOT NULL, "
        "weight REAL NOT NULL, PRIMARY KEY(namespace, term, chunk_rowid)) WITHOUT ROWID"
    ),
    "CREATE INDEX IF NOT EXISTS evidence_sparse_chunk ON evidence_sparse(chunk_rowid)",
    (
        "CREATE TRIGGER IF NOT EXISTS evidence_sparse_delete AFTER DELETE ON evidence_chunks "
        "BEGIN DELETE FROM evidence_sparse WHERE chunk_rowid=old.rowid; END"
    ),
)


def postings(weights: Mapping[int, float]) -> list[tuple[int, float]]:
    """Validated ``(term, weight)`` pairs in term order; zero weights are dropped.

    Raises ProviderError for a term or weight a SPLADE encoder cannot produce, so a
    broken provider never writes an index that silently mis-scores.
    """
    pairs = []
    for term, weight in weights.items():
        if isinstance(term, bool) or not isinstance(term, int) or not 0 <= term <= MAX_TERM_ID:
            raise ProviderError(f"sparse term IDs must be integers in [0, {MAX_TERM_ID}]")
        value = float(weight)
        if not math.isfinite(value) or value < 0:
            raise ProviderError("sparse weights must be finite and non-negative")
        if value > 0:
            pairs.append((term, value))
    return sorted(pairs)


def query_json(weights: Mapping[int, float]) -> str | None:
    """The query's postings as a JSON array for ``json_each``; None when it has none."""
    pairs = postings(weights)
    return json.dumps(pairs) if pairs else None


# The query terms drive the join, each reading its own posting range by primary key.
# ``{rows}`` is the store's eligibility condition on ``p.chunk_rowid``.
SEARCH = """
SELECT c.*, s.score FROM (
    SELECT p.chunk_rowid, SUM(p.weight * json_extract(q.value, '$[1]')) AS score
    FROM json_each(?) q
    JOIN evidence_sparse p
      ON p.namespace = ? AND p.term = json_extract(q.value, '$[0]'){rows}
    GROUP BY p.chunk_rowid
) s
JOIN evidence_chunks c ON c.rowid = s.chunk_rowid
ORDER BY s.score DESC, c.id
LIMIT ?
"""
