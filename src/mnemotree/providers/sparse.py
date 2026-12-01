"""Optional learned sparse (SPLADE-style) encoders, run locally."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ..core.models import SparseSpec


def _vocabulary(model: Any) -> int:
    # sentence-transformers renamed the dimension getter; accept either.
    getter = getattr(model, "get_embedding_dimension", None)
    if getter is None:
        getter = model.get_sentence_embedding_dimension
    return int(getter())


def _rows(tensor: Any, count: int) -> list[dict[int, float]]:
    """A (texts x vocabulary) sparse tensor as one ``{term: weight}`` per text."""
    rows: list[dict[int, float]] = [{} for _ in range(count)]
    if count == 0:
        return rows
    coalesced = tensor.coalesce().cpu()
    positions = coalesced.indices().tolist()
    for row, term, weight in zip(
        positions[0], positions[1], coalesced.values().tolist(), strict=True
    ):
        if weight > 0:
            rows[row][int(term)] = float(weight)
    return rows


class SentenceTransformerSparseEncoder:
    """A sentence-transformers ``SparseEncoder`` such as Bielik-SPLADE for Polish.

    Documents and queries go through the model's own document and query encoding,
    so asymmetric models (and their prompts) behave as their authors trained them.
    ``query_model`` encodes queries with a second model over the same vocabulary,
    such as ``speakleash/Bielik-SPLADE-static-v1.0``, an inference-free lookup table.
    Inputs longer than the model's ``max_seq_length`` are truncated by the model;
    keep ``chunk_size`` (characters) well within it.
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str,
        query_model: str | None = None,
        query_revision: str | None = None,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if (query_model is None) != (query_revision is None):
            raise ValueError("query_model and query_revision go together")
        from sentence_transformers import SparseEncoder

        self.batch_size = batch_size
        self.model = SparseEncoder(model, revision=revision, device=device)
        self.query_model = (
            SparseEncoder(query_model, revision=query_revision, device=device)
            if query_model is not None
            else self.model
        )
        vocabulary = _vocabulary(self.model)
        if _vocabulary(self.query_model) != vocabulary:
            raise ValueError("the query model must share the document model's vocabulary")
        query = f"{query_model}@{query_revision}" if query_model is not None else "same"
        self.spec = SparseSpec(
            provider="sentence-transformers",
            model=model,
            revision=f"{revision}|query={query}|vocabulary={vocabulary}",
        )

    def _documents(self, texts: Sequence[str]) -> list[dict[int, float]]:
        if not texts:
            return []
        tensor = self.model.encode_document(
            list(texts), batch_size=self.batch_size, convert_to_sparse_tensor=True
        )
        return _rows(tensor, len(texts))

    def _query(self, text: str) -> dict[int, float]:
        tensor = self.query_model.encode_query([text], convert_to_sparse_tensor=True)
        return _rows(tensor, 1)[0]

    async def encode_documents(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return await asyncio.to_thread(self._documents, texts)

    async def encode_query(self, text: str) -> dict[int, float]:
        return await asyncio.to_thread(self._query, text)
