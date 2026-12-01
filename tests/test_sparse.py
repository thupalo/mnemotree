"""The learned sparse (SPLADE-style) channel: storage, fusion, lifecycle and provider."""

import os
import sys
import types
import zlib

import pytest

from mnemotree import (
    ConfigurationError,
    EmbeddingSpec,
    EvidenceEngine,
    Memory,
    Message,
    ProviderError,
    SearchOptions,
    SparseSpec,
)
from mnemotree.config import Config
from mnemotree.storage.sparse import postings, query_json

# Expansion terms a SPLADE model would add: each word also activates its concept.
CONCEPTS = {"orchids": "flower", "flowers": "flower", "dog": "pet", "pets": "pet"}


def term(word: str) -> int:
    return zlib.crc32(word.encode()) % 50000


class ToySparse:
    """Deterministic term weights with concept expansion; plumbing, not quality."""

    spec = SparseSpec(provider="test", model="toy-splade", revision="1")

    def __init__(self, spec: SparseSpec | None = None):
        if spec is not None:
            self.spec = spec
        self.document_calls = 0
        self.output = None

    @staticmethod
    def weights(text: str) -> dict[int, float]:
        result: dict[int, float] = {}
        for word in text.lower().replace("?", "").split():
            result[term(word)] = result.get(term(word), 0.0) + 1.0
            if word in CONCEPTS:
                result[term("#" + CONCEPTS[word])] = 2.0
        return result

    async def encode_documents(self, texts):
        self.document_calls += 1
        if self.output is not None:
            return self.output
        return [self.weights(text) for text in texts]

    async def encode_query(self, text):
        return self.weights(text)


class ToyEmbedder:
    spec = EmbeddingSpec(provider="test", model="toy", revision="1", dimensions=2)

    async def embed_documents(self, texts):
        return [[1.0, 0.0] if "dog" in text else [0.0, 1.0] for text in texts]

    async def embed_query(self, text):
        return (await self.embed_documents([text]))[0]


async def add(engine, text, *, namespace="alice", request="r1", session="s1", id=None):
    return await engine.add(
        namespace, [Message(content=text, id=id)], request_id=request, session_id=session
    )


def posting_count(engine, namespace="alice"):
    return engine.store.db.execute(
        "SELECT count(*) FROM evidence_sparse WHERE namespace=?", (namespace,)
    ).fetchone()[0]


async def test_sparse_channel_finds_what_bm25_misses(tmp_path):
    with EvidenceEngine(tmp_path / "m.db", sparse_encoder=ToySparse()) as engine:
        await add(engine, "I grow orchids on my balcony", id="orchids")
        await add(engine, "My dog likes long walks", request="r2", id="dog")
        assert engine.default_options().mode == "lexical"

        result = await engine.search("alice", "which flowers")
        assert [item.source_id for item in result.evidence] == ["orchids"]
        assert set(result.evidence[0].channels) == {"sparse"}
        assert result.trace.channel_counts == {"lexical": 0, "sparse": 1}

        # The query shares no word with the message: BM25 alone finds nothing.
        lexical = await engine.search(
            "alice", "which flowers", options=SearchOptions(mode="lexical", sparse=False)
        )
        assert not lexical.evidence and "sparse" not in lexical.trace.channel_counts


async def test_sparse_scores_are_exact_dot_products(tmp_path):
    with EvidenceEngine(tmp_path / "m.db", sparse_encoder=ToySparse()) as engine:
        await add(engine, "dog dog walks", id="a")
        await add(engine, "dog", request="r2", id="b")
        found = engine.store.sparse("alice", {term("dog"): 0.5, term("walks"): 2.0}, 10)
        assert [(chunk.source_id, score) for chunk, score in found] == [("a", 3.0), ("b", 0.5)]
        assert engine.store.sparse("alice", {term("absent"): 1.0}, 10) == []
        assert engine.store.sparse("alice", {}, 10) == []


async def test_hybrid_fuses_lexical_dense_and_sparse(tmp_path):
    options = SearchOptions(mode="hybrid", sparse_weight=2.0)
    with EvidenceEngine(
        tmp_path / "m.db", embedder=ToyEmbedder(), sparse_encoder=ToySparse()
    ) as engine:
        await add(engine, "My dog likes long walks", id="dog")
        result = await engine.search("alice", "dog", options=options)
        channels = result.evidence[0].channels
        assert set(channels) == {"lexical", "dense", "sparse"}
        assert result.evidence[0].score == pytest.approx(1 / 61 + 1 / 61 + 2 / 61)


async def test_postings_follow_forget_namespaces_and_exclusions(tmp_path):
    with EvidenceEngine(tmp_path / "m.db", sparse_encoder=ToySparse()) as engine:
        await add(engine, "I grow orchids", id="orchids")
        await add(engine, "I grow orchids", namespace="bob", id="orchids")
        await add(engine, "orchids again", request="r2", session="s2", id="later")
        assert posting_count(engine) > 0

        excluded = await engine.search("alice", "flowers", exclude_session="s1")
        assert [item.source_id for item in excluded.evidence] == ["later"]

        assert engine.forget("alice", "orchids") and engine.forget("alice", "later")
        assert posting_count(engine) == 0
        assert not (await engine.search("alice", "flowers")).evidence
        assert [item.source_id for item in (await engine.search("bob", "flowers")).evidence] == [
            "orchids"
        ]


async def test_database_keeps_its_sparse_spec(tmp_path):
    path = tmp_path / "m.db"
    with EvidenceEngine(path, sparse_encoder=ToySparse()) as engine:
        await add(engine, "I grow orchids", id="orchids")

    other = ToySparse(SparseSpec(provider="test", model="toy-splade", revision="2"))
    with pytest.raises(ConfigurationError, match="sparse encoder signature mismatch"):
        EvidenceEngine(path, sparse_encoder=other)

    # Without its encoder the database still reads lexically, but rejects writes.
    with EvidenceEngine(path) as engine:
        assert [i.source_id for i in (await engine.search("alice", "orchids")).evidence] == [
            "orchids"
        ]
        with pytest.raises(ConfigurationError, match="sparse database"):
            await add(engine, "more", request="r2")
        with pytest.raises(ConfigurationError, match="sparse retrieval requires"):
            await engine.search(
                "alice", "orchids", options=SearchOptions(mode="lexical", sparse=True)
            )

    lexical = tmp_path / "lexical.db"
    with EvidenceEngine(lexical) as engine:
        await add(engine, "I grow orchids")
    with pytest.raises(ConfigurationError, match="sparse rebuild"):
        EvidenceEngine(lexical, sparse_encoder=ToySparse())


async def test_explicit_sparse_request_never_falls_back(tmp_path):
    with EvidenceEngine(tmp_path / "m.db", embedder=ToyEmbedder()) as engine:
        await add(engine, "My dog")
        with pytest.raises(ConfigurationError, match="sparse retrieval requires"):
            await engine.search("alice", "dog", options=SearchOptions(mode="lexical", sparse=True))
    with EvidenceEngine(
        tmp_path / "both.db", embedder=ToyEmbedder(), sparse_encoder=ToySparse()
    ) as engine:
        await add(engine, "My dog")
        with pytest.raises(ConfigurationError, match="lexical or hybrid"):
            await engine.search("alice", "dog", options=SearchOptions(mode="dense", sparse=True))
        dense = await engine.search("alice", "dog", options=SearchOptions(mode="dense"))
        assert set(dense.trace.channel_counts) == {"dense"}


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ([{1: -1.0}], "non-negative"),
        ([{1: float("nan")}], "finite"),
        ([{-1: 1.0}], "term IDs"),
        ([{True: 1.0}], "term IDs"),
        ([], "every chunk requires a sparse vector"),
    ],
)
async def test_invalid_encoder_output_stores_nothing(tmp_path, output, message):
    encoder = ToySparse()
    encoder.output = output
    with EvidenceEngine(tmp_path / "m.db", sparse_encoder=encoder) as engine:
        with pytest.raises(ProviderError, match=message):
            await add(engine, "I grow orchids")
        assert engine.store.stats("alice")["sources"] == 0
        assert posting_count(engine) == 0


def test_postings_drop_zeros_and_sort():
    assert postings({5: 1.0, 2: 0.0, 3: 2}) == [(3, 2.0), (5, 1.0)]
    assert query_json({4: 0.0}) is None
    assert query_json({4: 0.5}) == "[[4, 0.5]]"


async def test_memory_passes_the_encoder(tmp_path):
    with Memory(tmp_path / "m.db", namespace="alice", sparse_encoder=ToySparse()) as memory:
        await memory.remember("I grow orchids on my balcony", role="user")
        recall = await memory.recall("flowers")
        assert [item.content for item in recall.items] == ["I grow orchids on my balcony"]


class FakeSparseTensor:
    """The slice of torch's sparse COO API the provider reads."""

    def __init__(self, rows):
        self.rows = rows

    def coalesce(self):
        return self

    def cpu(self):
        return self

    def indices(self):
        pairs = [(r, t) for r, row in enumerate(self.rows) for t in row]
        return FakeList([[r for r, _ in pairs], [t for _, t in pairs]])

    def values(self):
        return FakeList([w for row in self.rows for w in row.values()])


class FakeList(list):
    def tolist(self):
        return list(self)


@pytest.fixture
def fake_sparse_encoder(monkeypatch):
    loads = []

    class SparseEncoder:
        def __init__(self, name, *, revision=None, device=None):
            loads.append((name, revision, device))
            self.name = name

        def get_embedding_dimension(self):
            return 7 if self.name == "other-vocab" else 50001

        def encode_document(self, texts, *, batch_size, convert_to_sparse_tensor):
            assert convert_to_sparse_tensor
            return FakeSparseTensor([{len(text): 1.5, 3: 0.0} for text in texts])

        def encode_query(self, texts, *, convert_to_sparse_tensor):
            return FakeSparseTensor([{42 if self.name == "static" else 1: 2.0} for _ in texts])

    module = types.ModuleType("sentence_transformers")
    module.SparseEncoder = SparseEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return loads


async def test_config_builds_the_sentence_transformers_encoder(tmp_path, fake_sparse_encoder):
    config = Config.model_validate(
        {
            "sparse": {
                "kind": "sentence-transformers",
                "model": "speakleash/Bielik-SPLADE-82M-v1.0",
                "revision": "abc",
                "query_model": "static",
                "query_revision": "def",
                "device": "cpu",
            }
        }
    )
    with config.open(tmp_path / "m.db") as engine:
        encoder = engine.sparse_encoder
        assert fake_sparse_encoder == [
            ("speakleash/Bielik-SPLADE-82M-v1.0", "abc", "cpu"),
            ("static", "def", "cpu"),
        ]
        assert encoder.spec.revision == "abc|query=static@def|vocabulary=50001"
        assert await encoder.encode_documents(["abcd", "ab"]) == [{4: 1.5}, {2: 1.5}]
        assert await encoder.encode_documents([]) == []
        assert await encoder.encode_query("q") == {42: 2.0}
        assert engine.store.sparse_spec == encoder.spec


def test_provider_rejects_mismatched_query_vocabulary(fake_sparse_encoder):
    from mnemotree.providers.sparse import SentenceTransformerSparseEncoder

    with pytest.raises(ValueError, match="vocabulary"):
        SentenceTransformerSparseEncoder(
            "m", revision="1", query_model="other-vocab", query_revision="2"
        )
    with pytest.raises(ValueError, match="go together"):
        Config.model_validate(
            {
                "sparse": {
                    "kind": "sentence-transformers",
                    "model": "m",
                    "revision": "1",
                    "query_model": "q",
                }
            }
        )


@pytest.mark.skipif(
    os.environ.get("MNEMOTREE_TEST_SPLADE") != "1",
    reason="set MNEMOTREE_TEST_SPLADE=1 to download and run Bielik-SPLADE",
)
@pytest.mark.filterwarnings("ignore")
async def test_bielik_splade_end_to_end(tmp_path):
    from mnemotree.providers.sparse import SentenceTransformerSparseEncoder

    encoder = SentenceTransformerSparseEncoder(
        "speakleash/Bielik-SPLADE-82M-v1.0",
        revision="0010e96c9809f54c5d5288aed5030c96aa64fc8c",
        device="cpu",
    )
    with Memory(tmp_path / "m.db", namespace="alice", sparse_encoder=encoder) as memory:
        for text in (
            "Na balkonie hoduję storczyki, podlewam je raz w tygodniu.",
            "Mój pies ma na imię Burek i lubi długie spacery po lesie.",
            "Przeprowadziłem się do Warszawy zeszłej wiosny.",
        ):
            await memory.remember(text, role="user")
        flowers = await memory.recall("jakie kwiaty uprawiam", limit=1)
        assert "storczyki" in flowers.items[0].content
        pet = await memory.recall("zwierzę domowe", limit=1)
        assert "Burek" in pet.items[0].content


async def test_service_refuses_a_sparse_database_without_its_encoder(tmp_path):
    from mnemotree.service.app import check_servable

    path = tmp_path / "m.db"
    lexical = SearchOptions(mode="lexical")
    with EvidenceEngine(path, sparse_encoder=ToySparse()) as engine:
        check_servable(engine, lexical.model_copy(update={"sparse": True}))
    with EvidenceEngine(path) as engine, pytest.raises(ValueError, match="sparse database"):
        check_servable(engine, lexical)
    with (
        EvidenceEngine(tmp_path / "plain.db") as engine,
        pytest.raises(ValueError, match="sparse search requires"),
    ):
        check_servable(engine, lexical.model_copy(update={"sparse": True}))
