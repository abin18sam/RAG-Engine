import json
import hashlib
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import patch

import numpy as np

from rag_ingestion import (
    Chunk,
    Document,
    IngestionConfig,
    InputManager,
    InputValidator,
    BatchProcessingError,
    BatchProcessor,
    EmbeddingValidationError,
    EmbeddingValidator,
    GeneratedEmbeddingBatch,
    NumpyStore,
    RAGEngine,
    VectorProcessor,
)
from rag_ingestion.chunking import chunk_json_document, chunk_text
from rag_ingestion.cleaning import clean_text, normalized_content
from rag_ingestion.chunk_manager import ChunkManager
from rag_ingestion.chunk_validator import ChunkValidator
from rag_ingestion.embedding_generator import EmbeddingGenerator
from rag_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    PreprocessConfig,
    SentenceTransformerEmbedder,
    TextPreprocessor,
)
from rag_ingestion.tokenizer_engine import TokenizerEngine
from rag_ingestion.loaders import load_document
from rag_ingestion.models import (
    EmbeddingError,
    EmptyDocumentError,
    IndexPersistenceError,
    IngestionError,
)
from rag_ingestion.model_manager import (
    DEFAULT_MODEL_ID,
    EmbeddingModelConfig,
    EmbeddingSettings,
    ModelManager,
)
from rag_ingestion.model_loader import ModelLoader
from rag_ingestion.desktop import process_ingestion_queue
from rag_ingestion.semantic_search import SemanticSearch


class TestEmbedder:
    def __init__(self, dimensions=16):
        self.dimensions = dimensions

    def embed(self, texts):
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                index = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % self.dimensions
                vectors[row, index] += 1
        return vectors


class CountingEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return TestEmbedder(dimensions=16).embed(texts)


class CountingStore(NumpyStore):
    def __init__(self, path=None):
        super().__init__(path)
        self.save_calls = 0

    def save(self):
        self.save_calls += 1
        super().save()


class FakeTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(
        self,
        texts,
        add_special_tokens=True,
        padding=False,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        return_offsets_mapping=False,
    ):
        is_single = isinstance(texts, str)
        values = [texts] if is_single else list(texts)
        rows = []
        masks = []
        token_types = []
        offsets = []
        for text in values:
            matches = list(re.finditer(r"\S+", text))
            ids = [index + 10 for index in range(len(matches))]
            spans = [(match.start(), match.end()) for match in matches]
            if add_special_tokens:
                ids = [101] + ids + [102]
                spans = [(0, 0)] + spans + [(0, 0)]
            rows.append(ids)
            masks.append([1] * len(ids))
            token_types.append([0] * len(ids))
            offsets.append(spans)

        result = {"input_ids": rows[0] if is_single else rows}
        if return_attention_mask:
            result["attention_mask"] = masks[0] if is_single else masks
        if return_token_type_ids:
            result["token_type_ids"] = token_types[0] if is_single else token_types
        if return_offsets_mapping:
            result["offset_mapping"] = offsets[0] if is_single else offsets
        return result


class IngestionTests(unittest.TestCase):
    def test_vector_processor_normalizes_and_standardizes_numeric_vectors(self):
        processor = VectorProcessor(expected_dimensions=2)

        result = processor.process(
            np.asarray([[3.0, 4.0], [-5.0, 0.0]], dtype=np.float64),
            expected_rows=2,
        )

        self.assertEqual(result.shape, (2, 2))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_allclose(result, [[0.6, 0.8], [-1.0, 0.0]])
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1.0, 1.0])

    def test_vector_processor_rejects_invalid_and_zero_vectors(self):
        processor = VectorProcessor(expected_dimensions=2)

        with self.assertRaisesRegex(EmbeddingError, "dimensions"):
            processor.process([[1.0, 2.0, 3.0]])
        with self.assertRaisesRegex(EmbeddingError, "finite"):
            processor.process([[float("nan"), 1.0]])
        with self.assertRaisesRegex(EmbeddingError, "Zero-length"):
            processor.process([[0.0, 0.0]])
        with self.assertRaisesRegex(EmbeddingError, "real numeric"):
            processor.process([["1", "2"]])
        with self.assertRaisesRegex(EmbeddingError, "real numeric"):
            processor.process([[1.0 + 2.0j, 3.0 + 0.0j]])

        preserved = VectorProcessor(
            expected_dimensions=2,
            normalize_embeddings=False,
        ).process([[3.0, 4.0]])
        np.testing.assert_array_equal(preserved, [[3.0, 4.0]])

    def test_embedding_generator_rejects_zero_vectors(self):
        class ZeroEmbedder:
            embedding_dimension = 2

            def embed(self, texts):
                return np.zeros((len(texts), 2), dtype=np.float32)

        with self.assertRaisesRegex(EmbeddingError, "Zero-length"):
            EmbeddingGenerator(ZeroEmbedder()).embed_text("some text")

    def test_embedding_validator_checks_complete_document_mapping_and_model(self):
        document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        ids = [
            "11111111-1111-4111-8111-111111111111",
            "22222222-2222-4222-8222-222222222222",
        ]
        batch = GeneratedEmbeddingBatch(
            input_type="document",
            vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            ids=ids,
            document_ids=[document_id, document_id],
            metadata=[
                {"chunk_id": item_id, "document_id": document_id}
                for item_id in ids
            ],
            model_name="test-model",
            model_revision="revision-1",
        )
        validator = EmbeddingValidator(
            expected_dimensions=2,
            expected_model_name="test-model",
            expected_model_revision="revision-1",
        )

        report = validator.validate(
            batch,
            expected_ids=ids,
            expected_document_ids=[document_id, document_id],
        )

        self.assertEqual(report.status, "validated")
        self.assertTrue(report.dimension_valid)
        self.assertTrue(report.model_valid)
        self.assertTrue(report.batch_valid)
        self.assertTrue(report.mapping_valid)
        self.assertEqual(report.to_dict()["status"], "validated")

    def test_embedding_validator_reports_invalid_values_model_and_mapping(self):
        batch = GeneratedEmbeddingBatch(
            input_type="document",
            vectors=np.asarray([[float("nan"), float("inf")]], dtype=np.float32),
            ids=["actual-id"],
            document_ids=["actual-document"],
            metadata=[{"chunk_id": "different-id", "document_id": "other-document"}],
            model_name="unexpected-model",
            model_revision=None,
        )
        validator = EmbeddingValidator(
            expected_dimensions=3,
            expected_model_name="expected-model",
        )

        report = validator.validate(
            batch,
            expected_ids=["expected-id"],
            expected_document_ids=["expected-document"],
        )

        self.assertEqual(report.status, "invalid")
        self.assertFalse(report.dimension_valid)
        self.assertFalse(report.nan_valid)
        self.assertFalse(report.infinity_valid)
        self.assertFalse(report.model_valid)
        self.assertFalse(report.batch_valid)
        self.assertFalse(report.mapping_valid)
        with self.assertRaises(EmbeddingValidationError) as raised:
            report.raise_for_invalid()
        self.assertIs(raised.exception.report, report)

    def test_embedding_validator_detects_null_and_zero_vector_batches(self):
        validator = EmbeddingValidator(expected_dimensions=2)
        base = {
            "input_type": "document",
            "ids": ["chunk-id"],
            "document_ids": ["document-id"],
            "metadata": [
                {"chunk_id": "chunk-id", "document_id": "document-id"}
            ],
        }
        missing = validator.validate(
            GeneratedEmbeddingBatch(
                vectors=np.asarray([None], dtype=object),
                **base
            )
        )
        zero = validator.validate(
            GeneratedEmbeddingBatch(
                vectors=np.zeros((1, 2), dtype=np.float32),
                **base
            )
        )
        empty = validator.validate(
            GeneratedEmbeddingBatch(
                vectors=np.zeros((0, 2), dtype=np.float32),
                input_type=base["input_type"],
                ids=base["ids"],
                document_ids=base["document_ids"],
                metadata=base["metadata"],
            )
        )

        self.assertFalse(missing.null_valid)
        self.assertFalse(missing.batch_valid)
        self.assertFalse(zero.zero_vector_valid)
        self.assertEqual(zero.status, "invalid")
        self.assertFalse(empty.null_valid)
        self.assertFalse(empty.batch_valid)

    def test_embedding_generator_enforces_embedding_validator(self):
        class FakeEmbedder:
            model_name = "actual-model"
            embedding_dimension = 2

            def embed(self, texts):
                return np.ones((len(texts), 2), dtype=np.float32)

        generator = EmbeddingGenerator(
            FakeEmbedder(),
            embedding_validator=EmbeddingValidator(
                expected_model_name="different-model"
            ),
        )

        with self.assertRaisesRegex(EmbeddingValidationError, "model valid failed"):
            generator.embed_query("test query", query_id="query-1")

    def test_batch_processor_tracks_order_progress_and_document_metadata(self):
        class FakeEmbedder:
            embedding_dimension = 2

            def __init__(self):
                self.calls = []

            def embed(self, texts):
                self.calls.append(list(texts))
                return np.asarray(
                    [[float(index + 1), 0.0] for index, _ in enumerate(texts)],
                    dtype=np.float32,
                )

        embedder = FakeEmbedder()
        processor = BatchProcessor(
            EmbeddingGenerator(embedder),
            batch_size=2,
            max_attempts=1,
            backoff_seconds=0,
        )
        document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        chunks = [
            {
                "id": "11111111-1111-4111-8111-111111111111",
                "document_id": document_id,
                "text": "first chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 0,
            },
            {
                "id": "22222222-2222-4222-8222-222222222222",
                "document_id": document_id,
                "text": "second chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 1,
            },
            {
                "id": "33333333-3333-4333-8333-333333333333",
                "document_id": document_id,
                "text": "third chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 2,
            },
        ]
        progress = []

        result = processor.process_documents(chunks, on_progress=progress.append)

        self.assertEqual(embedder.calls, [
            ["first chunk", "second chunk"],
            ["third chunk"],
        ])
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.vectors.shape, (3, 2))
        self.assertEqual(result.ids, [chunk["id"] for chunk in chunks])
        self.assertEqual(result.document_ids, [document_id] * 3)
        self.assertEqual(result.metadata[2]["position"], 2)
        self.assertEqual(
            [(entry.completed_batches, entry.completed_items) for entry in progress],
            [(1, 2), (2, 3)],
        )
        self.assertEqual(progress[-1].status, "completed")

    def test_batch_processor_retries_and_recovers_only_failed_batches(self):
        class FlakyEmbedder:
            embedding_dimension = 2

            def __init__(self):
                self.fail_on_third = True
                self.calls = []

            def embed(self, texts):
                self.calls.append(list(texts))
                if self.fail_on_third and "third" in texts:
                    raise RuntimeError("temporary model error")
                return np.asarray(
                    [[float(ord(text[0])), 1.0] for text in texts],
                    dtype=np.float32,
                )

        embedder = FlakyEmbedder()
        processor = BatchProcessor(
            EmbeddingGenerator(embedder),
            batch_size=2,
            max_attempts=2,
            backoff_seconds=0,
        )
        texts = ["first", "second", "third", "fourth"]
        initial = processor.process_texts(texts)

        self.assertEqual(initial.status, "partial")
        self.assertEqual(initial.completed_batches, 1)
        self.assertEqual(initial.failed_batches, 1)
        self.assertEqual(initial.failures[0].batch_index, 2)
        self.assertEqual(initial.failures[0].attempts, 2)
        self.assertEqual(initial.completed_items, 2)
        self.assertEqual(len(embedder.calls), 3)
        with self.assertRaises(BatchProcessingError) as raised:
            initial.raise_for_failures()
        self.assertIs(raised.exception.result, initial)
        with self.assertRaisesRegex(ValueError, "content differs"):
            processor.retry_failed(initial, ["first", "second", "changed", "fourth"])

        embedder.fail_on_third = False
        recovered = processor.retry_failed(initial, texts)

        self.assertEqual(len(embedder.calls), 4)
        self.assertEqual(recovered.status, "completed")
        self.assertEqual(recovered.completed_batches, 2)
        self.assertEqual(recovered.failed_batches, 0)
        self.assertEqual(recovered.ids, recovered.input_ids)
        self.assertEqual(
            recovered.vectors[:, 0].tolist(),
            [float(ord(text[0])) for text in texts],
        )

        config = IngestionConfig(
            embedding_batch_size=2,
            max_retries=4,
            backoff_seconds=0,
        )
        configured = BatchProcessor(EmbeddingGenerator(embedder), config=config)
        self.assertEqual(configured.batch_size, 2)
        self.assertEqual(configured.max_attempts, 4)

    def test_batch_processor_recovers_failed_document_batch(self):
        class FlakyDocumentEmbedder:
            embedding_dimension = 2

            def __init__(self):
                self.fail_on_third = True
                self.calls = []

            def embed(self, texts):
                raise AssertionError("document task-specific encoder should be used")

            def embed_documents(self, texts):
                self.calls.append(list(texts))
                if self.fail_on_third and any("third" in text for text in texts):
                    raise RuntimeError("temporary document embedding error")
                return np.asarray(
                    [[float(ord(text[0])), 1.0] for text in texts],
                    dtype=np.float32,
                )

        embedder = FlakyDocumentEmbedder()
        processor = BatchProcessor(
            EmbeddingGenerator(embedder),
            batch_size=2,
            max_attempts=1,
            backoff_seconds=0,
        )
        document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        texts = ["first", "second", "third", "fourth"]
        chunks = [
            {
                "id": str(UUID(int=index + 1)),
                "document_id": document_id,
                "text": text,
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": index,
            }
            for index, text in enumerate(texts)
        ]

        partial = processor.process_documents(chunks)
        self.assertEqual(partial.status, "partial")
        self.assertEqual(partial.ids, [chunk["id"] for chunk in chunks[:2]])
        self.assertEqual(partial.failed_item_ids, [chunk["id"] for chunk in chunks[2:]])

        embedder.fail_on_third = False
        recovered = processor.retry_failed(partial, chunks)

        self.assertEqual(recovered.status, "completed")
        self.assertEqual(recovered.ids, [chunk["id"] for chunk in chunks])
        self.assertEqual(recovered.document_ids, [document_id] * 4)
        self.assertEqual(
            [metadata["source"] for metadata in recovered.metadata],
            ["guide.txt"] * 4,
        )
        self.assertEqual(len(embedder.calls), 3)

    def test_batch_processor_validates_duplicate_ids_before_embedding(self):
        class FakeEmbedder:
            def __init__(self):
                self.calls = 0

            def embed(self, texts):
                self.calls += 1
                return np.ones((len(texts), 2), dtype=np.float32)

        embedder = FakeEmbedder()
        processor = BatchProcessor(
            EmbeddingGenerator(embedder),
            batch_size=1,
            max_attempts=1,
            backoff_seconds=0,
        )
        document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        duplicate = {
            "id": "11111111-1111-4111-8111-111111111111",
            "document_id": document_id,
            "text": "same identifier",
            "metadata": {"source": "guide.txt", "document_id": document_id},
        }

        with self.assertRaisesRegex(ValueError, "duplicate chunk ID"):
            processor.process_documents([duplicate, dict(duplicate)])

        self.assertEqual(embedder.calls, 0)

    def test_embedding_generator_batches_documents_and_preserves_chunk_identity(self):
        class FakeEmbedder:
            model_name = "fake-model"
            revision = "test-revision"
            embedding_dimension = 2

            def __init__(self):
                self.document_batches = []
                self.query_batches = []
                self.generic_batches = []

            def embed(self, texts):
                self.generic_batches.append(list(texts))
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            def embed_documents(self, texts):
                self.document_batches.append(list(texts))
                return np.asarray(
                    [[float(index + 1), 0.0] for index, _ in enumerate(texts)],
                    dtype=np.float32,
                )

            def embed_queries(self, texts):
                self.query_batches.append(list(texts))
                return np.asarray([[0.0, 1.0] for _ in texts], dtype=np.float32)

        embedder = FakeEmbedder()
        generator = EmbeddingGenerator(embedder, batch_size=2)
        document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        chunks = [
            {
                "id": "11111111-1111-4111-8111-111111111111",
                "document_id": document_id,
                "text": "first chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 0,
            },
            {
                "id": "22222222-2222-4222-8222-222222222222",
                "document_id": document_id,
                "text": "second chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 1,
            },
            {
                "id": "33333333-3333-4333-8333-333333333333",
                "document_id": document_id,
                "text": "third chunk",
                "metadata": {"source": "guide.txt", "document_id": document_id},
                "position": 2,
            },
        ]

        result = generator.embed_documents(chunks)

        self.assertEqual(result.input_type, "document")
        self.assertEqual(result.vectors.shape, (3, 2))
        self.assertEqual([len(batch) for batch in embedder.document_batches], [2, 1])
        self.assertEqual(
            result.ids,
            [
                "11111111-1111-4111-8111-111111111111",
                "22222222-2222-4222-8222-222222222222",
                "33333333-3333-4333-8333-333333333333",
            ],
        )
        self.assertEqual(result.document_ids, [document_id] * 3)
        self.assertEqual(result.metadata[1]["position"], 1)
        self.assertEqual(result.model_name, "fake-model")
        self.assertEqual(result.model_revision, "test-revision")

    def test_embedding_generator_preserves_query_id_and_offers_general_text_api(self):
        class FakeEmbedder:
            embedding_dimension = 2

            def __init__(self):
                self.queries = []
                self.generic_batches = []

            def embed(self, texts):
                self.generic_batches.append(list(texts))
                return np.asarray([[1.0, 2.0] for _ in texts], dtype=np.float32)

            def embed_queries(self, texts):
                self.queries.extend(texts)
                return np.asarray([[0.0, 1.0] for _ in texts], dtype=np.float32)

        embedder = FakeEmbedder()
        generator = EmbeddingGenerator(embedder, batch_size=2)
        result = generator.embed_batch(
            "query", "  Where is the project configuration?  ", query_id="query-42"
        )
        vector = generator.embed_text("one text")
        vectors = generator.embed_texts(["first", "second", "third"])

        self.assertEqual(result.ids, ["query-42"])
        self.assertIsNone(result.document_ids[0])
        self.assertEqual(result.metadata[0]["input_type"], "query")
        self.assertEqual(result.metadata[0]["query_id"], "query-42")
        self.assertEqual(embedder.queries, ["Where is the project configuration?"])
        self.assertEqual(result.vectors.shape, (1, 2))
        self.assertEqual(vector.shape, (2,))
        self.assertEqual(vectors.shape, (3, 2))
        self.assertEqual(generator.embed_texts([]).shape, (0, 2))
        self.assertEqual([len(batch) for batch in embedder.generic_batches], [1, 2, 1])

        generated = generator.embed_query("another question")
        self.assertEqual(len(generated.ids), 1)
        self.assertEqual(str(UUID(generated.ids[0])), generated.ids[0])
        with self.assertRaisesRegex(ValueError, "batch_size"):
            EmbeddingGenerator(embedder, batch_size=0)

    def test_embedding_generator_rejects_dimensions_that_change_between_batches(self):
        class ChangingDimensionEmbedder:
            def __init__(self):
                self.calls = 0

            def embed(self, texts):
                self.calls += 1
                dimensions = 2 if self.calls == 1 else 3
                return np.ones((len(texts), dimensions), dtype=np.float32)

        generator = EmbeddingGenerator(
            ChangingDimensionEmbedder(),
            batch_size=1,
        )
        with self.assertRaisesRegex(EmbeddingError, "dimensions changed"):
            generator.embed_texts(["first", "second"])

    def test_sentence_transformer_embedder_uses_task_specific_encoders(self):
        class FakeModel:
            max_seq_length = 384

            def __init__(self):
                self.document_calls = []
                self.query_calls = []

            def encode(self, texts, **_kwargs):
                return np.ones((len(texts), 2), dtype=np.float32)

            def encode_document(self, texts, **_kwargs):
                self.document_calls.extend(texts)
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            def encode_query(self, texts, **_kwargs):
                self.query_calls.extend(texts)
                return np.asarray([[0.0, 1.0] for _ in texts], dtype=np.float32)

        model = FakeModel()
        tokenizer = TokenizerEngine(
            DEFAULT_EMBEDDING_MODEL,
            tokenizer=FakeTokenizer(),
        )
        loader = ModelLoader(
            model_factory=lambda *_args, **_kwargs: model,
            torch_module=types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False)
            ),
        )
        embedder = SentenceTransformerEmbedder(
            tokenizer_engine=tokenizer,
            model_loader=loader,
            expected_dimensions=2,
        )

        document_vectors = embedder.embed_documents(["document text"])
        query_vectors = embedder.embed_queries(["query text"])

        self.assertEqual(document_vectors.shape, (1, 2))
        self.assertEqual(query_vectors.shape, (1, 2))
        self.assertEqual(model.document_calls, ["document text"])
        self.assertEqual(model.query_calls, ["query text"])

    def test_model_loader_resolves_hardware_loads_tokenizer_and_reuses_instance(self):
        class FakeCuda:
            @staticmethod
            def is_available():
                return True

        class FakeTorch:
            cuda = FakeCuda()

        class FakeLoadedModel:
            max_seq_length = 384

            def __init__(self):
                self.selected_device = None
                self.tokenizer = FakeTokenizer()

            def to(self, device):
                self.selected_device = device
                return self

            def get_sentence_embedding_dimension(self):
                return 768

            def encode(self, texts, **kwargs):
                return np.asarray([[1.0] * 768], dtype=np.float32)

        created = []

        def model_factory(model_name, **options):
            created.append((model_name, options))
            return FakeLoadedModel()

        loader = ModelLoader(
            model_factory=model_factory,
            torch_module=FakeTorch(),
        )
        loaded = loader.load(
            DEFAULT_EMBEDDING_MODEL,
            device="auto",
            expected_dimensions=768,
            max_sequence_length=384,
        )
        reused = loader.load(
            DEFAULT_EMBEDDING_MODEL,
            device="auto",
            expected_dimensions=768,
            max_sequence_length=384,
        )

        self.assertIs(loaded.model, reused.model)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0][1]["device"], "cuda")
        self.assertEqual(loaded.status.selected_device, "cuda")
        self.assertTrue(loaded.status.cpu_available)
        self.assertTrue(loaded.status.gpu_available)
        self.assertTrue(loaded.status.ready)
        self.assertEqual(loaded.status.dimensions, 768)
        self.assertIs(loaded.tokenizer, loaded.model.tokenizer)
        self.assertTrue(loader.is_ready(DEFAULT_EMBEDDING_MODEL, device="auto"))
        self.assertEqual(loader.unload(DEFAULT_EMBEDDING_MODEL), 1)
        self.assertFalse(loader.is_ready(DEFAULT_EMBEDDING_MODEL, device="auto"))

    def test_model_loader_handles_cpu_and_loading_failures(self):
        class FakeCpuTorch:
            class cuda:
                @staticmethod
                def is_available():
                    return False

        loader = ModelLoader(
            model_factory=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("weights unavailable")
            ),
            torch_module=FakeCpuTorch(),
        )

        with self.assertRaisesRegex(EmbeddingError, "weights unavailable"):
            loader.load(
                "cpu-model",
                device="cpu",
                associated_tokenizer=FakeTokenizer(),
            )

        status = loader.get_status("cpu-model", device="cpu")
        self.assertFalse(status.ready)
        self.assertEqual(status.state, "failed")
        self.assertFalse(status.gpu_available)
        self.assertEqual(status.selected_device, "cpu")

        with self.assertRaisesRegex(EmbeddingError, "CUDA"):
            loader.load(
                "cuda-model",
                device="cuda",
                associated_tokenizer=FakeTokenizer(),
            )

    def test_model_loader_verifies_dimension_mismatch(self):
        class FakeModel:
            max_seq_length = 384

            def get_sentence_embedding_dimension(self):
                return 384

            def encode(self, texts, **_kwargs):
                return np.ones((len(texts), 384), dtype=np.float32)

        loader = ModelLoader(
            model_factory=lambda *_args, **_kwargs: FakeModel(),
            torch_module=types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: False,
                )
            ),
        )

        with self.assertRaisesRegex(EmbeddingError, "384 dimensions"):
            loader.load(
                "wrong-dimension-model",
                device="cpu",
                expected_dimensions=768,
                associated_tokenizer=FakeTokenizer(),
            )
        status = loader.get_status("wrong-dimension-model", device="cpu")
        self.assertEqual(status.state, "failed")
        self.assertIn("configuration requires 768", status.error)

    def test_model_manager_registers_selects_loads_switches_and_unloads_models(self):
        created = []

        def factory(model_id, config, batch_size):
            model = (model_id, config, batch_size)
            created.append(model)
            return model

        manager = ModelManager(model_factory=factory, batch_size=12)
        manager.register_model(
            "small-model",
            EmbeddingModelConfig(
                model_name="org/small-model",
                dimensions=16,
                max_sequence_length=128,
                version="v1",
            ),
        )

        self.assertIn("small-model", manager.list_models())
        self.assertEqual(
            manager.get_initialization_status("small-model").state,
            "registered",
        )
        self.assertEqual(manager.get_model_version("small-model"), "v1")
        self.assertTrue(
            manager.check_compatibility(
                "small-model",
                required_dimensions=16,
                required_max_sequence_length=100,
            ).compatible
        )
        self.assertFalse(
            manager.check_compatibility(
                "small-model", required_dimensions=768
            ).compatible
        )

        manager.select_model("small-model")
        loaded = manager.request_model_load()
        self.assertEqual(loaded, ("small-model", manager.get_model_config(), 12))
        self.assertEqual(manager.get_initialization_status().state, "loaded")
        self.assertTrue(manager.unload_model())
        self.assertEqual(manager.get_initialization_status().state, "unloaded")
        self.assertFalse(manager.unload_model())

        switched = manager.switch_model(DEFAULT_MODEL_ID)
        self.assertEqual(manager.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(switched[0], DEFAULT_MODEL_ID)
        self.assertEqual(len(created), 2)

    def test_model_manager_reports_failed_and_unavailable_models(self):
        def failed_factory(_model_id, _config, _batch_size):
            raise RuntimeError("load failed")

        manager = ModelManager(model_factory=failed_factory)
        with self.assertLogs("rag_ingestion.model_manager", level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                manager.load_model()
        status = manager.get_initialization_status()
        self.assertEqual(status.state, "failed")
        self.assertIn("load failed", status.error)

        manager.register_model(
            "future-provider",
            EmbeddingModelConfig(provider="openai", model_name="embed-v1"),
        )
        self.assertFalse(manager.is_available("future-provider"))
        compatibility = manager.check_compatibility("future-provider")
        self.assertFalse(compatibility.compatible)
        self.assertIn("not supported", compatibility.reasons[0])
        with patch(
            "rag_ingestion.model_manager.importlib.util.find_spec",
            return_value=object(),
        ):
            self.assertTrue(manager.is_available(DEFAULT_MODEL_ID))

    def test_nested_model_configuration_and_environment_selection(self):
        config = IngestionConfig.from_mapping(
            {
                "embedding": {
                    "active_model": "mpnet",
                    "models": {
                        "mpnet": {
                            "provider": "sentence-transformers",
                            "model_name": DEFAULT_EMBEDDING_MODEL,
                            "dimensions": 768,
                            "max_sequence_length": 384,
                            "device": "auto",
                            "normalize_embeddings": True,
                            "version": "revision-1",
                        },
                        "mpnet-v2": {
                            "provider": "sentence-transformers",
                            "model_name": DEFAULT_EMBEDDING_MODEL,
                            "dimensions": 768,
                            "max_sequence_length": 384,
                            "version": "revision-2",
                        },
                    },
                }
            },
            environ={"RAG_EMBEDDING_ACTIVE_MODEL": "mpnet-v2"},
        )

        self.assertEqual(config.embedding.active_model, "mpnet-v2")
        self.assertEqual(config.embedding.models["mpnet"].version, "revision-1")

        with self.assertRaisesRegex(ValueError, "not registered"):
            EmbeddingSettings(active_model="missing", models={"known": {}})

    def test_engine_loads_and_switches_configured_models(self):
        settings = EmbeddingSettings(
            active_model="first",
            models={
                "first": EmbeddingModelConfig(
                    model_name="first", dimensions=16, version="v1"
                ),
                "second": EmbeddingModelConfig(
                    model_name="second", dimensions=16, version="v2"
                ),
                "incompatible": EmbeddingModelConfig(
                    model_name="incompatible", dimensions=32, version="v1"
                ),
            },
        )
        config = IngestionConfig(embedding=settings)
        model_factory = lambda _manager, model_id, _config, _batch_size: TestEmbedder(
            dimensions=16 if model_id != "incompatible" else 32
        )
        store = NumpyStore()
        with patch.object(ModelManager, "_create_embedder", model_factory):
            engine = RAGEngine.from_config(config, store=store)

        self.assertEqual(engine.model_manager.active_model_id, "first")
        self.assertEqual(engine.embedder.dimensions, 16)
        engine.switch_embedding_model("second")
        self.assertEqual(engine.model_manager.active_model_id, "second")
        self.assertEqual(engine.ingest_text("Existing chunk content"), 1)
        self.assertEqual(engine.store.embedding_model_id, "second")
        self.assertEqual(engine.store.embedding_model_version, "v2")
        with self.assertRaisesRegex(EmbeddingError, "Cannot switch"):
            engine.switch_embedding_model("incompatible")
        self.assertEqual(engine.model_manager.active_model_id, "second")
        with self.assertRaisesRegex(EmbeddingError, "incompatible"):
            engine.model_manager.switch_model("incompatible")
        self.assertEqual(engine.model_manager.active_model_id, "second")

        with patch.object(ModelManager, "_create_embedder", model_factory):
            reopened = RAGEngine.from_config(config, store=engine.store)
        self.assertEqual(reopened.model_manager.active_model_id, "second")

        settings.active_model = "first"
        with patch.object(ModelManager, "_create_embedder", model_factory):
            with self.assertRaisesRegex(EmbeddingError, "does not match"):
                RAGEngine.from_config(config, store=engine.store)

        incompatible_store = NumpyStore()
        incompatible_store.vectors = np.zeros((1, 4), dtype=np.float32)
        incompatible_store.chunks = [Chunk(str(uuid4()), "existing chunk", {})]
        with patch.object(ModelManager, "_create_embedder", model_factory):
            with self.assertRaisesRegex(EmbeddingError, "existing index"):
                RAGEngine.from_config(config, store=incompatible_store)

    def test_tokenizer_counts_tokens_and_batches_padded_ids_and_masks(self):
        tokenizer = TokenizerEngine(
            "test-model",
            max_length=5,
            tokenizer=FakeTokenizer(),
        )

        batch = tokenizer.tokenize(["alpha beta gamma delta", "one"])

        self.assertEqual(batch.original_token_counts, [6, 3])
        self.assertEqual(batch.texts, ["alpha beta gamma ", "delta", "one"])
        self.assertEqual(batch.origin_indices, [0, 0, 1])
        self.assertEqual(batch.token_counts, [5, 3, 3])
        self.assertEqual(batch.input_ids[0], [101, 10, 11, 12, 102])
        self.assertEqual(batch.attention_mask[1], [1, 1, 1, 0, 0])
        self.assertEqual(batch.attention_mask[2], [1, 1, 1, 0, 0])
        self.assertEqual(batch.token_type_ids[2], [0, 0, 0, 0, 0])

    def test_tokenizer_handles_oversized_inputs_explicitly(self):
        texts = ["alpha beta gamma delta"]
        split_engine = TokenizerEngine(
            "test-model",
            max_length=5,
            tokenizer=FakeTokenizer(),
        )
        split_batch = split_engine.tokenize(texts)
        self.assertEqual(split_batch.truncated_inputs, [False])
        self.assertEqual(len(split_batch.texts), 2)

        truncate_engine = TokenizerEngine(
            "test-model",
            max_length=5,
            overflow_strategy="truncate",
            padding="max_length",
            tokenizer=FakeTokenizer(),
        )
        truncated = truncate_engine.tokenize(texts)
        self.assertEqual(truncated.texts, ["alpha beta gamma"])
        self.assertEqual(truncated.truncated_inputs, [True])
        self.assertEqual(len(truncated.input_ids[0]), 5)

        reject_engine = TokenizerEngine(
            "test-model",
            max_length=5,
            overflow_strategy="reject",
            tokenizer=FakeTokenizer(),
        )
        with self.assertRaisesRegex(EmbeddingError, "model limit"):
            reject_engine.tokenize(texts)

    def test_tokenizer_supports_left_and_disabled_padding(self):
        left_tokenizer = FakeTokenizer()
        left_tokenizer.padding_side = "left"
        left_padded = TokenizerEngine(
            "test-model",
            tokenizer=left_tokenizer,
        ).tokenize(["one two", "one"])
        self.assertEqual(left_padded.input_ids[1], [0, 101, 10, 102])
        self.assertEqual(left_padded.attention_mask[1], [0, 1, 1, 1])

        unpadded = TokenizerEngine(
            "test-model",
            padding=False,
            tokenizer=FakeTokenizer(),
        ).tokenize(["one two", "one"])
        self.assertEqual([len(row) for row in unpadded.input_ids], [4, 3])
        self.assertEqual([len(row) for row in unpadded.attention_mask], [4, 3])

    def test_tokenizer_validates_text_and_empty_batches(self):
        tokenizer = TokenizerEngine("test-model", tokenizer=FakeTokenizer())
        self.assertEqual(tokenizer.tokenize([]).input_ids, [])
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            tokenizer.tokenize([" \n "])
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            tokenizer.tokenize(["\ud800"])
        with self.assertRaisesRegex(TypeError, "sequence of strings"):
            tokenizer.tokenize("one string")

    def test_text_preprocessor_normalizes_prose_and_preserves_technical_text(self):
        preprocessor = TextPreprocessor()
        prose = preprocessor.process(
            "Artificial Intelligence\n\n     is a branch of Computer Science.",
            dedupe=False,
        )
        technical = "x < y && y >= 2; f(x) != 0; value *= 3; C++"
        unicode_technical = "Cafe\u0301, x\u00b2 \u2264 y\u00b2; \u2211"
        inline_code = "Keep inline `x  =  2` and `<p>` literally."
        result = preprocessor.process(technical, dedupe=False)
        unicode_result = preprocessor.process(unicode_technical, dedupe=False)
        html = preprocessor.process(
            "<p>Artificial Intelligence &amp; Computer Science</p>"
            "<script>discard_this()</script>",
            dedupe=False,
        )
        code = preprocessor.process(inline_code, dedupe=False)

        self.assertEqual(
            prose.texts,
            ["Artificial Intelligence is a branch of Computer Science."],
        )
        self.assertEqual(result.texts, [technical])
        self.assertEqual(unicode_result.texts, ["Caf\u00e9, x\u00b2 \u2264 y\u00b2; \u2211"])
        self.assertEqual(html.texts, ["Artificial Intelligence & Computer Science"])
        self.assertEqual(code.texts, [inline_code])

    def test_text_preprocessor_preserves_code_fences_and_removes_nulls(self):
        source = "Before\n\n```python\nif x < 3:\n    print(x * 2)\n```\n\nAfter\x00"

        result = TextPreprocessor().process(source, dedupe=False)

        self.assertEqual(
            result.texts,
            ["Before ```python\nif x < 3:\n    print(x * 2)\n``` After"],
        )

    def test_text_preprocessor_checks_encoding_and_empty_input(self):
        preprocessor = TextPreprocessor()

        self.assertEqual(
            preprocessor.process(b"valid UTF-8 \xe2\x9c\x93", dedupe=False).texts,
            ["valid UTF-8 \u2713"],
        )
        self.assertEqual(
            preprocessor.process(b"invalid \xff", dedupe=False).status,
            "invalid_encoding",
        )
        self.assertEqual(
            preprocessor.process("\ud800", dedupe=False).status,
            "invalid_encoding",
        )
        self.assertEqual(preprocessor.process(" \x00 ", dedupe=False).status, "empty")

    def test_embedder_maps_split_text_back_to_one_original_input_vector(self):
        class FakeModel:
            def __init__(self):
                self.encoded_texts = []

            def encode(self, texts, **kwargs):
                self.encoded_texts = list(texts)
                return np.asarray(
                    [[1.0, 0.0], [0.0, 1.0]][:len(texts)],
                    dtype=np.float32,
                )

        model = FakeModel()
        sentence_transformers = types.ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = lambda model_name, device=None: model
        tokenizer_engine = TokenizerEngine(
            DEFAULT_EMBEDDING_MODEL,
            tokenizer=FakeTokenizer(),
        )
        with patch.dict(sys.modules, {"sentence_transformers": sentence_transformers}):
            embedder = SentenceTransformerEmbedder(tokenizer_engine=tokenizer_engine)
        embedder.preprocessor = TextPreprocessor(
            PreprocessConfig(max_chars=20, dedupe=False)
        )
        original_chunk = "First sentence. Second sentence."

        vectors = embedder.embed([original_chunk])

        self.assertEqual(model.encoded_texts, ["First sentence.", "Second sentence."])
        self.assertEqual(vectors.shape, (1, 2))
        self.assertEqual(original_chunk, "First sentence. Second sentence.")

    def test_input_manager_accepts_document_chunks_and_preserves_metadata(self):
        chunks = [
            Chunk(
                "11111111-1111-4111-8111-111111111111",
                "  First chunk\ntext  ",
                {
                    "source": "guide.pdf",
                    "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    "page": 1,
                },
                position=0,
                next_chunk_id="22222222-2222-4222-8222-222222222222",
                section_title="Introduction",
            ),
            Chunk(
                "22222222-2222-4222-8222-222222222222",
                "Second chunk",
                {
                    "source": "guide.pdf",
                    "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    "page": 2,
                },
                position=1,
                previous_chunk_id="11111111-1111-4111-8111-111111111111",
            ),
        ]

        batch = InputManager().prepare_documents(chunks)

        self.assertEqual(batch.input_type, "document")
        self.assertEqual([item.text for item in batch.items], ["First chunk\ntext", "Second chunk"])
        self.assertEqual(batch.items[0].metadata["source"], "guide.pdf")
        self.assertEqual(batch.items[0].metadata["chunk_id"], chunks[0].id)
        self.assertEqual(batch.items[0].metadata["position"], 0)
        self.assertEqual(batch.items[0].metadata["section_title"], "Introduction")
        self.assertEqual(batch.items[1].metadata["page"], 2)

    def test_input_manager_accepts_mapping_and_json_document_chunks(self):
        manager = InputManager()
        mapping = {
            "id": "11111111-1111-4111-8111-111111111111",
            "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "text": "Mapping chunk",
            "metadata": {
                "source": "mapping.txt",
                "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            },
        }
        json_chunk = json.dumps({
            "id": "22222222-2222-4222-8222-222222222222",
            "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
            "text": "JSON chunk",
            "metadata": {
                "source": "json.txt",
                "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
            },
        })

        batch = manager.prepare_documents([mapping, json_chunk])

        self.assertEqual([item.text for item in batch.items], ["Mapping chunk", "JSON chunk"])

    def test_input_manager_normalizes_query_and_rejects_invalid_document_inputs(self):
        manager = InputManager()

        query = manager.prepare_query("  How do I\t reset my password?  ")

        self.assertEqual(query.input_type, "query")
        self.assertEqual(query.items[0].text, "How do I reset my password?")
        self.assertEqual(query.items[0].metadata["input_type"], "query")
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            manager.prepare_query("\n\t")
        with self.assertRaisesRegex(ValueError, "maximum length"):
            InputManager(InputValidator(max_query_chars=8)).prepare_query("long query")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            manager.prepare_query("\ud800")
        with self.assertRaisesRegex(TypeError, "must be a string"):
            manager.prepare_query(123)
        with self.assertRaisesRegex(TypeError, "sequence"):
            manager.prepare_documents(Chunk("id", "text", {"source": "doc"}))
        with self.assertRaisesRegex(ValueError, "mapping metadata"):
            manager.prepare_documents([{"text": "Missing id"}])
        with self.assertRaisesRegex(ValueError, "duplicate chunk ID"):
            manager.prepare_documents([
                {
                    "id": "11111111-1111-4111-8111-111111111111",
                    "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    "text": "First text",
                    "metadata": {
                        "source": "a",
                        "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    },
                },
                {
                    "id": "11111111-1111-4111-8111-111111111111",
                    "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                    "text": "Another text",
                    "metadata": {
                        "source": "b",
                        "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                    },
                },
            ])
        repeated_text = manager.prepare_documents([
            {
                "id": "11111111-1111-4111-8111-111111111111",
                "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "text": "Repeated content",
                "metadata": {
                    "source": "a",
                    "document_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                },
            },
            {
                "id": "22222222-2222-4222-8222-222222222222",
                "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                "text": "Repeated content",
                "metadata": {
                    "source": "b",
                    "document_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                },
            },
        ])
        self.assertEqual(len(repeated_text.items), 2)
    def test_document_exposes_json_output_with_text_and_metadata(self):
        document = Document(
            text="Extracted document text",
            source="guide.pdf",
            metadata={"extension": ".pdf", "page_count": 2},
        )

        payload = json.loads(document.to_json())

        self.assertEqual(payload["text"], "Extracted document text")
        self.assertEqual(payload["source"], "guide.pdf")
        self.assertEqual(payload["metadata"]["page_count"], 2)

    def test_advanced_cleaning_normalizes_unicode_and_invisible_controls(self):
        source = "\ufeff  Ｆｕｌｌ\u00a0width\ttext\u200b\r\nsecond\u2028line\x00\ufffd"

        self.assertEqual(clean_text(source), "Full width text\nsecond\nline")

    def test_advanced_cleaning_preserves_language_joiners_case_and_punctuation(self):
        source = "Keep Case! Don’t remove punctuation. 👩‍💻 فارسی‌زبان"
        cleaned = clean_text(source)

        self.assertEqual(cleaned, source)
        self.assertEqual(normalized_content(cleaned), normalized_content(source))

    def test_advanced_cleaning_limits_blank_lines_and_validates_input(self):
        self.assertEqual(clean_text("  first \t \n\n\n second  "), "first\n\nsecond")
        with self.assertRaises(TypeError):
            clean_text(b"not decoded text")

    def test_ingest_batches_embeddings_and_saves_once(self):
        config = IngestionConfig(
            chunk_size=16,
            chunk_overlap=2,
            embedding_batch_size=2,
            backoff_seconds=0,
        )
        embedder = CountingEmbedder()
        store = CountingStore()
        engine = RAGEngine(embedder, store, config)

        count = engine.ingest_documents(
            [
                Document("one two three four five six", "first"),
                Document("seven eight nine ten eleven twelve", "second"),
            ]
        )

        self.assertGreater(count, 2)
        self.assertTrue(all(len(batch) <= 2 for batch in embedder.calls))
        self.assertEqual(len(embedder.calls), (count + 1) // 2)
        self.assertEqual(store.save_calls, 1)
        self.assertTrue(all(chunk.metadata["position"] == chunk.position for chunk in store.chunks))
        self.assertTrue(all(chunk.id.count("-") == 4 for chunk in store.chunks))

    def test_chunk_manager_adds_ids_metadata_order_and_section_context(self):
        source_text = (
            "# Account access\n\n"
            "Reset the password using the recovery page. Contact support if needed."
        )
        document = Document(source_text, "guide.md", {"extension": ".md"})
        manager = ChunkManager(max_size=36)
        pieces = chunk_text(source_text, size=36, overlap=6)

        chunks = manager.create_chunks(document, pieces)

        self.assertGreater(len(chunks), 1)
        self.assertEqual([chunk.position for chunk in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[0].previous_chunk_id, None)
        self.assertEqual(chunks[-1].next_chunk_id, None)
        self.assertTrue(all(chunk.section_title == "Account access" for chunk in chunks))
        self.assertTrue(all(len(chunk.text) <= 36 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["source"] == "guide.md" for chunk in chunks))
        self.assertTrue(all(chunk.metadata["character_end"] > chunk.metadata["character_start"] for chunk in chunks))
        for index, chunk in enumerate(chunks):
            self.assertRegex(chunk.id, r"^[0-9a-f-]{36}$")
            if index:
                self.assertEqual(chunk.previous_chunk_id, chunks[index - 1].id)
            if index + 1 < len(chunks):
                self.assertEqual(chunk.next_chunk_id, chunks[index + 1].id)
        serialized = json.loads(manager.to_json(chunks))
        self.assertEqual(serialized[0]["id"], chunks[0].id)
        self.assertEqual(serialized[0]["section_title"], "Account access")

    def test_chunk_manager_maps_pdf_pages_and_deduplicates_content(self):
        first_page = "First page contains useful information."
        second_page = "Second page contains different information."
        source_text = first_page + "\n\n" + second_page
        document = Document(
            source_text,
            "guide.pdf",
            {
                "page_spans": [
                    {"page": 1, "start": 0, "end": len(first_page)},
                    {
                        "page": 2,
                        "start": len(first_page) + 2,
                        "end": len(source_text),
                    },
                ]
            },
        )
        manager = ChunkManager(max_size=100)
        seen_content = set()

        chunks = manager.create_chunks(
            document,
            [first_page, second_page, first_page],
            seen_content,
        )

        self.assertEqual(len(chunks), 2)
        self.assertEqual([chunk.metadata["page"] for chunk in chunks], [1, 2])
        self.assertEqual([chunk.position for chunk in chunks], [0, 1])

    def test_chunk_validator_rejects_empty_oversized_invalid_and_bad_metadata(self):
        validator = ChunkValidator()
        def chunk(text, metadata=None):
            chunk_metadata = {
                "source": "doc",
                "chunk": 0,
                "position": 0,
                "character_start": 0,
                "character_end": len(text),
            }
            if metadata is not None:
                chunk_metadata.update(metadata)
            return Chunk(str(uuid4()), text, chunk_metadata)

        with self.assertRaisesRegex(ValueError, "empty or whitespace"):
            validator.validate(chunk(" \n "), max_size=10)
        with self.assertRaisesRegex(ValueError, "configured maximum"):
            validator.validate(chunk("too long"), max_size=3)
        with self.assertRaisesRegex(ValueError, "control characters"):
            validator.validate(chunk("bad\x01text"), max_size=20)
        with self.assertRaisesRegex(ValueError, "meaningful alphanumeric"):
            validator.validate(chunk("!!!"), max_size=20)
        with self.assertRaisesRegex(ValueError, "non-empty source"):
            validator.validate(chunk("valid text", {"source": ""}), max_size=20)

    def test_search_returns_top_k_without_full_sort_path(self):
        store = NumpyStore()
        chunks = [Document("a", str(i)) for i in range(5)]
        from rag_ingestion.models import Chunk

        store.add(
            [Chunk(str(i), doc.text, {"source": doc.source}) for i, doc in enumerate(chunks)],
            np.asarray([[1, 0], [0, 1], [0.8, 0.2], [0.2, 0.8], [-1, 0]], dtype=np.float32),
        )
        hits = store.search(np.asarray([1, 0], dtype=np.float32), 2)
        self.assertEqual([hit.chunk.id for hit in hits], ["0", "2"])

    def test_ingest_paths_supports_csv_and_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "rows.csv"
            csv_path.write_text("name,city\nAda,London\n", encoding="utf-8")
            document = load_document(str(csv_path))
            self.assertIn("Ada | London", document.text)

            empty_path = Path(folder) / "empty.md"
            empty_path.write_text("", encoding="utf-8")
            with self.assertRaises(EmptyDocumentError):
                load_document(str(empty_path))

    def test_docx_html_and_corrupt_pdf_loaders(self):
        try:
            from docx import Document as WordDocument
            import pypdf
            import bs4
        except ImportError:
            self.skipTest("optional document loader dependencies are not installed")
        with tempfile.TemporaryDirectory() as folder:
            docx_path = Path(folder) / "guide.docx"
            word_document = WordDocument()
            word_document.add_paragraph("DOCX loader content")
            word_document.save(str(docx_path))
            self.assertIn("DOCX loader content", load_document(str(docx_path)).text)

            html_path = Path(folder) / "page.html"
            html_path.write_text(
                "<html><script>hidden</script><body><p>Visible content</p></body></html>",
                encoding="utf-8",
            )
            html_text = load_document(str(html_path)).text
            self.assertIn("Visible content", html_text)
            self.assertNotIn("hidden", html_text)

            corrupt_pdf = Path(folder) / "corrupt.pdf"
            corrupt_pdf.write_bytes(b"not a pdf")
            with self.assertRaises(IngestionError):
                load_document(str(corrupt_pdf))

    def test_scanned_pdf_uses_ocr_or_reports_missing_tesseract(self):
        try:
            import fitz
            import pypdf
        except ImportError:
            self.skipTest("optional PDF/OCR dependencies are not installed")
        with tempfile.TemporaryDirectory() as folder:
            source = fitz.open()
            page = source.new_page()
            page.insert_text((72, 72), "OCR sample words")
            second_page = source.new_page()
            second_page.insert_text((72, 72), "Second PDF page attribution content")
            pixmap = source.load_page(0).get_pixmap(dpi=200)
            text_pdf = Path(folder) / "text.pdf"
            source.save(str(text_pdf))
            document = load_document(str(text_pdf))
            self.assertIn("OCR sample", document.text)
            self.assertEqual(
                [span["page"] for span in document.metadata["page_spans"]],
                [1, 2],
            )
            chunks = ChunkManager(max_size=30).create_chunks(
                document,
                chunk_text(document.text, size=30, overlap=5),
            )
            self.assertTrue(any(1 in chunk.metadata.get("pages", []) for chunk in chunks))
            self.assertTrue(any(2 in chunk.metadata.get("pages", []) for chunk in chunks))
            image_pdf = fitz.open()
            image_page = image_pdf.new_page(width=pixmap.width, height=pixmap.height)
            image_page.insert_image(image_page.rect, pixmap=pixmap)
            pdf_path = Path(folder) / "scan.pdf"
            image_pdf.save(str(pdf_path))
            image_pdf.close()
            source.close()

            config = IngestionConfig(ocr_scanned_pdfs=True)
            try:
                document = load_document(str(pdf_path), config)
            except IngestionError as exc:
                self.assertIn("OCR failed", str(exc))
            else:
                self.assertIn("OCR sample", document.text)

    def test_yaml_config_is_overridden_by_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "config.yaml"
            config_path.write_text("chunk_size: 500\nembed_model: hash\n", encoding="utf-8")
            config = IngestionConfig.from_yaml(
                str(config_path),
                environ={"RAG_CHUNK_SIZE": "320", "RAG_INDEX_PATH": "indexes/test.npz"},
            )
            self.assertEqual(config.chunk_size, 320)
            self.assertEqual(config.index_path, Path("indexes/test.npz"))

    def test_chunk_separator_hierarchy_can_be_configured(self):
        config = IngestionConfig.from_mapping(
            {
                "chunk_size": 30,
                "chunk_overlap": 3,
                "chunk_separators": ["\n\n", "\n", ". ", " "],
            }
        )
        chunks = chunk_text(
            "First sentence ends here. Second sentence ends here.",
            size=config.chunk_size,
            overlap=config.chunk_overlap,
            separators=config.chunk_separators,
        )

        self.assertEqual(config.chunk_separators[-1], "")
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= config.chunk_size for chunk in chunks))

    def test_chunk_separators_reject_invalid_empty_separator_position(self):
        with self.assertRaisesRegex(ValueError, "only allowed as the final fallback"):
            IngestionConfig(chunk_separators=["", "\n"])

    def test_embedding_and_llm_failures_retry_with_configured_attempts(self):
        class FlakyEmbedder:
            def __init__(self):
                self.attempts = 0

            def embed(self, texts):
                self.attempts += 1
                if self.attempts < 3:
                    raise RuntimeError("temporary API failure")
                return TestEmbedder(dimensions=8).embed(texts)

        config = IngestionConfig(max_retries=3, backoff_seconds=0)
        embedder = FlakyEmbedder()
        engine = RAGEngine(embedder, NumpyStore(), config)
        engine.ingest_text("retry test text", source="retry")
        self.assertEqual(embedder.attempts, 3)

        llm_attempts = []

        def flaky_llm(messages):
            llm_attempts.append(messages)
            if len(llm_attempts) < 3:
                raise RuntimeError("temporary LLM API failure")
            return "retried successfully"

        result = engine.answer("retry test", flaky_llm)
        self.assertEqual(result["answer"], "retried successfully")
        self.assertEqual(len(llm_attempts), 3)

    def test_from_config_uses_configured_index_and_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "docs"
            data_dir.mkdir()
            (data_dir / "one.md").write_text("configured path text", encoding="utf-8")
            config = IngestionConfig(
                data_dir=data_dir,
                index_path=root / "index.npz",
                backoff_seconds=0,
            )
            engine = RAGEngine.from_config(config, embedder=TestEmbedder())
            self.assertEqual(engine.ingest_directory(), 1)
            self.assertTrue((root / "index.npz").exists())

    def test_default_embedding_model_encodes_normalized_vectors(self):
        class FakeModel:
            def __init__(self, model_name, device=None):
                self.model_name = model_name
                self.encode_options = None

            def encode(self, texts, **kwargs):
                self.encode_options = kwargs
                return np.asarray([[0.6, 0.8] for _ in texts], dtype=np.float32)

        model = FakeModel(DEFAULT_EMBEDDING_MODEL)
        sentence_transformers = types.ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = lambda model_name, device=None: model
        tokenizer_engine = TokenizerEngine(
            DEFAULT_EMBEDDING_MODEL,
            tokenizer=FakeTokenizer(),
        )
        with patch.dict(sys.modules, {"sentence_transformers": sentence_transformers}):
            embedder = SentenceTransformerEmbedder(tokenizer_engine=tokenizer_engine)
            vectors = embedder.embed(["remote work"])

        self.assertEqual(vectors.shape, (1, 2))
        self.assertTrue(model.encode_options["normalize_embeddings"])
        np.testing.assert_allclose(vectors, [[0.6, 0.8]])
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0])

    def test_model_configuration_applies_revision_normalization_and_dimensions(self):
        class FakeModel:
            def __init__(self):
                self.encode_options = None

            def get_sentence_embedding_dimension(self):
                return 2

            def encode(self, texts, **kwargs):
                self.encode_options = kwargs
                if texts == ["embedding model initialization probe"]:
                    return np.asarray([[1.0, 1.0]], dtype=np.float32)
                return np.asarray([[2.0, 0.0], [0.0, 4.0]], dtype=np.float32)

        model = FakeModel()
        constructor_options = {}

        def create_model(model_name, **kwargs):
            constructor_options.update(kwargs)
            return model

        sentence_transformers = types.ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = create_model
        tokenizer = TokenizerEngine(
            DEFAULT_EMBEDDING_MODEL,
            max_length=5,
            tokenizer=FakeTokenizer(),
        )
        with patch.dict(sys.modules, {"sentence_transformers": sentence_transformers}):
            embedder = SentenceTransformerEmbedder(
                tokenizer_engine=tokenizer,
                normalize_embeddings=False,
                expected_dimensions=2,
                revision="revision-1",
            )
        embedder.preprocessor = TextPreprocessor(
            PreprocessConfig(max_chars=20, dedupe=False)
        )

        vectors = embedder.embed(["First sentence. Second sentence."])

        self.assertEqual(
            constructor_options["model_kwargs"]["revision"], "revision-1"
        )
        self.assertEqual(
            constructor_options["tokenizer_kwargs"]["revision"], "revision-1"
        )
        self.assertFalse(model.encode_options["normalize_embeddings"])
        np.testing.assert_allclose(vectors, [[1.0, 2.0]])

    def test_desktop_worker_continues_after_a_file_fails(self):
        class FakeEngine:
            def ingest_paths(self, paths):
                if paths[0] == "bad.txt":
                    raise ValueError("invalid test document")
                return 3

        events = []
        process_ingestion_queue(["good.txt", "bad.txt", "also-good.txt"], FakeEngine, events.append)

        results = [event for event in events if event["type"] in ("file_done", "file_error")]
        self.assertEqual([event["type"] for event in results], ["file_done", "file_error", "file_done"])
        self.assertEqual(events[-1], {"type": "complete", "added_chunks": 6, "failed_files": 1})

    def test_semantic_search_can_match_paraphrased_wording(self):
        class ConceptEmbedder:
            def embed(self, texts):
                vectors = []
                for text in texts:
                    normalized = text.lower()
                    if "remote work" in normalized or "work from home" in normalized:
                        vectors.append([1.0, 0.0])
                    else:
                        vectors.append([0.0, 1.0])
                return np.asarray(vectors, dtype=np.float32)

        search = SemanticSearch(
            embedder=ConceptEmbedder(),
            config=IngestionConfig(chunk_size=100, chunk_overlap=10, backoff_seconds=0),
            store=NumpyStore(),
        )
        search.add_text("This role allows remote work.", source="policy")

        hits = search.search("Can I work from home?", k=1)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.metadata["source"], "policy")

    def test_atomic_save_preserves_previous_index_if_write_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.npz"
            store = NumpyStore(str(path))
            from rag_ingestion.models import Chunk

            store.add_and_save(
                [Chunk("old", "kept", {})],
                np.asarray([[1, 0]], dtype=np.float32),
                embedding_model_id="old-model",
            )
            original_bytes = path.read_bytes()

            import rag_ingestion.store as store_module

            original_save = store_module.np.savez_compressed
            store_module.np.savez_compressed = lambda *args, **kwargs: (_ for _ in ()).throw(
                OSError("simulated write failure")
            )
            try:
                with self.assertRaises(IndexPersistenceError):
                    store.add_and_save(
                        [Chunk("new", "not persisted", {})],
                        np.asarray([[0, 1]], dtype=np.float32),
                        embedding_model_id="new-model",
                    )
            finally:
                store_module.np.savez_compressed = original_save
            self.assertEqual(path.read_bytes(), original_bytes)
            restored_store = NumpyStore(str(path))
            self.assertEqual([chunk.id for chunk in restored_store.chunks], ["old"])
            self.assertEqual(restored_store.embedding_model_id, "old-model")
            self.assertEqual([chunk.id for chunk in store.chunks], ["old"])
            self.assertEqual(store.embedding_model_id, "old-model")

    def test_store_persists_chunk_order_and_context_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.npz"
            store = NumpyStore(str(path))
            chunk = Chunk(
                "chunk-id",
                "indexed text",
                {"source": "guide.md"},
                position=2,
                previous_chunk_id="previous-id",
                next_chunk_id="next-id",
                section_title="Getting started",
            )
            store.add_and_save(
                [chunk],
                np.asarray([[1, 0]], dtype=np.float32),
                embedding_model_id="test-model",
                embedding_model_version="revision-1",
            )

            restored_store = NumpyStore(str(path))
            restored = restored_store.chunks[0]

            self.assertEqual(restored.position, 2)
            self.assertEqual(restored.previous_chunk_id, "previous-id")
            self.assertEqual(restored.next_chunk_id, "next-id")
            self.assertEqual(restored.section_title, "Getting started")
            self.assertEqual(restored_store.embedding_model_id, "test-model")
            self.assertEqual(
                restored_store.embedding_model_version, "revision-1"
            )

            legacy_path = Path(folder) / "legacy.npz"
            np.savez_compressed(
                legacy_path,
                vectors=np.zeros((0, 0), dtype=np.float32),
                metadata=np.asarray("[]"),
            )
            legacy_store = NumpyStore(str(legacy_path))
            self.assertIsNone(legacy_store.embedding_model_id)
            self.assertIsNone(legacy_store.embedding_model_version)

    def test_chunker_never_exceeds_size(self):
        chunks = chunk_text("abcdefghijklmno\n\nshort", size=8, overlap=2)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 8 for chunk in chunks))

    def test_recursive_splitter_applies_overlap_on_character_fallback(self):
        chunks = chunk_text(
            "abcdefghijklmnopqrstuvwxyz0123456789",
            size=16,
            overlap=5,
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0][-5:], chunks[1][:5])

    def test_recursive_splitter_chunks_json_text_not_json_envelope(self):
        document = Document(
            text="First paragraph with several words.\n\nSecond paragraph with several words.",
            source="guide.md",
            metadata={"extension": ".md"},
        )

        chunks = chunk_json_document(document.to_json(), size=24, overlap=4)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 24 for chunk in chunks))
        combined = " ".join(chunks)
        self.assertIn("First paragraph", combined)
        self.assertIn("Second paragraph", combined)
        self.assertNotIn('"metadata"', combined)
        self.assertNotIn("guide.md", combined)

    def test_json_splitter_rejects_invalid_document_payload(self):
        with self.assertRaisesRegex(ValueError, "valid JSON"):
            chunk_json_document("{not json}", size=20, overlap=2)
        with self.assertRaisesRegex(ValueError, "string `text` field"):
            chunk_json_document('{"source": "doc"}', size=20, overlap=2)


if __name__ == "__main__":
    unittest.main()
