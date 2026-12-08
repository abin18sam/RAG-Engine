# RAG Engine

A configurable Python project for preparing local documents for retrieval-
augmented generation (RAG). It includes document ingestion, chunk embeddings,
vector search, and an optional LLM answer step. The embedding model and LLM are
separate: `all-mpnet-base-v2` turns text into vectors; it does not generate
answers.

## End-to-end workflow

```text
TXT / Markdown / PDF / DOCX / HTML / CSV
    -> extract text (optional OCR for scanned PDFs)
    -> clean and deduplicate documents
    -> serialize document content as JSON in memory
    -> recursively split text into overlapping chunks
    -> identify, validate, and enrich chunks with source/page/context metadata
    -> batch-embed chunks with Sentence Transformers
    -> persist vectors and chunk metadata in a NumPy index
    -> embed a query and retrieve the closest chunks
    -> optionally send retrieved context to an LLM for an answer
```

Ingestion, retrieval, and answer generation are separate steps. You can use
retrieval without an LLM, provide your own embedder, or configure an
OpenAI-compatible LLM for grounded answers.

## Architecture diagram

![RAG system architecture](docs/images/rag-system-architecture.png)

In the diagram, “LLM Embedder” refers to the sentence embedding model
(`all-mpnet-base-v2`), not a generative LLM. The configured LLM is a separate,
optional step used to generate answers from retrieved context.

## Project structure

| Path | Purpose |
| --- | --- |
| `rag_ingestion/loaders.py` | Extract text and metadata from supported file types |
| `rag_ingestion/cleaning.py` | Normalize Unicode, controls, and whitespace |
| `rag_ingestion/chunking.py` | Recursive, configurable text splitting |
| `rag_ingestion/input_manager.py` | Core input normalization for document chunks and user queries |
| `rag_ingestion/chunk_manager.py` | Validate, identify, enrich, and serialize split chunks |
| `rag_ingestion/input_manager.py` | Normalize document chunks and user queries for embedding |
| `rag_ingestion/input_validator.py` | Validate text encoding, IDs, metadata, chunk requests, and query limits (8,192 characters by default) |
| `rag_ingestion/chunk_schema.py` | Pydantic schema for structured chunks |
| `rag_ingestion/chunk_identifier.py` | Stable UUID generation for chunks |
| `rag_ingestion/chunk_validator.py` | Size, content, metadata, and duplicate checks |
| `rag_ingestion/metadata_manager.py` | Preserve source, position, offsets, and PDF page metadata |
| `rag_ingestion/context_manager.py` | Preserve chunk order, neighbors, and Markdown headings |
| `rag_ingestion/embeddings.py` | Sentence Transformer vectors and input preprocessing |
| `rag_ingestion/embedding_generator.py` | Generate batched document/query vectors while preserving chunk, document, and query IDs |
| `rag_ingestion/vector_processor.py` | Standardize vector dtype and layout; validate dimensions, finite values, and zero vectors |
| `rag_ingestion/embedding_validator.py` | Validate embedding dimensions, values, model identity, batch completeness, and input mapping |
| `rag_ingestion/batch_processor.py` | Track batch progress, retry failed batches, and recover partial results |
| `rag_ingestion/model_manager.py` | Register, configure, load, select, switch, and unload embedding models |
| `rag_ingestion/model_loader.py` | Initialize pretrained models, associated tokenizers, devices, dimensions, and readiness once |
| `rag_ingestion/tokenizer_engine.py` | Model-compatible token IDs, attention masks, batching, padding, and token-limit handling |
| `rag_ingestion/store.py` | Persistent NumPy vector index, model identity, and similarity search |
| `rag_ingestion/engine.py` | Orchestrate ingestion, retrieval, and optional answers |
| `rag_ingestion/semantic_search.py` | Search facade accepting a caller-provided embedder |
| `rag_ingestion/llm.py` | Optional OpenAI-compatible chat adapter |
| `rag_ingestion/desktop.py` | Tkinter uploader for ingesting files |
| `rag_ingestion/config.example.yaml` | Example configuration |
| `tests/test_ingestion.py` | Automated tests for the ingestion and retrieval workflow |

This repository contains the application code and tests, not your input
documents, generated vector index, API credentials, or downloaded model files.
The chunk manager emits JSON-ready records immediately before embedding; it
does not add a separate chunk database or vector database.
Call `ChunkManager.to_json(chunks)` to serialize validated chunk records,
including their UUID, source/page metadata, sequence, and context links, as a
JSON array.

Document text is split with LangChain's `RecursiveCharacterTextSplitter`.
It reads the `text` field from the document JSON representation and prefers
paragraph, line, sentence, then word boundaries before falling back to
characters. Chunk size and overlap are measured in characters. The splitter
settings are configurable through `chunk_size`, `chunk_overlap`, and
`chunk_separators` in YAML or `IngestionConfig`; the empty separator must be
last so oversized unbroken text can still be split.

## Install

```powershell
python -m pip install -e .
```

If installing dependencies manually, install the splitter with:

```powershell
python -m pip install -U langchain-text-splitters
```

Install loaders as needed:

```powershell
python -m pip install -e ".[documents]"
python -m pip install -e ".[ocr]"
python -m pip install -e ".[openai]"
```

OCR needs the Tesseract executable installed separately and available on `PATH`.
If scanned-PDF OCR is enabled but dependencies or Tesseract are unavailable, the
loader raises a clear error rather than silently indexing an empty file.

## Configure

Start with `rag_ingestion/config.example.yaml`, then load settings:

```python
from rag_ingestion import IngestionConfig

config = IngestionConfig.from_yaml("rag_ingestion/config.example.yaml")
```

Environment variables prefixed with `RAG_` override YAML values, for example
`RAG_CHUNK_SIZE=600`, `RAG_INDEX_PATH=storage/index.npz`, or
`RAG_OCR_SCANNED_PDFS=true`. Select a registered embedding model with
`RAG_EMBEDDING_ACTIVE_MODEL=all-mpnet-base-v2`. API credentials are read from
the environment variable named by `api_key_env` (default: `OPENAI_API_KEY`).
The example configuration registers `sentence-transformers/all-mpnet-base-v2`
as `all-mpnet-base-v2`, including its dimensions, sequence limit, device,
normalization behavior, and optional Hugging Face revision (`version`). A null
version uses the provider's default revision; pin a commit or tag when
reproducible embeddings are required.
Install the optional model dependency with `python -m pip install -e ".[semantic]"`.
The model downloads on first use.

The legacy top-level `embed_model` string is still accepted when no nested
`embedding` section is configured. The model manager currently loads
Sentence Transformers models; other providers can be registered in the
configuration but report unavailable until a provider loader is implemented.

## Use

### Desktop file uploader

Launch the native desktop interface from the project folder:

```powershell
python -m rag_ingestion.desktop
```

Or, after installing the package, use `rag-ingestion-desktop`. The app uses
`rag_ingestion/config.example.yaml` when it is present in the current project
folder; choose another YAML file with **Choose config…**. Select one or more
supported files, then click **Start ingestion**. Files are processed one at a
time on a background worker; the window stays responsive and displays each
file's status and indexed chunk count. A failed file is reported while the app
continues with the rest of the queue.

The desktop app initializes the configured embedding model in its background
worker. The first run may take longer while the model is downloaded.

The interface supports large files by avoiding loading the entire selected-file
queue at once. Each document's loader and chunker still hold that single
document's extracted text in memory.

### Python API

```python
from rag_ingestion import RAGEngine
from rag_ingestion.config import IngestionConfig
from rag_ingestion.engine import configure_logging

config = IngestionConfig.from_yaml("rag_ingestion/config.example.yaml")
configure_logging(config.log_level)
engine = RAGEngine.from_config(config)

count = engine.ingest_directory()
print("Added {} chunks".format(count))
print(engine.context("How do I reset my password?"))
```

`ingest_directory()` reads from the configured `data_dir`; pass a directory to
override it. `RAGEngine.from_config()` loads the configured Sentence Transformer
through the model manager and opens the configured index path. Model
availability reports whether the provider and its Python dependency are
available without downloading model weights; loading status captures actual
initialization success or failure. Pass `embedder=...` to use your own
implementation of the `Embedder` protocol. `openai_compatible_llm(config)`
creates an OpenAI-compatible chat callable; `RAGEngine.answer(query, llm)`
retries failed model requests using the configured bounded exponential backoff.
The `ModelLoader` resolves `auto` devices to an available CUDA GPU, Apple MPS,
or CPU. It initializes the selected pretrained model and associated tokenizer,
moves the model to the selected device, verifies its embedding dimensions and
sequence configuration, and caches the ready instance for reuse. Loading
failures are returned as explicit embedding errors with failed readiness
status instead of silently falling back.
When the engine uses its configured model manager, inspect model status with
`engine.model_manager.get_initialization_status()` and switch with
`engine.switch_embedding_model("another-model-id")`. Switching against a
non-empty index is rejected unless the indexed model ID and revision match;
different models or revisions need a newly embedded index, even if their
vector dimensions happen to match. NumPy indexes persist this model identity
so incompatible configurations are detected on startup. Existing indexes
created before model identity was recorded must be re-embedded into a new index.

## Embeddings and semantic search

`rag_ingestion/embeddings.py` converts text to normalized dense vectors using
`all-mpnet-base-v2` by default. `rag_ingestion/semantic_search.py` is separate
and provides a semantic-search facade using that embedder:

```python
from rag_ingestion.semantic_search import SemanticSearch

search = SemanticSearch(embedder=engine.embedder, config=config)
search.add_text("This role allows remote work.", source="policy")
hits = search.search("Can I work from home?", k=3)
```

For explicit Step 7 generation, reuse the engine's active embedder and its
already-loaded model:

```python
from rag_ingestion import EmbeddingGenerator

generator = EmbeddingGenerator(engine.embedder, batch_size=32)
document_vectors = generator.embed_documents(chunks)
print(document_vectors.vectors.shape)
print(document_vectors.ids)          # chunk IDs, in input order
print(document_vectors.document_ids) # source document IDs

query_vectors = generator.embed_query(
    "How do I reset my password?",
    query_id="request-123",
)
print(query_vectors.vectors.shape)   # (1, 768) for all-mpnet-base-v2
print(query_vectors.ids)             # ["request-123"]
```

`EmbeddingGenerator` also offers `embed_text()` and `embed_texts()` for
unstructured single or multiple texts. Document and query generation use
Sentence Transformers' `encode_document()` and `encode_query()` when available,
falling back to `encode()` for older versions and compatible models. The
generator validates vector shapes and dimensions, batches inputs, and returns
the vectors together with their IDs and metadata.

`VectorProcessor` provides the Step 9 output boundary: it converts real numeric
vectors to contiguous `float32`, verifies row and dimension counts, rejects
non-finite and zero-length vectors, and L2-normalizes by default. The Sentence
Transformer path retains its existing `normalize_embeddings` configuration and
runs its final vectors through the same integrity checks. `EmbeddingGenerator`
also validates provider output without changing a provider's normalization
policy; pass a processor explicitly when arbitrary embedder output should be
normalized:

```python
from rag_ingestion import EmbeddingGenerator, VectorProcessor

generator = EmbeddingGenerator(
    engine.embedder,
    vector_processor=VectorProcessor(expected_dimensions=768),
)
result = generator.embed_documents(chunks)
print(result.vectors.dtype, result.vectors.shape)
```

For Step 10, each document or query batch returned by `EmbeddingGenerator` is
also checked for valid dimensions and values, model identity, batch completeness,
and vector-to-input mapping. Invalid batches raise `EmbeddingValidationError`
with a report containing each check's result. To inspect a report explicitly:

```python
from rag_ingestion import EmbeddingValidator

report = EmbeddingValidator(
    expected_dimensions=768,
    expected_model_name=document_vectors.model_name,
).validate(
    document_vectors,
    expected_ids=document_vectors.ids,
    expected_document_ids=document_vectors.document_ids,
)
print(report.to_dict())
report.raise_for_invalid()
```

For Step 8 batch management, create a processor around the same generator:

```python
from rag_ingestion import BatchProcessor, EmbeddingGenerator

generator = EmbeddingGenerator(engine.embedder)
processor = BatchProcessor(generator, config=config)
result = processor.process_documents(chunks, on_progress=print)

print(result.status, result.completed_batches, result.failed_batches)
if result.failures:
    # Retry only failed batches, using the original input sequence.
    result = processor.retry_failed(result, chunks)
result.raise_for_failures()
```

The processor validates the full document request before splitting it into
batches, preserving duplicate-ID checks across batch boundaries. It reports
progress and per-batch errors, retries each batch using the configured retry
count and backoff, and returns successful vectors in original input order.
`retry_failed()` requires the unchanged original inputs and retries only
previously failed batches. `process_texts()` offers the same workflow for
unstructured text. A partial result is explicit through its `status`,
`failures`, and `failed_item_ids`; call `raise_for_failures()` when failures
should fail the caller while still exposing the partial result on the exception.

The facade embeds documents and queries, then ranks matches by cosine
similarity. The model is trained for sentence-level similarity tasks and maps
sentences and short paragraphs to vectors; inputs beyond 384 word pieces are
split into model-sized segments before encoding by default.

The embedder also runs a lightweight text preprocessor for inputs that bypass
the document loaders. It validates UTF-8, normalizes Unicode and prose
whitespace, removes null/control characters and HTML markup where detected,
and preserves technical symbols, inline code, fenced code, and punctuation.
Long inputs are split for encoding and their vectors are mapped back to one
vector per original input; the stored chunk text is not rewritten.

`TokenizerEngine` uses the matching fast Hugging Face tokenizer and returns
token IDs, attention masks, optional token-type IDs, token counts, and original
input indices in a `TokenizedBatch`. Counts include special tokens. The model's
maximum sequence length is used (384 for the configured MPNet model). Oversized
inputs are split at tokenizer offsets by default; callers can instead choose
`truncate` or `reject`. Batch padding can be enabled, disabled, or set to the
maximum sequence length. The embedder encodes the safe text segments and maps
their vectors back to the original input, so no truncation occurs silently.

An ingestion batch is fully loaded and validated before embeddings are added.
Embedding calls are batched, each successful ingestion batch saves once, and
the index is written to a temporary file before an atomic replace. Empty files,
corrupt documents, invalid vectors, and final API failures raise explicit errors.

## Test

```powershell
python -m unittest discover -s tests -v
```
