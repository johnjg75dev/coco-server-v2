from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable


EMBEDDINGGEMMA2_MODEL_ID = "google/embeddinggemma-2"
# EmbeddingGemma 2 has a native 768-dimensional output and Matryoshka
# truncation at 128, 256, and 512. Other dimensions may exist in Coco's
# generic vector schema, but are not valid representations of this model.
EMBEDDINGGEMMA2_DIMENSIONS = frozenset({128, 256, 512, 768})


# These are useful offline fallbacks. They are model identifiers understood by
# SentenceTransformer; the model is downloaded/cached locally on first use.
DEFAULT_SENTENCE_TRANSFORMERS_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    EMBEDDINGGEMMA2_MODEL_ID,
)

# Native/output dimensions for the offline defaults. Unknown Hub models are
# still listed, but deliberately have no dimension hint; the setup form can
# ask for one instead of assuming that every model returns 1024 values.
DEFAULT_MODEL_DIMENSIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": 384,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    # EmbeddingGemma 2 supports Matryoshka outputs; 512 is the service default.
    EMBEDDINGGEMMA2_MODEL_ID: 512,
}


def is_model_dimension_supported(model_id: str, dimension: int) -> bool:
    """Return whether a model explicitly supports the requested output size.

    Generic Sentence Transformers models can have model-specific Matryoshka
    support, so the runner validates their actual output. EmbeddingGemma 2 has
    a published set of truncation sizes and must be checked up front.
    """
    if model_id == EMBEDDINGGEMMA2_MODEL_ID:
        return dimension in EMBEDDINGGEMMA2_DIMENSIONS
    return isinstance(dimension, int) and dimension > 0


# Hub tags used by the different Sentence Transformers model families. The
# first two describe dense embedding models; the others are deliberately not
# offered as drop-in embedding models.
_DENSE_TAGS = {"feature-extraction", "sentence-similarity"}
_EXCLUDED_TAGS = {"cross-encoder", "sparse", "multi-vector", "text-ranking"}


def _model_entry(model_id: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": model_id,
        "name": model_id,
        "type": "embedding",
        "provider": "sentence-transformers",
        "local": True,
    }
    dimension = DEFAULT_MODEL_DIMENSIONS.get(model_id)
    if dimension is not None:
        entry["dimension"] = dimension
    if model_id == EMBEDDINGGEMMA2_MODEL_ID:
        entry["dimensions"] = sorted(EMBEDDINGGEMMA2_DIMENSIONS)
    return entry


def _is_dense_model(tags: Iterable[str] | None) -> bool:
    normalized = {str(tag).lower() for tag in (tags or ())}
    if normalized & _EXCLUDED_TAGS:
        return False
    return bool(normalized & (_DENSE_TAGS | {"sentence-transformers"}))


def _cached_model_ids(cache_dir: str | Path | None = None) -> set[str]:
    """Read the Hugging Face cache without loading any model weights."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return set()

    try:
        cache = scan_cache_dir(str(cache_dir) if cache_dir else None)
    except (OSError, ValueError):
        return set()

    model_ids: set[str] = set()
    for repo in cache.repos:
        if repo.repo_type != "model" or not _is_dense_model(repo.tags):
            continue
        model_ids.add(repo.repo_id)
    return model_ids


def _hub_model_ids(limit: int) -> set[str]:
    """Ask the Hub for models tagged for Sentence Transformers.

    SentenceTransformer itself loads a model by identifier and does not expose
    a registry enumeration API. Hugging Face Hub is the library's model
    registry, so this metadata query is the non-inferential counterpart to
    SentenceTransformer. No model weights are downloaded by this function.
    """
    try:
        from huggingface_hub import list_models
    except ImportError:
        return set()

    model_ids: set[str] = set()
    # Both tags occur on dense Sentence Transformers models. Querying both
    # avoids dropping sentence-similarity models such as all-MiniLM-L6-v2.
    for pipeline_tag in ("feature-extraction", "sentence-similarity"):
        try:
            models = list_models(
                filter="sentence-transformers",
                pipeline_tag=pipeline_tag,
                limit=limit,
            )
            for model in models:
                model_id = getattr(model, "model_id", None) or getattr(model, "id", None)
                if not model_id:
                    continue
                tags = getattr(model, "tags", None) or ()
                if _is_dense_model(tags):
                    model_ids.add(str(model_id))
        except Exception:
            # Catalog refresh is best-effort. Cached and fallback models remain
            # usable when the Hub is offline or rate limited.
            continue
    return model_ids


def list_sentence_transformers_models(
    *,
    limit: int = 200,
    online: bool = False,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return dense embedding model identifiers supported by Sentence Transformers.

    Cached models are always included. Set ``online=True`` to also refresh the
    public Hub metadata; inference remains local either way. The bounded list
    is intentional: Hub catalogs contain thousands of models and the setup UI
    should not turn into an unbounded network request.
    """
    limit = max(1, min(int(limit), 1000))
    model_ids = set(DEFAULT_SENTENCE_TRANSFORMERS_MODELS)
    model_ids.update(_cached_model_ids(cache_dir or os.getenv("HF_HOME")))
    if online:
        model_ids.update(_hub_model_ids(limit))

    # Keep the offline defaults first, then sort the discovered identifiers for
    # deterministic rendering and tests.
    ordered = [model for model in DEFAULT_SENTENCE_TRANSFORMERS_MODELS if model in model_ids]
    ordered.extend(sorted(model_ids.difference(ordered)))
    return [_model_entry(model_id) for model_id in ordered[:limit]]


def catalog_payload(
    *,
    limit: int = 200,
    online: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    models = list_sentence_transformers_models(
        limit=limit,
        online=online,
        cache_dir=cache_dir,
    )
    return {
        "provider": {
            "id": "sentence-transformers",
            "name": "Sentence Transformers (local)",
            "api_type": "openai",
            "type": "embedding",
            "local": True,
        },
        "models": models,
        "online": online,
        "truncated": len(models) >= max(1, min(int(limit), 1000)),
    }
