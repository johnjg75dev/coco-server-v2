---
title: "Document Embedding"
weight: 6
---

## Document Embedding Processor

Generates vector embeddings for a document's text chunks using an embedding
model to enable semantic search and retrieval.

### Requirements

A configured embedding model provider is required. Set `model_provider` and
`model` in the processor config, or configure a default embedding model in the
application settings.

The processor uses the resolved embedding model's supported dimension. When
provider metadata is unavailable, it retains Coco's backward-compatible default
of `1024`. For OpenAI-compatible providers the processor requests that dimension
from the API automatically. For other providers, such as Ollama, the configured
model itself must output the requested number of dimensions; otherwise the
document is passed through without embeddings and its chunks will not appear in
semantic search results.

Coco supports vector fields with dimensions `128`, `256`, `384`, `512`, `768`,
`1024`, `1536`, `2048`, `2560`, and `4096`, subject to model-specific limits.
EmbeddingGemma 2 supports `128`, `256`, `512`, and native `768` outputs. After
changing an embedding model or its dimension, reindex existing documents before
relying on semantic or hybrid search.

### Configuration

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `message_field` | string | No | `messages` | Pipeline context key for the input messages |
| `output_queue` | object | No | `null` | Queue to push processed documents to |
| `model_provider` | string | No | *(app default)* | Embedding model provider ID |
| `model` | string | No | *(app default)* | Embedding model name |

### Example

```yaml
- document_embedding:
    model_provider: openai
    model: text-embedding-3-small
    output_queue:
      name: "documents_embedded"
```
