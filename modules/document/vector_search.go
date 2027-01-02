/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package document

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/tmc/langchaingo/embeddings"
	"infini.sh/coco/core"
	"infini.sh/coco/modules/assistant/langchain"
	"infini.sh/coco/modules/common"
	"infini.sh/framework/core/orm"
	elasticorm "infini.sh/framework/modules/elastic/orm"
)

// embedDocumentQuery creates the query vector with the same provider and
// dimension used by the document embedding processor. Easysearch's semantic
// query enricher is optional when Coco supplies the vector directly.
func embedDocumentQuery(ctx context.Context, query string, modelID *core.ModelId, dimension int) ([]float32, error) {
	if modelID == nil {
		return nil, fmt.Errorf("no embedding model configured for semantic search")
	}
	provider, err := common.GetModelProvider(modelID.ProviderID)
	if err != nil {
		return nil, fmt.Errorf("get embedding provider %q: %w", modelID.ProviderID, err)
	}
	if provider == nil {
		return nil, fmt.Errorf("embedding provider %q not found", modelID.ProviderID)
	}
	if model := provider.GetModel(modelID.ID); model != nil && model.Type != "" && model.Type != core.LLMTypeEmbedding {
		return nil, fmt.Errorf("model %q must be an embedding model, got %q", modelID.ID, model.Type)
	}

	model := langchain.GetEmbeddingLLM(provider.BaseURL, provider.APIType, modelID.ID, provider.APIKey, dimension)
	embedder, ok := model.(embeddings.EmbedderClient)
	if !ok {
		return nil, fmt.Errorf("model [%s/%s] does not support embeddings", modelID.ProviderID, modelID.ID)
	}
	return embedQueryWithClient(ctx, query, embedder, dimension)
}

func embedQueryWithClient(ctx context.Context, query string, embedder embeddings.EmbedderClient, dimension int) ([]float32, error) {
	if query == "" {
		return nil, fmt.Errorf("semantic search query cannot be empty")
	}
	if embedder == nil {
		return nil, fmt.Errorf("embedding client is nil")
	}
	if !core.IsSupportedEmbeddingDimension(dimension) {
		return nil, fmt.Errorf("unsupported embedding dimension %d for query", dimension)
	}
	vectors, err := embedder.CreateEmbedding(ctx, []string{query})
	if err != nil {
		return nil, fmt.Errorf("generate query embedding: %w", err)
	}
	if len(vectors) != 1 {
		return nil, fmt.Errorf("embedding count mismatch for query: got %d vectors for 1 input", len(vectors))
	}
	if len(vectors[0]) != dimension {
		return nil, fmt.Errorf("embedding dimension mismatch for query: got %d, want %d", len(vectors[0]), dimension)
	}
	return vectors[0], nil
}

// nearestNeighborsQuery uses the k-NN query supported by the vector mapping in
// core.Document. Unlike semantic query_text, this form needs no search pipeline.
func nearestNeighborsQuery(field string, vector []float32) map[string]interface{} {
	return map[string]interface{}{
		"knn_nearest_neighbors": map[string]interface{}{
			"field":      field,
			"vec":        map[string]interface{}{"values": vector},
			"model":      "lsh",
			"similarity": "cosine",
		},
	}
}

// applyVectorQuery adds a precomputed vector query to the request body. The
// framework merges this body with builder clauses containing datasource and
// ownership filters. Existing raw request queries are retained as an additional
// mandatory clause rather than being overwritten.
func applyVectorQuery(builder *orm.QueryBuilder, vectorQuery map[string]interface{}, textClause *orm.Clause) error {
	if builder == nil {
		return fmt.Errorf("query builder is nil")
	}
	// EnableBodyBytes also exposes bytes set by callers before they enabled the
	// raw-body path. No bytes are discarded when there was no existing body.
	builder.EnableBodyBytes()
	body := map[string]interface{}{}
	if raw := builder.RequestBodyBytesVal(); len(raw) > 0 {
		if err := json.Unmarshal(raw, &body); err != nil {
			return fmt.Errorf("decode existing search request body: %w", err)
		}
		if body == nil {
			body = map[string]interface{}{}
		}
	}

	query := interface{}(vectorQuery)
	if textClause != nil {
		query = map[string]interface{}{
			"hybrid": map[string]interface{}{
				"queries": []interface{}{clauseQueryDSL(textClause), vectorQuery},
			},
		}
	}
	if existing, ok := body["query"]; ok && existing != nil {
		query = map[string]interface{}{
			"bool": map[string]interface{}{
				"must": []interface{}{existing, query},
			},
		}
	}
	body["query"] = query
	raw, err := json.Marshal(body)
	if err != nil {
		return fmt.Errorf("encode vector search request body: %w", err)
	}
	builder.SetRequestBodyBytes(raw)
	return nil
}

// clauseQueryDSL converts a framework clause without adding it to the main
// builder. This lets hybrid search retain its native hybrid.queries structure
// while replacing only the text-to-vector portion with a precomputed vector.
func clauseQueryDSL(clause *orm.Clause) map[string]interface{} {
	builder := orm.NewQuery()
	builder.Must(clause)
	dsl := elasticorm.BuildQueryDSL(builder)
	if query, ok := dsl["query"].(map[string]interface{}); ok {
		return query
	}
	return map[string]interface{}{}
}
