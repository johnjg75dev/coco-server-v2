package document

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/embeddings"
	"infini.sh/framework/core/orm"
	elasticorm "infini.sh/framework/modules/elastic/orm"
)

func TestEmbedQueryWithClientValidatesResponse(t *testing.T) {
	validVector := make([]float32, 128)
	validVector[0] = 0.1
	validVector[1] = 0.2
	embedder := embeddings.EmbedderClientFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		if len(texts) != 1 || texts[0] != "query" {
			t.Fatalf("unexpected inputs: %v", texts)
		}
		return [][]float32{validVector}, nil
	})
	vector, err := embedQueryWithClient(context.Background(), "query", embedder, 128)
	if err != nil {
		t.Fatalf("valid query embedding failed: %v", err)
	}
	if !reflect.DeepEqual(vector, validVector) {
		t.Fatalf("unexpected vector: %v", vector)
	}

	wrongCount := embeddings.EmbedderClientFunc(func(context.Context, []string) ([][]float32, error) {
		return [][]float32{validVector, validVector}, nil
	})
	if _, err := embedQueryWithClient(context.Background(), "query", wrongCount, 128); err == nil {
		t.Fatal("expected an embedding count error")
	}
	wrongDimension := embeddings.EmbedderClientFunc(func(context.Context, []string) ([][]float32, error) {
		return [][]float32{{0.1}}, nil
	})
	if _, err := embedQueryWithClient(context.Background(), "query", wrongDimension, 128); err == nil {
		t.Fatal("expected an embedding dimension error")
	}
	if _, err := embedQueryWithClient(context.Background(), "", embedder, 128); err == nil {
		t.Fatal("expected an empty query error")
	}
	if _, err := embedQueryWithClient(context.Background(), "query", embedder, 123); err == nil {
		t.Fatal("expected an unsupported schema dimension error")
	}
}

func TestNearestNeighborsQueryUsesDocumentVectorMapping(t *testing.T) {
	vector := []float32{0.1, 0.2}
	got := nearestNeighborsQuery("ai_insights.embedding.embedding128", vector)
	want := map[string]interface{}{
		"knn_nearest_neighbors": map[string]interface{}{
			"field":      "ai_insights.embedding.embedding128",
			"vec":        map[string]interface{}{"values": vector},
			"model":      "lsh",
			"similarity": "cosine",
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("unexpected vector DSL:\n got: %#v\nwant: %#v", got, want)
	}
}

func TestApplyVectorQueryPreservesRawAndBuilderQueries(t *testing.T) {
	builder := orm.NewQuery()
	builder.SetRequestBodyBytes([]byte(`{"query":{"term":{"category":"reports"}},"size":20}`))
	builder.EnableBodyBytes()
	builder.Must(orm.TermQuery("owner", "user-1"))

	vectorQuery := nearestNeighborsQuery("ai_insights.embedding.embedding128", []float32{0.1, 0.2})
	if err := applyVectorQuery(builder, vectorQuery, nil); err != nil {
		t.Fatalf("apply vector query: %v", err)
	}
	dsl := elasticorm.BuildQueryDSLOnTopOfDSL(builder, builder.RequestBodyBytesVal())
	encoded, err := json.Marshal(dsl)
	if err != nil {
		t.Fatalf("marshal DSL: %v", err)
	}
	text := string(encoded)
	for _, fragment := range []string{"knn_nearest_neighbors", "category", "reports", "owner", "user-1", `"size":20`} {
		if !strings.Contains(text, fragment) {
			t.Errorf("merged DSL does not contain %s: %s", fragment, text)
		}
	}
	if strings.Contains(text, `"semantic"`) {
		t.Fatalf("precomputed vector search still contains semantic query_text: %s", text)
	}
}

func TestApplyVectorQueryRetainsHybridStructure(t *testing.T) {
	builder := orm.NewQuery()
	builder.Must(orm.TermQuery("owner", "user-1"))
	textClause := orm.MatchQuery("title", "report")
	vectorQuery := nearestNeighborsQuery("ai_insights.embedding.embedding128", []float32{0.1, 0.2})
	if err := applyVectorQuery(builder, vectorQuery, textClause); err != nil {
		t.Fatalf("apply hybrid vector query: %v", err)
	}
	dsl := elasticorm.BuildQueryDSLOnTopOfDSL(builder, builder.RequestBodyBytesVal())
	encoded, err := json.Marshal(dsl)
	if err != nil {
		t.Fatalf("marshal hybrid DSL: %v", err)
	}
	text := string(encoded)
	for _, fragment := range []string{`"hybrid"`, `"queries"`, `"match"`, `"knn_nearest_neighbors"`, `"owner"`} {
		if !strings.Contains(text, fragment) {
			t.Errorf("hybrid DSL does not contain %s: %s", fragment, text)
		}
	}
}

func TestApplyVectorQueryRejectsInvalidExistingBody(t *testing.T) {
	builder := orm.NewQuery()
	builder.SetRequestBodyBytes([]byte(`["not an object"]`))
	builder.EnableBodyBytes()
	if err := applyVectorQuery(builder, nearestNeighborsQuery("field", []float32{0.1}), nil); err == nil {
		t.Fatal("expected invalid existing request body to be rejected")
	}
}
