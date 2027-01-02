/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package embedding

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/langchaingo/embeddings"
	"infini.sh/coco/core"
)

const testEmbeddingDimension = 128

func TestValidateEmbeddingDimensionUsesModelDimension(t *testing.T) {
	if err := validateEmbeddingDimension(make([]float32, 384), "chunk", 384); err != nil {
		t.Fatalf("valid 384-dimensional vector was rejected: %v", err)
	}
	if err := validateEmbeddingDimension(make([]float32, 384), "chunk", 512); err == nil {
		t.Fatal("expected a dimension mismatch")
	}
	if err := validateEmbeddingDimension(make([]float32, 123), "chunk", 123); err == nil {
		t.Fatal("expected an unsupported model dimension to be rejected")
	}
}

func TestGenerateChunkEmbeddingsDoesNotCommitFailedBatchPrefix(t *testing.T) {
	chunks := make([]core.DocumentChunk, 11)
	for i := range chunks {
		chunks[i].Text = fmt.Sprintf("chunk-%d", i)
	}
	chunks[0].Embedding.SetValue(testVector(7))
	before := snapshot(t, chunks)

	calls := 0
	embedder := embeddings.EmbedderClientFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		calls++
		if calls == 2 {
			return nil, errors.New("second batch failed")
		}
		return testVectors(texts), nil
	})

	modified, err := generateChunkEmbeddings(context.Background(), embedder, chunks, testEmbeddingDimension)
	if err == nil {
		t.Fatal("expected the second batch failure")
	}
	if modified {
		t.Fatal("a failed batch must not report modifications")
	}
	if calls != 2 {
		t.Fatalf("got %d embedding calls, want 2", calls)
	}
	assertSnapshotEqual(t, before, snapshot(t, chunks))
}

func TestGenerateEmbeddingDoesNotCommitChunksWhenAIInsightsFails(t *testing.T) {
	document := core.Document{
		Chunks: []core.DocumentChunk{{Text: "first"}, {Text: "second"}},
		AiInsights: core.AiInsights{
			Text: "insights",
		},
	}
	document.Chunks[0].Embedding.SetValue(testVector(3))
	document.AiInsights.Embedding.SetValue(testVector(4))
	before := snapshot(t, document)

	embedder := embeddings.EmbedderClientFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		if len(texts) == 1 && texts[0] == "insights" {
			return nil, errors.New("insights embedding failed")
		}
		return testVectors(texts), nil
	})

	modified, errs := generateEmbeddingWithClient(context.Background(), &document, embedder, testEmbeddingDimension)
	if len(errs) != 1 {
		t.Fatalf("got errors %v, want one AI-insights error", errs)
	}
	if modified {
		t.Fatal("a failed document must not report modifications")
	}
	assertSnapshotEqual(t, before, snapshot(t, document))
}

func TestGenerateEmbeddingCommitsAfterAllEmbeddingsSucceed(t *testing.T) {
	document := core.Document{
		Chunks: []core.DocumentChunk{{Text: "first"}, {Text: "second"}},
		AiInsights: core.AiInsights{
			Text: "insights",
		},
	}
	document.Chunks[0].Embedding.SetValue(make([]float32, 256))
	document.AiInsights.Embedding.SetValue(make([]float32, 256))

	embedder := embeddings.EmbedderClientFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		return testVectors(texts), nil
	})

	modified, errs := generateEmbeddingWithClient(context.Background(), &document, embedder, testEmbeddingDimension)
	if len(errs) != 0 {
		t.Fatalf("unexpected errors: %v", errs)
	}
	if !modified {
		t.Fatal("successful generation should report modifications")
	}
	for i := range document.Chunks {
		if len(document.Chunks[i].Embedding.Embedding128) != testEmbeddingDimension {
			t.Fatalf("chunk %d did not receive a %d-dimensional vector", i, testEmbeddingDimension)
		}
		if document.Chunks[i].Embedding.Embedding256 != nil {
			t.Fatalf("chunk %d retained a stale vector dimension", i)
		}
	}
	if len(document.AiInsights.Embedding.Embedding128) != testEmbeddingDimension {
		t.Fatal("AI insights did not receive a vector")
	}
	if document.AiInsights.Embedding.Embedding256 != nil {
		t.Fatal("AI insights retained a stale vector dimension")
	}
}

func testVectors(texts []string) [][]float32 {
	vectors := make([][]float32, len(texts))
	for i := range vectors {
		vectors[i] = testVector(float32(i + 1))
	}
	return vectors
}

func testVector(value float32) []float32 {
	vector := make([]float32, testEmbeddingDimension)
	vector[0] = value
	return vector
}

func snapshot(t *testing.T, value any) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatalf("failed to snapshot value: %v", err)
	}
	return data
}

func assertSnapshotEqual(t *testing.T, before, after []byte) {
	t.Helper()
	if !bytes.Equal(before, after) {
		t.Fatalf("document changed after a failed embedding run\nbefore: %s\nafter:  %s", before, after)
	}
}
