/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package llm

import (
	"testing"

	"infini.sh/coco/core"
)

func TestEmbeddingDimensionRejectsUnsupportedGemmaTruncation(t *testing.T) {
	_, err := EmbeddingDimension(&core.ModelId{
		ProviderID: "sentence-transformers",
		ID:         core.EmbeddingGemma2ModelID,
		Dimension:  384,
	})
	if err == nil {
		t.Fatal("expected EmbeddingGemma 2 to reject a 384-dimensional output")
	}
}

func TestEmbeddingDimensionUsesExplicitSupportedDimension(t *testing.T) {
	dimension, err := EmbeddingDimension(&core.ModelId{
		ProviderID: "sentence-transformers",
		ID:         core.EmbeddingGemma2ModelID,
		Dimension:  512,
	})
	if err != nil {
		t.Fatalf("EmbeddingDimension returned an error: %v", err)
	}
	if dimension != 512 {
		t.Fatalf("dimension = %d, want 512", dimension)
	}
}
