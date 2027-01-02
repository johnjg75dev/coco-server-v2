/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package core

import "testing"

func TestEmbeddingSetValueReplacesPreviousDimension(t *testing.T) {
	var embedding Embedding
	embedding.SetValue(make([]float32, 384))
	embedding.SetValue(make([]float32, 512))

	if embedding.Embedding384 != nil {
		t.Fatal("old 384-dimensional vector was not cleared")
	}
	if len(embedding.Embedding512) != 512 {
		t.Fatalf("got %d dimensions, want 512", len(embedding.Embedding512))
	}
}

func TestEmbeddingGemma2Dimensions(t *testing.T) {
	for _, dimension := range []int{128, 256, 512, 768} {
		if !IsSupportedEmbeddingDimensionForModel(EmbeddingGemma2ModelID, dimension) {
			t.Errorf("EmbeddingGemma 2 should support dimension %d", dimension)
		}
	}
	for _, dimension := range []int{0, 384, 1024, 4096} {
		if IsSupportedEmbeddingDimensionForModel(EmbeddingGemma2ModelID, dimension) {
			t.Errorf("EmbeddingGemma 2 should reject dimension %d", dimension)
		}
	}
}

func TestEmbeddingSetValueRejectsUnsupportedDimension(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected an unsupported dimension to panic")
		}
	}()

	var embedding Embedding
	embedding.SetValue(make([]float32, 123))
}
