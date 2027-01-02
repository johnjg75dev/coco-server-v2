/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import (
	"testing"

	"infini.sh/coco/core"
)

func TestParseSetupModelProviders(t *testing.T) {
	data := []byte(`# built-in providers
POST /coco_model-provider/_doc/first
{
  "id": "first",
  "name": "First",
  "description": "POST is only text inside this JSON string"
}

POST /coco_model-provider/_doc/second
{"id":"second","name":"Second"}
`)

	providers, err := parseSetupModelProviders(data)
	if err != nil {
		t.Fatalf("parseSetupModelProviders returned an error: %v", err)
	}
	if len(providers) != 2 {
		t.Fatalf("got %d providers, want 2", len(providers))
	}
	if providers[0].ID != "first" || providers[1].ID != "second" {
		t.Fatalf("unexpected provider IDs: %q, %q", providers[0].ID, providers[1].ID)
	}
}

func TestParseSetupModelProvidersRejectsMultipleJSONValues(t *testing.T) {
	_, err := parseSetupModelProviders([]byte("POST /provider\n{\"id\":\"one\"}\n{\"id\":\"two\"}\n"))
	if err == nil {
		t.Fatal("expected multiple JSON values to be rejected")
	}
}

func TestMergeSetupCatalogRedactsProviderSecrets(t *testing.T) {
	provider := core.ModelProvider{
		APIKey:  "secret-token",
		BaseURL: "https://provider.example/v1",
		Models:  []core.Model{{Name: "model", Type: core.LLMTypeEmbedding, Dimension: 384}},
	}
	provider.ID = "private-provider"
	local := core.ModelProvider{APIKey: "local-secret", BaseURL: "http://127.0.0.1:8000/v1"}

	merged := mergeSetupCatalog([]core.ModelProvider{provider}, local)
	if len(merged) != 2 {
		t.Fatalf("got %d providers, want 2", len(merged))
	}
	for _, item := range merged {
		if item.APIKey != "" || item.BaseURL != "" {
			t.Fatalf("catalog exposed credentials for provider %q", item.ID)
		}
	}
	if merged[1].ID != sentenceTransformersProviderID {
		t.Fatalf("local provider ID = %q, want %q", merged[1].ID, sentenceTransformersProviderID)
	}
}
