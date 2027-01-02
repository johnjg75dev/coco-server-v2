/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import (
	"encoding/json"
	"testing"

	"infini.sh/coco/core"
	"infini.sh/framework/core/util"
)

func TestMergeSettingsMapsInitializesNilOldSettings(t *testing.T) {
	newSettings := util.MapStr{
		"language_model": map[string]interface{}{
			"provider_id": "provider-a",
			"id":          "model-a",
		},
	}
	merged := core.DefaultModel{}
	if err := mergeSettingsMaps((*core.DefaultModel)(nil), newSettings, &merged); err != nil {
		t.Fatalf("first settings save failed: %v", err)
	}
	if merged.LanguageModel == nil || merged.LanguageModel.ProviderID != "provider-a" || merged.LanguageModel.ID != "model-a" {
		t.Fatalf("first settings save was not retained: %#v", merged.LanguageModel)
	}
}

func TestMergeDefaultModelSettingsClearsExplicitNull(t *testing.T) {
	old := &core.DefaultModel{
		LanguageModel:  &core.ModelId{ProviderID: "provider-a", ID: "old-language"},
		VisionModel:    &core.ModelId{ProviderID: "provider-a", ID: "old-vision"},
		EmbeddingModel: &core.ModelId{ProviderID: "provider-a", ID: "old-embedding", Dimension: 384},
	}
	raw := json.RawMessage(`{"language_model":null,"embedding_model":{"provider_id":"provider-a","id":"new-embedding","dimension":512}}`)
	merged := core.DefaultModel{}
	if err := mergeDefaultModelSettings(old, raw, &merged); err != nil {
		t.Fatalf("default-model merge failed: %v", err)
	}
	if merged.LanguageModel != nil {
		t.Fatalf("explicit null did not clear language model: %#v", merged.LanguageModel)
	}
	if merged.VisionModel == nil || merged.VisionModel.ID != "old-vision" {
		t.Fatalf("omitted vision model was not preserved: %#v", merged.VisionModel)
	}
	if merged.EmbeddingModel == nil || merged.EmbeddingModel.ID != "new-embedding" || merged.EmbeddingModel.Dimension != 512 {
		t.Fatalf("embedding update was not retained: %#v", merged.EmbeddingModel)
	}
}

func TestMergeDefaultModelSettingsOmitsUndefinedFields(t *testing.T) {
	old := &core.DefaultModel{
		LanguageModel: &core.ModelId{ProviderID: "provider-a", ID: "old-language"},
		VisionModel:   &core.ModelId{ProviderID: "provider-a", ID: "old-vision"},
	}
	raw := json.RawMessage(`{"language_model":{"provider_id":"provider-a","id":"new-language"}}`)
	merged := core.DefaultModel{}
	if err := mergeDefaultModelSettings(old, raw, &merged); err != nil {
		t.Fatalf("default-model merge failed: %v", err)
	}
	if merged.LanguageModel == nil || merged.LanguageModel.ID != "new-language" {
		t.Fatalf("language update was not retained: %#v", merged.LanguageModel)
	}
	if merged.VisionModel == nil || merged.VisionModel.ID != "old-vision" {
		t.Fatalf("undefined vision field should preserve the old value: %#v", merged.VisionModel)
	}
}
