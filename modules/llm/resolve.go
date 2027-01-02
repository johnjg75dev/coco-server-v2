/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package llm

import (
	"fmt"

	"infini.sh/coco/core"
	"infini.sh/coco/modules/common"
)

// ResolveModel picks the ModelId to use for the given LLM type:
//  1. `override` if it's fully populated (both ProviderID and ID set)
//  2. The matching default model from the current AppConfig's DefaultModel
//
// Returns nil if neither source yields a complete ModelId.
func ResolveModel(t core.LLMType, override *core.ModelId) *core.ModelId {
	if override != nil && override.ProviderID != "" && override.ID != "" {
		return override
	}
	cfg := common.AppConfig()
	m := defaultModelFor(cfg.DefaultModel, t)
	if m != nil && m.ProviderID != "" && m.ID != "" {
		return m
	}
	return nil
}

// EmbeddingDimension returns the vector size for a resolved embedding model.
// Providers without dimension metadata retain Coco's original 1024-dimensional
// behavior. Unsupported sizes are rejected before an embedding is indexed.
func EmbeddingDimension(modelID *core.ModelId) (int, error) {
	dimension := core.RequiredEmbeddingDimension
	if modelID == nil {
		return dimension, nil
	}
	if modelID.ProviderID == "" || modelID.ID == "" {
		return 0, fmt.Errorf("incomplete embedding model reference")
	}
	if modelID.Dimension < 0 {
		return 0, fmt.Errorf("invalid embedding dimension %d for model [%s/%s]", modelID.Dimension, modelID.ProviderID, modelID.ID)
	}
	if modelID.Dimension > 0 {
		dimension = modelID.Dimension
	} else {
		provider, err := common.GetModelProvider(modelID.ProviderID)
		if err != nil {
			return 0, err
		}
		if provider == nil {
			return 0, fmt.Errorf("model provider [%s] not found", modelID.ProviderID)
		}
		if model := provider.GetModel(modelID.ID); model != nil && model.Dimension != 0 {
			if model.Dimension < 0 {
				return 0, fmt.Errorf("invalid embedding dimension %d for model [%s/%s]", model.Dimension, modelID.ProviderID, modelID.ID)
			}
			dimension = model.Dimension
		}
	}
	if !core.IsSupportedEmbeddingDimensionForModel(modelID.ID, dimension) {
		return 0, fmt.Errorf("unsupported embedding dimension %d for model [%s/%s]", dimension, modelID.ProviderID, modelID.ID)
	}
	return dimension, nil
}

// defaultModelFor returns d's configured default ModelId for the given LLM
// type, or nil when nothing is configured.
func defaultModelFor(d *core.DefaultModel, t core.LLMType) *core.ModelId {
	if d == nil {
		return nil
	}
	switch t {
	case core.LLMTypeLanguage:
		return d.LanguageModel
	case core.LLMTypeVision:
		return d.VisionModel
	case core.LLMTypeEmbedding:
		return d.EmbeddingModel
	}
	return nil
}

// ResolveAssistantModel picks the ModelId to use for the given assistant model
// use case, applying the fallback chain:
//  1. `override` if it's fully populated (both ProviderID and ID set) — this is
//     the model configured at the assistant level
//  2. The matching default model for the use case from
//     Settings.DefaultModel (e.g. AnsweringModel, IntentAnalysisModel, ...)
//  3. Settings.DefaultModel.LanguageModel as a last resort, since these are all
//     language-model use cases
//
// Returns nil if none of the above yields a complete ModelId.
func ResolveAssistantModel(use core.AssistantModelUse, override *core.ModelId) *core.ModelId {
	if override != nil && override.ProviderID != "" && override.ID != "" {
		return override
	}
	cfg := common.AppConfig()
	if m := defaultModelForUse(cfg.DefaultModel, use); m != nil && m.ProviderID != "" && m.ID != "" {
		return m
	}
	if cfg.DefaultModel != nil {
		if m := cfg.DefaultModel.LanguageModel; m != nil && m.ProviderID != "" && m.ID != "" {
			return m
		}
	}
	return nil
}

// defaultModelForUse returns d's configured default ModelId for the given
// assistant model use, or nil when nothing is configured.
func defaultModelForUse(d *core.DefaultModel, use core.AssistantModelUse) *core.ModelId {
	if d == nil {
		return nil
	}
	switch use {
	case core.AssistantModelUseAnswering:
		return d.AnsweringModel
	case core.AssistantModelUseIntentAnalysis:
		return d.IntentAnalysisModel
	case core.AssistantModelUsePickingDoc:
		return d.PickingDocModel
	case core.AssistantModelUsePickingTool:
		return d.PickingToolModel
	}
	return nil
}
