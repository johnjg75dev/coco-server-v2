/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import "testing"

func TestSetupCustomProviderIDIsStableAndOwnerScoped(t *testing.T) {
	first := setupCustomProviderID("owner-a", "client-key")
	if again := setupCustomProviderID("owner-a", "client-key"); again != first {
		t.Fatalf("provider ID is not stable: %q != %q", again, first)
	}
	if otherOwner := setupCustomProviderID("owner-b", "client-key"); otherOwner == first {
		t.Fatal("provider ID must be scoped to the setup owner")
	}
	if otherClient := setupCustomProviderID("owner-a", "other-key"); otherClient == first {
		t.Fatal("provider ID must be scoped to the client key")
	}
}

func TestValidateDefaultModelConfigAllowsCustomProviderRetryKey(t *testing.T) {
	input := &SetupDefaultModelConfig{
		LanguageModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{
				ClientID: "client-key:language",
				Name:     "Custom",
				APIType:  "openai",
			},
			Model: &SetupModelDef{ID: "custom-model"},
		},
	}
	if err := validateDefaultModelConfig(input); err != nil {
		t.Fatalf("custom provider retry key should be accepted: %v", err)
	}
}

func TestValidateDefaultModelConfigRejectsClientIDWithExistingProvider(t *testing.T) {
	input := &SetupDefaultModelConfig{
		LanguageModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: "openai", ClientID: "client-key"},
			ModelID:       "gpt-test",
		},
	}
	if err := validateDefaultModelConfig(input); err == nil {
		t.Fatal("expected client_id with an existing provider ID to be rejected")
	}
}

func TestValidateDefaultModelConfigAllowsPreservedToken(t *testing.T) {
	input := &SetupDefaultModelConfig{
		LanguageModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: "openai"},
			ModelID:       "gpt-test",
		},
		EmbeddingModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: "openai"},
			ModelID:       "embed-test",
			APIToken:      "secret",
			Dimension:     384,
		},
	}
	if err := validateDefaultModelConfig(input); err != nil {
		t.Fatalf("omitted token should preserve the provider secret: %v", err)
	}
}

func TestValidateDefaultModelConfigRejectsConflictingTokens(t *testing.T) {
	input := &SetupDefaultModelConfig{
		LanguageModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: "openai"},
			ModelID:       "gpt-test",
			APIToken:      "first-secret",
		},
		EmbeddingModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: "openai"},
			ModelID:       "embed-test",
			APIToken:      "second-secret",
			Dimension:     384,
		},
	}
	if err := validateDefaultModelConfig(input); err == nil {
		t.Fatal("expected conflicting provider tokens to be rejected")
	}
}

func TestValidateDefaultModelConfigRejectsUnsupportedGemmaDimension(t *testing.T) {
	input := &SetupDefaultModelConfig{
		EmbeddingModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: sentenceTransformersProviderID},
			ModelID:       embeddingGemma2ModelID,
			Dimension:     384,
		},
	}
	if err := validateDefaultModelConfig(input); err == nil {
		t.Fatal("expected EmbeddingGemma 2 to reject a 384-dimensional output")
	}
}

func TestValidateDefaultModelConfigRejectsLocalLanguageModel(t *testing.T) {
	input := &SetupDefaultModelConfig{
		LanguageModel: &SetupModelConfig{
			ModelProvider: SetupModelProvider{ID: sentenceTransformersProviderID},
			ModelID:       "sentence-transformers/all-MiniLM-L6-v2",
		},
	}
	if err := validateDefaultModelConfig(input); err == nil {
		t.Fatal("expected the local embedding provider to reject a language model")
	}
}
