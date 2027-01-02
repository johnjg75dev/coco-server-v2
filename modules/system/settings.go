/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"

	log "github.com/cihub/seelog"
	"golang.org/x/text/language"
	"infini.sh/coco/core"
	"infini.sh/coco/modules/common"
	"infini.sh/coco/modules/llm"
	httprouter "infini.sh/framework/core/api/router"
	"infini.sh/framework/core/util"
)

type ServerSettings struct {
}

func (h *APIHandler) getServerSettings(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	appConfig := common.AppConfig()
	h.WriteJSON(w, appConfig, http.StatusOK)
}

func (h *APIHandler) updateServerSettings(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	// Keep the raw default-model object as well as the typed config. The typed
	// struct's omitempty tags would otherwise erase the distinction between an
	// omitted field and an explicit null (which clears a saved model).
	body, err := io.ReadAll(req.Body)
	if err != nil {
		_ = log.Error(err)
		h.WriteError(w, err.Error(), http.StatusBadRequest)
		return
	}
	_ = req.Body.Close()
	req.Body = io.NopCloser(bytes.NewReader(body))

	appConfig := core.Config{}
	if err := json.Unmarshal(body, &appConfig); err != nil {
		_ = log.Error(err)
		h.WriteError(w, err.Error(), http.StatusBadRequest)
		return
	}
	rawConfig := struct {
		DefaultModel json.RawMessage `json:"default_model"`
	}{}
	if err := json.Unmarshal(body, &rawConfig); err != nil {
		_ = log.Error(err)
		h.WriteError(w, err.Error(), http.StatusBadRequest)
		return
	}
	oldAppConfig := common.AppConfig()
	if appConfig.ServerInfo != nil {
		//merge settings
		serverCfg := core.ServerInfo{}
		err := mergeSettings(oldAppConfig.ServerInfo, appConfig.ServerInfo, &serverCfg)
		if err != nil {
			_ = log.Error(err)
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		oldAppConfig.ServerInfo = &serverCfg
	}
	if appConfig.AppSettings != nil {
		//merge settings
		appSettings := core.AppSettings{}
		err := mergeSettings(oldAppConfig.AppSettings, appConfig.AppSettings, &appSettings)
		if err != nil {
			_ = log.Error(err)
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		oldAppConfig.AppSettings = &appSettings
	}
	if appConfig.SearchSettings != nil {
		//merge settings
		searchSettings := core.SearchSettings{}
		err := mergeSettings(oldAppConfig.SearchSettings, appConfig.SearchSettings, &searchSettings)
		if err != nil {
			_ = log.Error(err)
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		oldAppConfig.SearchSettings = &searchSettings
	}
	if appConfig.DefaultModel != nil {
		if err := validateEmbeddingModelType(appConfig.DefaultModel.EmbeddingModel, "embedding_model"); err != nil {
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		// validate that role-specific models are language models
		for _, check := range []struct {
			model *core.ModelId
			name  string
		}{
			{appConfig.DefaultModel.AnsweringModel, "answering_model"},
			{appConfig.DefaultModel.PickingToolModel, "picking_tool_model"},
			{appConfig.DefaultModel.PickingDocModel, "picking_doc_model"},
			{appConfig.DefaultModel.IntentAnalysisModel, "intent_analysis_model"},
		} {
			if err := validateLanguageModelType(check.model, check.name); err != nil {
				h.WriteError(w, err.Error(), http.StatusBadRequest)
				return
			}
		}

		// Merge the raw object so explicit null values clear individual roles,
		// while omitted roles retain their existing settings.
		defaultModel := core.DefaultModel{}
		err := mergeDefaultModelSettings(oldAppConfig.DefaultModel, rawConfig.DefaultModel, &defaultModel)
		if err != nil {
			_ = log.Error(err)
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		oldAppConfig.DefaultModel = &defaultModel
	}
	if appConfig.DocumentProcessing != nil {
		// Validate language settings.
		if lang := appConfig.DocumentProcessing.LLMGenerationLanguage; lang != "" {
			if _, err := language.Parse(lang); err != nil {
				h.WriteError(w, fmt.Sprintf("invalid llm_generation_language %q: %v", lang, err), http.StatusBadRequest)
				return
			}
		}
		//merge settings
		docProcessing := core.DocumentProcessing{}
		err := mergeSettings(oldAppConfig.DocumentProcessing, appConfig.DocumentProcessing, &docProcessing)
		if err != nil {
			_ = log.Error(err)
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
		oldAppConfig.DocumentProcessing = &docProcessing
	}
	common.SetAppConfig(&oldAppConfig)
	h.WriteAckOKJSON(w)
}

// validateEmbeddingModelType checks both the model role and its effective
// vector size. The resolver applies provider metadata when the reference does
// not carry an explicit dimension, so settings and first-start setup enforce
// exactly the same model-specific rules.
func validateEmbeddingModelType(modelId *core.ModelId, fieldName string) error {
	if modelId == nil {
		return nil
	}
	if modelId.ProviderID == "" || modelId.ID == "" {
		return fmt.Errorf("%s: provider_id and id are required", fieldName)
	}
	provider, err := common.GetModelProvider(modelId.ProviderID)
	if err != nil {
		return fmt.Errorf("%s: provider %q: %w", fieldName, modelId.ProviderID, err)
	}
	if provider == nil {
		return fmt.Errorf("%s: provider %q not found", fieldName, modelId.ProviderID)
	}
	if model := provider.GetModel(modelId.ID); model != nil && model.Type != "" && model.Type != core.LLMTypeEmbedding {
		return fmt.Errorf("%s: model %q must be an embedding model, got %q", fieldName, modelId.ID, model.Type)
	}
	if _, err := llm.EmbeddingDimension(modelId); err != nil {
		return fmt.Errorf("%s: %w", fieldName, err)
	}
	return nil
}

// validateLanguageModelType checks that the given model (if specified) resolves
// to a language model. Vision and embedding models are rejected.
func validateLanguageModelType(modelId *core.ModelId, fieldName string) error {
	if modelId == nil || modelId.ProviderID == "" || modelId.ID == "" {
		return nil
	}
	provider, err := common.GetModelProvider(modelId.ProviderID)
	if err != nil {
		return fmt.Errorf("%s: provider %q not found", fieldName, modelId.ProviderID)
	}
	m := provider.GetModel(modelId.ID)
	if m == nil {
		// model not in provider's builtin list; skip type check
		return nil
	}
	if m.Type != "" && m.Type != core.LLMTypeLanguage {
		return fmt.Errorf("%s: model %q must be a language model, got %q", fieldName, modelId.ID, m.Type)
	}
	return nil
}

func mergeSettings(old, new, merged interface{}) error {
	newSettings := util.MapStr{}
	buf := util.MustToJSONBytes(new)
	util.MustFromJSONBytes(buf, &newSettings)
	return mergeSettingsMaps(old, newSettings, merged)
}

// mergeDefaultModelSettings merges the raw default_model object. Unlike a
// typed struct round-trip, this retains explicit null values for role clears.
func mergeDefaultModelSettings(old *core.DefaultModel, raw json.RawMessage, merged *core.DefaultModel) error {
	newSettings := util.MapStr{}
	if len(raw) > 0 && string(raw) != "null" {
		if err := json.Unmarshal(raw, &newSettings); err != nil {
			return err
		}
	}
	return mergeSettingsMaps(old, newSettings, merged)
}

func mergeSettingsMaps(old interface{}, newSettings util.MapStr, merged interface{}) error {
	oldSettings := util.MapStr{}
	buf := util.MustToJSONBytes(old)
	util.MustFromJSONBytes(buf, &oldSettings)
	// JSON null unmarshals into a nil map. Treat it as an empty old object so
	// the first settings save is not discarded by MergeFields.
	if oldSettings == nil {
		oldSettings = util.MapStr{}
	}
	if newSettings == nil {
		newSettings = util.MapStr{}
	}
	if err := util.MergeFields(oldSettings, newSettings, true); err != nil {
		return err
	}
	buf = util.MustToJSONBytes(oldSettings)
	util.MustFromJSONBytes(buf, merged)
	return nil
}
