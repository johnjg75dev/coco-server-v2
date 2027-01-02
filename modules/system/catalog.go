/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"infini.sh/coco/core"
	httprouter "infini.sh/framework/core/api/router"
	"infini.sh/framework/core/global"
	"infini.sh/framework/core/util"
)

const (
	sentenceTransformersProviderID = "sentence-transformers"
	embeddingGemma2ModelID         = core.EmbeddingGemma2ModelID
)

// isSupportedEmbeddingDimensionForModel combines Coco's vector-schema sizes
// with model-specific Matryoshka support. In particular, EmbeddingGemma 2
// supports 128, 256, 512, and its native 768 dimensions, not every size in the
// generic schema.
func isSupportedEmbeddingDimensionForModel(modelName string, dimension int) bool {
	return core.IsSupportedEmbeddingDimensionForModel(modelName, dimension)
}

// fallbackSentenceTransformersModels keeps the first-start page useful when
// the optional local embedding service is not running yet. These are dense
// SentenceTransformer model identifiers, not hosted inference endpoints.
var fallbackSentenceTransformersModels = []core.Model{
	{Name: "sentence-transformers/all-MiniLM-L6-v2", Type: core.LLMTypeEmbedding, Dimension: 384},
	{Name: "sentence-transformers/all-mpnet-base-v2", Type: core.LLMTypeEmbedding, Dimension: 768},
	{Name: "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", Type: core.LLMTypeEmbedding, Dimension: 384},
	{Name: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", Type: core.LLMTypeEmbedding, Dimension: 384},
	{Name: embeddingGemma2ModelID, Type: core.LLMTypeEmbedding, Dimension: 512},
}

func sentenceTransformersBaseURL() string {
	endpoint := strings.TrimRight(os.Getenv("COCO_CODE_SEARCH_URL"), "/")
	if endpoint == "" {
		// This default is for a local process. Container deployments should set
		// COCO_CODE_SEARCH_URL to the code-search service's internal DNS name.
		endpoint = "http://127.0.0.1:8000"
	}
	if strings.HasSuffix(endpoint, "/v1") {
		return endpoint
	}
	return endpoint + "/v1"
}

func sentenceTransformersAPIKey() string {
	return os.Getenv("COCO_CODE_SEARCH_API_KEY")
}

// jsonTemplateValue escapes a string for use inside a JSON template value
// without adding a second pair of quotes.
func jsonTemplateValue(value string) string {
	encoded, _ := json.Marshal(value)
	if len(encoded) < 2 {
		return ""
	}
	return string(encoded[1 : len(encoded)-1])
}

func sentenceTransformersCatalogURL() string {
	endpoint := strings.TrimRight(os.Getenv("COCO_CODE_SEARCH_URL"), "/")
	if endpoint == "" {
		endpoint = "http://127.0.0.1:8000"
	}
	endpoint = strings.TrimSuffix(endpoint, "/v1")
	// Ask for the bounded Hub catalog as well as cached/offline models. The
	// code-search service falls back to its local catalog if Hub discovery is
	// unavailable, so first start remains usable without internet access.
	return endpoint + "/api/embedding-models?online=true&limit=1000"
}

// parseSetupModelProviders parses the POST/JSON documents in a setup template.
// Request markers are recognized only at the start of a line; a JSON string
// containing the word POST therefore cannot confuse the parser.
func parseSetupModelProviders(data []byte) ([]core.ModelProvider, error) {
	providers := make([]core.ModelProvider, 0)
	var body strings.Builder
	requestOpen := false
	requestLine := 0

	flush := func() error {
		if !requestOpen {
			return nil
		}
		requestOpen = false
		raw := strings.TrimSpace(body.String())
		body.Reset()
		if raw == "" {
			return fmt.Errorf("setup model provider near line %d has an empty body", requestLine)
		}

		decoder := json.NewDecoder(strings.NewReader(raw))
		var provider core.ModelProvider
		if err := decoder.Decode(&provider); err != nil {
			return fmt.Errorf("decode setup model provider near line %d: %w", requestLine, err)
		}
		var extra any
		if err := decoder.Decode(&extra); err != io.EOF {
			if err == nil {
				return fmt.Errorf("setup model provider near line %d contains multiple JSON values", requestLine)
			}
			return fmt.Errorf("decode setup model provider near line %d: %w", requestLine, err)
		}
		if provider.ID == "" {
			return fmt.Errorf("setup model provider near line %d has no id", requestLine)
		}
		providers = append(providers, provider)
		return nil
	}

	for index, line := range strings.Split(string(data), "\n") {
		lineNumber := index + 1
		trimmed := strings.TrimSpace(strings.TrimPrefix(line, "\ufeff"))
		if strings.HasPrefix(trimmed, "POST ") {
			if err := flush(); err != nil {
				return nil, err
			}
			requestOpen = true
			requestLine = lineNumber
			continue
		}
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "//") {
			continue
		}
		if requestOpen {
			body.WriteString(line)
			body.WriteByte('\n')
		}
	}
	if err := flush(); err != nil {
		return nil, err
	}
	if len(providers) == 0 {
		return nil, fmt.Errorf("setup model catalog contains no providers")
	}
	return providers, nil
}

// readSetupModelProviders reads the same built-in provider documents used to
// initialize a new server. This is important during first start: the normal
// model-provider search endpoint requires a login, but the setup page must be
// able to display choices before the administrator account exists.
func readSetupModelProviders(language string) ([]core.ModelProvider, error) {
	if language != "zh-CN" {
		language = "en-US"
	}
	filename := filepath.Join(global.Env().GetConfigDir(), "setup", language, "model_provider.tpl")
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("read setup model catalog: %w", err)
	}
	providers, err := parseSetupModelProviders(data)
	if err != nil {
		return nil, fmt.Errorf("parse setup model catalog: %w", err)
	}
	return providers, nil
}

func fetchSentenceTransformersModels(ctx context.Context) ([]core.Model, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, sentenceTransformersCatalogURL(), nil)
	if err != nil {
		return nil, err
	}
	client := &http.Client{Timeout: 8 * time.Second}
	response, err := client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("local embedding catalog returned HTTP %d", response.StatusCode)
	}

	var payload struct {
		Models []core.Model `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 4<<20)).Decode(&payload); err != nil {
		return nil, fmt.Errorf("decode local embedding catalog: %w", err)
	}
	if len(payload.Models) == 0 {
		return nil, fmt.Errorf("local embedding catalog is empty")
	}
	return payload.Models, nil
}

func localSentenceTransformersProvider(models []core.Model) core.ModelProvider {
	return core.ModelProvider{
		Name:        "Sentence Transformers (local)",
		APIType:     "openai",
		BaseURL:     sentenceTransformersBaseURL(),
		Enabled:     true,
		Builtin:     true,
		Description: "Run dense embedding models locally with Sentence Transformers. Models are cached on first use; no hosted embedding API is required.",
		Models:      models,
	}
}

func mergeSetupCatalog(providers []core.ModelProvider, localProvider core.ModelProvider) []core.ModelProvider {
	merged := make([]core.ModelProvider, 0, len(providers)+1)
	for _, provider := range providers {
		if provider.ID == sentenceTransformersProviderID {
			continue
		}
		// The catalog is public during first start. Never serialize stored
		// credentials, ownership metadata, or provider payloads.
		provider.APIKey = ""
		// Model selection only needs provider metadata. In particular, do not
		// expose stored endpoints: some providers may use private gateways.
		provider.BaseURL = ""
		provider.System = nil
		provider.Metadata = nil
		provider.Payload = nil
		merged = append(merged, provider)
	}
	localProvider.ID = sentenceTransformersProviderID
	localProvider.APIKey = ""
	// The UI only needs the provider ID and model metadata. Do not disclose
	// the service's internal network address to an unauthenticated caller.
	localProvider.BaseURL = ""
	localProvider.System = nil
	localProvider.Metadata = nil
	localProvider.Payload = nil
	merged = append(merged, localProvider)
	return merged
}

// setupModelCatalog returns built-in providers and the local Sentence
// Transformers catalog before authentication. The local service is optional;
// a fallback catalog is returned with a warning instead of blocking account
// setup when that service is offline.
func (h *APIHandler) setupModelCatalog(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	language := req.URL.Query().Get("language")
	providers, err := readSetupModelProviders(language)
	if err != nil {
		h.WriteError(w, err.Error(), http.StatusInternalServerError)
		return
	}

	localModels, catalogErr := fetchSentenceTransformersModels(req.Context())
	warning := ""
	if catalogErr != nil {
		localModels = append([]core.Model(nil), fallbackSentenceTransformersModels...)
		warning = "The local embedding service is unavailable; showing the offline model catalog. Start the local service to refresh all available models."
	} else {
		localModels = append([]core.Model(nil), localModels...)
	}
	localProvider := localSentenceTransformersProvider(localModels)
	providers = mergeSetupCatalog(providers, localProvider)

	output := util.MapStr{
		"providers":               providers,
		"local_embedding_models":  localModels,
		"local_runtime_available": catalogErr == nil,
		"catalog_warning":         warning,
	}
	h.WriteJSON(w, output, http.StatusOK)
}
