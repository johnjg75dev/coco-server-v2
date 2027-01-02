/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package system

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"golang.org/x/crypto/bcrypt"
	"infini.sh/framework/core/security"

	"infini.sh/coco/core"
	"infini.sh/coco/modules/common"
	httprouter "infini.sh/framework/core/api/router"
	"infini.sh/framework/core/elastic"
	"infini.sh/framework/core/env"
	"infini.sh/framework/core/global"
	"infini.sh/framework/core/kv"
	"infini.sh/framework/core/orm"
	"infini.sh/framework/core/pipeline"
	"infini.sh/framework/core/util"
	"infini.sh/framework/lib/fasthttp"
	"infini.sh/framework/lib/fasttemplate"
	elastic1 "infini.sh/framework/modules/elastic/common"
	"infini.sh/framework/plugins/replay"
)

type SetupConfig struct {
	Name         string                   `json:"name,omitempty"`
	Email        string                   `json:"email,omitempty"`
	Password     string                   `json:"password,omitempty"`
	Language     string                   `json:"language,omitempty"`
	DefaultModel *SetupDefaultModelConfig `json:"default_model,omitempty"`
}

// SetupDefaultModelConfig is the payload for the default-model setup API,
// which lets the user pick default language/vision/embedding models. Every
// selection is optional and the endpoint may be called multiple times; it
// does not affect the overall setup completion state.
type SetupDefaultModelConfig struct {
	LanguageModel  *SetupModelConfig `json:"language_model,omitempty"`
	VisionModel    *SetupModelConfig `json:"vision_model,omitempty"`
	EmbeddingModel *SetupModelConfig `json:"embedding_model,omitempty"`
}

// SetupModelConfig describes a single model selection in the setup wizard.
//
// Two independent dimensions:
//
//  1. Provider: ModelProvider.ID refers to an existing (builtin or previously
//     created) provider; otherwise ModelProvider's other fields define a new
//     custom provider to be created on the fly.
//
//  2. Model: exactly one of ModelID or Model must be set.
//     - ModelID picks an already-registered model on the provider (by name).
//     - Model defines a new model to add to the provider, including whether
//     it supports reasoning mode (Model.SupportReasoning, language models
//     only).
//
// APIToken is the provider-level API token; it is written to the provider
// regardless of which model dimension is used.
type SetupModelConfig struct {
	ModelProvider SetupModelProvider `json:"model_provider,omitempty"`

	ModelID string         `json:"model_id,omitempty"`
	Model   *SetupModelDef `json:"model,omitempty"`

	// Dimension optionally overrides the output vector size for an embedding
	// model. Zero preserves the provider's metadata/default.
	Dimension int `json:"dimension,omitempty"`

	APIToken string `json:"api_token,omitempty"`
}

// SetupModelDef defines a new model to be added to the selected provider.
type SetupModelDef struct {
	ID string `json:"id"`
	// Dimension is the output vector size for embedding models.
	Dimension int `json:"dimension,omitempty"`
	// SupportReasoning indicates whether this model is capable of reasoning
	// mode. Only meaningful for language models; ignored for vision /
	// embedding.
	SupportReasoning bool `json:"support_reasoning,omitempty"`
}

// SetupModelProvider is either a reference (ID only) to a builtin provider,
// or a full custom provider definition. The API token always travels at the
// SetupModelConfig level, not here.
type SetupModelProvider struct {
	ID string `json:"id,omitempty"`
	// ClientID is an optional idempotency key for a new custom provider. It
	// lets a retried first-start request update the provider created by its
	// earlier attempt instead of creating a duplicate. It is not a provider
	// reference and cannot be combined with ID.
	ClientID string `json:"client_id,omitempty"`

	/*
	 * Fields for a new provider
	 */
	Name        string `json:"name,omitempty"`
	Description string `json:"description,omitempty"`
	Icon        string `json:"icon,omitempty"`
	BaseURL     string `json:"base_url,omitempty"`
	APIType     string `json:"api_type,omitempty"` // "openai" or "ollama"
}

// setupCustomProviderID derives a stable storage ID from the setup owner and
// the opaque client key. Hashing keeps arbitrary client input out of ES document
// IDs while making retries deterministic within the same owner.
func setupCustomProviderID(ownerID, clientID string) string {
	digest := sha256.Sum256([]byte(ownerID + "\x00" + strings.TrimSpace(clientID)))
	return fmt.Sprintf("custom-%x", digest[:])
}

// SetupDoneKey marks server initialization as finished. Once present the
// setup wizard is considered complete and re-running it is rejected.
var SetupDoneKey = ".setup_done"

// SetupOwnerKey is a private, retry-only record for a partially completed
// first start. It contains a password hash, never the password itself. Keeping
// it lets a retry resume the same owner without allowing a public caller to
// replace an existing administrator account.
var SetupOwnerKey = ".setup_owner"

// setupInitializeMutex prevents concurrent public first-start requests from
// racing account creation and the retry record.
var setupInitializeMutex sync.Mutex

type setupOwnerState struct {
	OwnerID              string `json:"owner_id,omitempty"`
	Email                string `json:"email"`
	PasswordHash         string `json:"password_hash"`
	TemplatesInitialized bool   `json:"templates_initialized,omitempty"`
}

const (
	setupOwnerIDKey      = "setup_owner_id"
	setupDirectAccessKey = "setup_direct_access"
)

func readSetupOwnerState() (*setupOwnerState, error) {
	exists, err := kv.ExistsKey(core.DefaultSettingBucketKey, []byte(SetupOwnerKey))
	if err != nil {
		return nil, err
	}
	if !exists {
		return nil, nil
	}
	data, err := kv.GetValue(core.DefaultSettingBucketKey, []byte(SetupOwnerKey))
	if err != nil {
		return nil, err
	}
	state := &setupOwnerState{}
	if err := json.Unmarshal(data, state); err != nil {
		return nil, fmt.Errorf("decode setup owner state: %w", err)
	}
	if state.Email == "" || state.PasswordHash == "" {
		return nil, fmt.Errorf("setup owner state is incomplete")
	}
	return state, nil
}

func writeSetupOwnerState(state *setupOwnerState) error {
	data, err := json.Marshal(state)
	if err != nil {
		return err
	}
	return kv.AddValue(core.DefaultSettingBucketKey, []byte(SetupOwnerKey), data)
}

// isSetupDone reports whether server initialization has finished, and keeps
// the framework-level setup gate in sync.
func isSetupDone() bool {
	exists, err := kv.ExistsKey(core.DefaultSettingBucketKey, []byte(SetupDoneKey))
	done := exists || err != nil
	global.Env().EnableSetup(!done)
	return done
}

// setupInitialize runs the server initialization wizard: create the admin
// user and populate the bundled ES templates (model providers, assistants,
// MCP servers, roles, etc.). The done flag is only written after the ES
// refresh succeeds, so that a partial failure leaves the wizard re-runnable.
func (h *APIHandler) setupInitialize(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	setupInitializeMutex.Lock()
	defer setupInitializeMutex.Unlock()

	if isSetupDone() {
		panic("setup has already been completed")
	}

	input := SetupConfig{}
	if err := h.DecodeJSON(req, &input); err != nil {
		panic(err)
	}
	// Managed deployments receive their configuration from the operator. Do
	// not let the public first-start endpoint bypass that trust boundary by
	// writing providers with direct ORM access.
	if input.DefaultModel != nil && global.Env().SystemConfig.WebAppConfig.Security.Managed {
		h.WriteError(w, "default model setup is managed by the deployment operator", http.StatusForbidden)
		return
	}
	// Validate model selections before creating the account or writing any
	// setup templates. This keeps a malformed first-start request from leaving
	// a partially initialized server.
	if input.DefaultModel != nil {
		if err := validateDefaultModelConfig(input.DefaultModel); err != nil {
			h.WriteError(w, err.Error(), http.StatusBadRequest)
			return
		}
	}

	info := common.AppConfig()
	setupOwnerID := ""
	setupTemplatesInitialized := false

	if input.Name != "" {
		info.ServerInfo.Name = fmt.Sprintf("%s's Coco Server", input.Name)
	} else if info.ServerInfo.Name == "" {
		info.ServerInfo.Name = "My Coco Server"
	}

	if !global.Env().SystemConfig.WebAppConfig.Security.Managed {
		if strings.TrimSpace(input.Email) == "" {
			h.WriteError(w, "email can't be empty", http.StatusBadRequest)
			return
		}
		if !util.ValidateSecure(input.Password) {
			h.WriteError(w, "password does not meet the security requirements", http.StatusBadRequest)
			return
		}
		if info.ServerInfo.Endpoint == "" {
			var schema = "http"
			if req.TLS != nil {
				schema = "https"
			}
			info.ServerInfo.Endpoint = fmt.Sprintf("%s://%s", schema, req.Host)
		}

		auth := security.MustGetAuthenticationProvider(security.DefaultNativeAuthBackend)
		state, err := readSetupOwnerState()
		if err != nil {
			panic(err)
		}
		setupTemplatesInitialized = state != nil && state.TemplatesInitialized
		if state != nil {
			// A retry must prove knowledge of the credentials used for the
			// original attempt. This also prevents a public caller from taking
			// over an account left by an interrupted setup.
			if state.Email != input.Email || bcrypt.CompareHashAndPassword([]byte(state.PasswordHash), []byte(input.Password)) != nil {
				h.WriteError(w, "setup was started with different account credentials", http.StatusForbidden)
				return
			}
		} else {
			exists, existing, err := auth.GetUserByLogin(input.Email)
			if err != nil {
				panic(err)
			}
			if exists && existing != nil {
				h.WriteError(w, "an account with this email already exists; setup cannot replace it", http.StatusConflict)
				return
			}
			hash, err := bcrypt.GenerateFromPassword([]byte(input.Password), bcrypt.DefaultCost)
			if err != nil {
				panic(err)
			}
			state = &setupOwnerState{Email: input.Email, PasswordHash: string(hash)}
			// Persist the retry proof before the first write. If a later step
			// fails, the same credentials can resume without resetting a user.
			if err := writeSetupOwnerState(state); err != nil {
				panic(err)
			}
		}

		var user *security.UserAccount
		if state.OwnerID != "" {
			exists, byID, err := auth.GetUserByID(state.OwnerID)
			if err != nil {
				panic(err)
			}
			if exists {
				user = byID
			}
		}
		if user != nil && (user.Password == "" || bcrypt.CompareHashAndPassword([]byte(user.Password), []byte(input.Password)) != nil) {
			h.WriteError(w, "setup owner credentials have changed; restore the original account before retrying", http.StatusConflict)
			return
		}
		if user == nil {
			exists, existing, err := auth.GetUserByLogin(input.Email)
			if err != nil {
				panic(err)
			}
			if exists && existing != nil {
				if state.OwnerID != "" && existing.ID != state.OwnerID {
					h.WriteError(w, "setup owner account does not match the original owner", http.StatusConflict)
					return
				}
				if existing.Password == "" || bcrypt.CompareHashAndPassword([]byte(existing.Password), []byte(input.Password)) != nil {
					h.WriteError(w, "setup owner credentials have changed; restore the original account before retrying", http.StatusConflict)
					return
				}
				user = existing
			} else if state.OwnerID == "" {
				// Do not use force=true here: a public setup retry must never
				// overwrite an existing administrator's password or roles.
				user, err = auth.CreateUser(input.Name, input.Email, input.Password, false)
				if err != nil {
					panic(err)
				}
			} else {
				h.WriteError(w, "the original setup owner is missing; restore that account before retrying", http.StatusConflict)
				return
			}
		}
		if user == nil || user.ID == "" {
			panic("failed to init user")
		}
		if user.Email != "" && user.Email != input.Email {
			h.WriteError(w, "setup owner email does not match the original account", http.StatusConflict)
			return
		}
		if state.OwnerID != user.ID {
			state.OwnerID = user.ID
			if err := writeSetupOwnerState(state); err != nil {
				panic(err)
			}
		}
		setupOwnerID = user.ID

		// Initialize templates once. Replaying the POST documents on every
		// retry can overwrite a provider that an earlier attempt already
		// customized. If initialization itself was interrupted, the flag is
		// still false and the retry finishes the templates before applying
		// any default-model selections.
		if !setupTemplatesInitialized {
			if err := h.initializeSetupTemplates(user.ID, input, info.ServerInfo.Endpoint); err != nil {
				panic(err)
			}
			state.TemplatesInitialized = true
			if err := writeSetupOwnerState(state); err != nil {
				panic(err)
			}
			setupTemplatesInitialized = true
		}
	}

	// Force ES to refresh so that the documents written above are visible to
	// the very next request — the default-model setup API needs to list the
	// freshly inserted model providers via _search.
	if err := refreshSetupIndices(); err != nil {
		panic(fmt.Errorf("refresh setup indices: %w", err))
	}

	// The first-start form submits account and model defaults together. Apply
	// the model selections while setup is still public, before marking setup as
	// complete; the existing authenticated endpoint remains available for
	// later changes from the settings page.
	if input.DefaultModel != nil {
		if err := h.applySetupDefaultModelsWithAccess(req, input.DefaultModel, &info, true, setupOwnerID); err != nil {
			panic(fmt.Errorf("apply first-start default models: %w", err))
		}
		if err := refreshModelProviderIndex(); err != nil {
			panic(fmt.Errorf("refresh first-start model providers: %w", err))
		}
	}

	//save app config
	common.SetAppConfig(&info)

	// Mark setup as done last so partial failures above leave the wizard
	// re-runnable.
	if err := kv.AddValue(core.DefaultSettingBucketKey, []byte(SetupDoneKey), []byte(time.Now().String())); err != nil {
		panic(err)
	}
	// The done flag is authoritative. Remove the retry record only after it
	// is durable; a failure here must not make a completed setup re-runnable.
	if !global.Env().SystemConfig.WebAppConfig.Security.Managed {
		_ = kv.DeleteKey(core.DefaultSettingBucketKey, []byte(SetupOwnerKey))
	}
	isSetupDone()

	h.WriteAckOKJSON(w)
}

// setupInitializeDefaultModel persists the user's default model selections
// (language/vision/embedding).
//
// NOTE: on the UI the initialization wizard is presented as two steps, but in
// the backend "initialization" is a single step (setupInitialize) — this
// endpoint is an independent default-model setter that does NOT affect the
// overall setup completion state and may be called repeatedly. Keep this UI
// vs. backend mismatch in mind when wiring the wizard.
func (h *APIHandler) setupInitializeDefaultModel(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	input := SetupDefaultModelConfig{}
	if err := h.DecodeJSON(req, &input); err != nil {
		panic(err)
	}

	// Validate the payload before doing any persistence
	if err := validateDefaultModelConfig(&input); err != nil {
		h.WriteError(w, err.Error(), http.StatusBadRequest)
		return
	}

	info := common.AppConfig()

	if err := h.applySetupDefaultModels(req, &input, &info); err != nil {
		panic(err)
	}

	// Refresh model-provider index so that any provider just created/updated
	// is immediately visible to subsequent reads.
	if err := refreshModelProviderIndex(); err != nil {
		panic(fmt.Errorf("refresh model-provider index: %w", err))
	}

	common.SetAppConfig(&info)

	h.WriteAckOKJSON(w)
}

// refreshSetupIndices forces an ES refresh on every coco-prefixed index so
// setup's bulk writes are searchable to subsequent reads.
func refreshSetupIndices() error {
	prefix := setupIndexPrefix()
	esClient := elastic.GetClient(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	return esClient.Refresh(prefix + "*")
}

// refreshModelProviderIndex forces an ES refresh on the model-provider index
// after default-model setup writes provider documents.
func refreshModelProviderIndex() error {
	prefix := setupIndexPrefix()
	esClient := elastic.GetClient(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	return esClient.Refresh(prefix + "model-provider" + common.GetSchemaSuffix())
}

// setupIndexPrefix returns the configured ES index prefix, defaulting to
// "coco_" when none is set.
func setupIndexPrefix() string {
	cfg := elastic1.ORMConfig{}
	exist, err := env.ParseConfig("elastic.orm", &cfg)
	if exist && err != nil && global.Env().SystemConfig.Configs.PanicOnConfigError {
		panic(err)
	}
	if cfg.IndexPrefix == "" {
		return "coco_"
	}
	return cfg.IndexPrefix
}

func (h *APIHandler) initializeConnector() error {
	var dsl []byte
	baseDir := path.Join(global.Env().GetConfigDir(), "setup")
	dslTplFile := filepath.Join(baseDir, "connector.tpl")
	dsl, err := util.FileGetContent(dslTplFile)
	if err != nil {
		return err
	}
	if len(dsl) == 0 {
		return fmt.Errorf("got empty template [%s]", dslTplFile)
	}

	var tpl *fasttemplate.Template
	tpl, err = fasttemplate.NewTemplate(string(dsl), "$[[", "]]")
	cfg1 := elastic1.ORMConfig{}
	exist, err := env.ParseConfig("elastic.orm", &cfg1)
	if exist && err != nil && global.Env().SystemConfig.Configs.PanicOnConfigError {
		panic(err)
	}

	if cfg1.IndexPrefix == "" {
		cfg1.IndexPrefix = "coco_"
	}
	esClient := elastic.GetClient(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	var docType = "_doc"
	version := esClient.GetVersion()
	if v := esClient.GetMajorVersion(); v > 0 && v < 7 && version.Distribution == elastic.Elasticsearch {
		docType = "doc"
	}
	output := tpl.ExecuteFuncString(func(w io.Writer, tag string) (int, error) {
		switch tag {
		case "SETUP_INDEX_PREFIX":
			return w.Write([]byte(cfg1.IndexPrefix))
		case "SETUP_DOC_TYPE":
			return w.Write([]byte(docType))
		}
		//ignore unresolved variable
		return w.Write([]byte("$[[" + tag + "]]"))
	})
	br := bytes.NewReader([]byte(output))
	scanner := bufio.NewScanner(br)
	scanner.Buffer(make([]byte, 10*1024*1024), 10*1024*1024)
	scanner.Split(bufio.ScanLines)
	var lines []string
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}

	var setupHTTPPool = fasthttp.NewRequestResponsePool("setup")
	req := setupHTTPPool.AcquireRequest()
	res := setupHTTPPool.AcquireResponse()

	defer setupHTTPPool.ReleaseRequest(req)
	defer setupHTTPPool.ReleaseResponse(res)
	esConfig := elastic.GetConfig(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	var endpoint = esConfig.Endpoint
	if endpoint == "" && len(esConfig.Endpoints) > 0 {
		endpoint = esConfig.Endpoints[0]
	}
	parts := strings.Split(endpoint, "://")
	if len(parts) != 2 {
		return fmt.Errorf("invalid elasticsearch endpoint [%s]", endpoint)
	}
	var (
		username = ""
		password = ""
	)
	if esConfig.BasicAuth != nil {
		username = esConfig.BasicAuth.Username
		password = esConfig.BasicAuth.Password.Get()
	}

	_, err, _ = replay.ReplayLines(req, res, pipeline.AcquireContext(pipeline.PipelineConfigV2{}), lines, parts[0], parts[1], username, password)
	return err
}

func (h *APIHandler) initializeSetupTemplates(userID string, setupCfg SetupConfig, serverEndpoint string) error {
	if setupCfg.Language != "en-US" {
		setupCfg.Language = "zh-CN"
	}
	baseDir := path.Join(global.Env().GetConfigDir(), "setup", setupCfg.Language)
	cfg1 := elastic1.ORMConfig{}
	exist, err := env.ParseConfig("elastic.orm", &cfg1)
	if exist && err != nil && global.Env().SystemConfig.Configs.PanicOnConfigError {
		panic(err)
	}

	if cfg1.IndexPrefix == "" {
		cfg1.IndexPrefix = "coco_"
	}
	esClient := elastic.GetClient(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	var docType = "_doc"
	version := esClient.GetVersion()
	if v := esClient.GetMajorVersion(); v > 0 && v < 7 && version.Distribution == elastic.Elasticsearch {
		docType = "doc"
	}
	return filepath.Walk(baseDir, func(path string, info fs.FileInfo, err error) error {
		if err != nil {
			return fmt.Errorf("error accessing path %s: %v", path, err)
		}
		if info.IsDir() {
			return nil
		}
		// skip file which is not template file
		if !strings.HasSuffix(path, ".tpl") {
			return nil
		}
		return h.initializeTemplate(userID, path, cfg1.IndexPrefix, docType, &setupCfg, serverEndpoint)
	})
}

func (h *APIHandler) initializeTemplate(userID string, dslTplFile string, indexPrefix string, docType string, setupCfg *SetupConfig, serverEndpoint string) error {
	dsl, err := util.FileGetContent(dslTplFile)
	if err != nil {
		return err
	}
	if len(dsl) == 0 {
		return fmt.Errorf("got empty template [%s]", dslTplFile)
	}

	var tpl *fasttemplate.Template
	tpl, err = fasttemplate.NewTemplate(string(dsl), "$[[", "]]")

	if tpl == nil {
		panic("invalid template file")
	}

	output := tpl.ExecuteFuncString(func(w io.Writer, tag string) (int, error) {
		switch tag {
		case "SETUP_OWNER_ID":
			return w.Write([]byte(userID))
		case "SETUP_INDEX_PREFIX":
			return w.Write([]byte(indexPrefix))
		case "SETUP_SCHEMA_VER":
			return w.Write([]byte(common.GetSchemaSuffix()))
		case "SETUP_DOC_TYPE":
			return w.Write([]byte(docType))
		case "SETUP_SERVER_ENDPOINT":
			return w.Write([]byte(serverEndpoint))
		case "SETUP_SENTENCE_TRANSFORMERS_ENDPOINT":
			return w.Write([]byte(jsonTemplateValue(sentenceTransformersBaseURL())))
		case "SETUP_SENTENCE_TRANSFORMERS_API_KEY":
			return w.Write([]byte(jsonTemplateValue(sentenceTransformersAPIKey())))
		}
		//ignore unresolved variable
		return w.Write([]byte("$[[" + tag + "]]"))
	})
	br := bytes.NewReader([]byte(output))
	scanner := bufio.NewScanner(br)
	scanner.Buffer(make([]byte, 10*1024*1024), 10*1024*1024)
	scanner.Split(bufio.ScanLines)
	var lines []string
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}

	var setupHTTPPool = fasthttp.NewRequestResponsePool("setup")
	req := setupHTTPPool.AcquireRequest()
	res := setupHTTPPool.AcquireResponse()

	defer setupHTTPPool.ReleaseRequest(req)
	defer setupHTTPPool.ReleaseResponse(res)
	esConfig := elastic.GetConfig(global.MustLookupString(elastic.GlobalSystemElasticsearchID))
	var endpoint = esConfig.Endpoint
	if endpoint == "" && len(esConfig.Endpoints) > 0 {
		endpoint = esConfig.Endpoints[0]
	}
	parts := strings.Split(endpoint, "://")
	if len(parts) != 2 {
		return fmt.Errorf("invalid elasticsearch endpoint [%s]", endpoint)
	}
	var (
		username = ""
		password = ""
	)
	if esConfig.BasicAuth != nil {
		username = esConfig.BasicAuth.Username
		password = esConfig.BasicAuth.Password.Get()
	}

	_, err, _ = replay.ReplayLines(req, res, pipeline.AcquireContext(pipeline.PipelineConfigV2{}), lines, parts[0], parts[1], username, password)
	return err
}

// applySetupDefaultModels sets the server's default language/vision/embedding
// models.
//
// Detailed procedures: for each provided selection the function:
//
//  1. Resolves the model provider — either an existing one (builtin or
//     previously created, identified by ModelProvider.ID) or a brand-new
//     custom provider (described by ModelProvider's other fields).
//
//  2. For an existing provider, updates the API key and, if the caller also
//     supplies a model definition (Model field), upserts that model into the
//     provider's model list with the correct LLM type and SupportReasoning
//     flag. Alternatively the caller may reference an already-registered
//     model on the provider by name (ModelID field) without touching the
//     model list.
//
//  3. For a new custom provider, creates the provider and registers the
//     supplied model definition as its first entry.
//
//  4. Records a ModelId{ProviderID, ModelName} in info.DefaultModel so the
//     settings persistence layer picks it up.
//
// Skipped silently when input has no model selections at all.
func (h *APIHandler) applySetupDefaultModels(req *http.Request, input *SetupDefaultModelConfig, info *core.Config) error {
	return h.applySetupDefaultModelsWithAccess(req, input, info, false, "")
}

func (h *APIHandler) applySetupDefaultModelsWithAccess(req *http.Request, input *SetupDefaultModelConfig, info *core.Config, directAccess bool, ownerID string) error {
	if input == nil {
		return fmt.Errorf("default model configuration is required")
	}
	if directAccess && ownerID == "" {
		return fmt.Errorf("first-start model setup requires an owner")
	}
	if input.LanguageModel == nil && input.VisionModel == nil && input.EmbeddingModel == nil {
		return nil
	}

	ctx := orm.NewContextWithParent(req.Context())
	if directAccess {
		// This context is used only by the public first-start setup endpoint.
		// The authenticated default-model endpoint keeps the normal ORM checks.
		ctx.DirectAccess()
		ctx.Set(setupDirectAccessKey, true)
	}
	if ownerID != "" {
		ctx.Set(setupOwnerIDKey, ownerID)
	}
	ctx.Refresh = orm.WaitForRefresh

	resolve := func(m *SetupModelConfig, llmType core.LLMType) (*core.ModelId, error) {
		if m == nil {
			return nil, nil
		}
		providerID, modelName, err := ensureSetupModelProvider(ctx, m, llmType)
		if err != nil {
			return nil, err
		}
		dimension := m.Dimension
		if dimension == 0 && m.Model != nil {
			dimension = m.Model.Dimension
		}
		return &core.ModelId{ProviderID: providerID, ID: modelName, Dimension: dimension}, nil
	}

	languageRef, err := resolve(input.LanguageModel, core.LLMTypeLanguage)
	if err != nil {
		return fmt.Errorf("apply language model: %w", err)
	}
	visionRef, err := resolve(input.VisionModel, core.LLMTypeVision)
	if err != nil {
		return fmt.Errorf("apply vision model: %w", err)
	}
	embeddingRef, err := resolve(input.EmbeddingModel, core.LLMTypeEmbedding)
	if err != nil {
		return fmt.Errorf("apply embedding model: %w", err)
	}

	if info.DefaultModel == nil {
		info.DefaultModel = &core.DefaultModel{}
	}
	if languageRef != nil {
		info.DefaultModel.LanguageModel = languageRef
	}
	if visionRef != nil {
		info.DefaultModel.VisionModel = visionRef
	}
	if embeddingRef != nil {
		info.DefaultModel.EmbeddingModel = embeddingRef
	}
	return nil
}

// validateDefaultModelConfig validates the default-model setup payload. Rules:
//  1. Exactly one of model_id or model must be set per selection.
//  2. When model is set, model.id is required.
//  3. support_reasoning is only valid on language model selections; it is
//     rejected for vision and embedding models.
//  4. A custom provider (ModelProvider.ID is empty) must use the model field
//     to define a new model — model_id is not allowed because there are no
//     pre-registered models to reference on a provider that does not exist yet.
//  5. When multiple selections reference the same builtin provider (matched by
//     ModelProvider.ID), they must all carry the same api_token.
func validateDefaultModelConfig(input *SetupDefaultModelConfig) error {
	if input == nil {
		return fmt.Errorf("default model configuration is required")
	}
	type roleEntry struct {
		name   string
		cfg    *SetupModelConfig
		isLang bool
	}
	roles := []roleEntry{
		{"language_model", input.LanguageModel, true},
		{"vision_model", input.VisionModel, false},
		{"embedding_model", input.EmbeddingModel, false},
	}

	type seenProvider struct {
		role  string
		token string
	}
	seenProviders := map[string]seenProvider{}

	for _, r := range roles {
		if r.cfg == nil {
			continue
		}
		hasID := strings.TrimSpace(r.cfg.ModelID) != ""
		hasModel := r.cfg.Model != nil
		providerID := strings.TrimSpace(r.cfg.ModelProvider.ID)
		clientID := strings.TrimSpace(r.cfg.ModelProvider.ClientID)
		modelName := strings.TrimSpace(r.cfg.ModelID)
		if hasModel {
			modelName = strings.TrimSpace(r.cfg.Model.ID)
		}

		if providerID != "" && clientID != "" {
			return fmt.Errorf("%s: client_id cannot be combined with an existing provider id", r.name)
		}
		if len(clientID) > 200 {
			return fmt.Errorf("%s: client_id is too long", r.name)
		}

		if r.cfg.Dimension != 0 && r.name != "embedding_model" {
			return fmt.Errorf("%s: dimension is only valid for embedding models", r.name)
		}
		if r.cfg.Dimension != 0 && !isSupportedEmbeddingDimensionForModel(modelName, r.cfg.Dimension) {
			return fmt.Errorf("%s: unsupported embedding dimension %d for model %s", r.name, r.cfg.Dimension, modelName)
		}
		if hasModel && r.cfg.Model.Dimension != 0 {
			if r.name != "embedding_model" || !isSupportedEmbeddingDimensionForModel(modelName, r.cfg.Model.Dimension) {
				return fmt.Errorf("%s: invalid embedding dimension %d", r.name, r.cfg.Model.Dimension)
			}
			if r.cfg.Dimension != 0 && r.cfg.Dimension != r.cfg.Model.Dimension {
				return fmt.Errorf("%s: conflicting model dimension values", r.name)
			}
		}

		// Rule 1
		if hasID == hasModel {
			return fmt.Errorf("%s: exactly one of model_id or model must be set", r.name)
		}
		if hasModel {
			// Rule 2
			if strings.TrimSpace(r.cfg.Model.ID) == "" {
				return fmt.Errorf("%s: model.id is required", r.name)
			}
			// Rule 3
			if !r.isLang && r.cfg.Model.SupportReasoning {
				return fmt.Errorf("%s: support_reasoning is only valid for language models", r.name)
			}
		}
		// Rule 4
		if providerID == "" && hasID {
			return fmt.Errorf("%s: model_id cannot be used with a custom provider; use model instead", r.name)
		}
		if providerID == "" {
			if strings.TrimSpace(r.cfg.ModelProvider.Name) == "" || strings.TrimSpace(r.cfg.ModelProvider.APIType) == "" {
				return fmt.Errorf("%s: custom provider requires name and api_type", r.name)
			}
		} else if providerID == sentenceTransformersProviderID && r.name != "embedding_model" {
			return fmt.Errorf("%s: the local Sentence Transformers provider only supports embedding models", r.name)
		}
		// Rule 5. Custom providers use their idempotency key so repeated
		// selections cannot disagree about the provider-level token.
		providerKey := providerID
		if providerKey == "" && clientID != "" {
			providerKey = "client:" + clientID
		}
		if providerKey != "" {
			if prev, ok := seenProviders[providerKey]; ok {
				// An omitted token means "preserve the stored secret". It is
				// therefore compatible with a token supplied for another role;
				// two different non-empty tokens are still ambiguous.
				if prev.token != "" && r.cfg.APIToken != "" && prev.token != r.cfg.APIToken {
					return fmt.Errorf(
						"conflicting api_token for the same model provider used by %s and %s",
						prev.role, r.name,
					)
				}
				if prev.token == "" && r.cfg.APIToken != "" {
					seenProviders[providerKey] = seenProvider{role: r.name, token: r.cfg.APIToken}
				}
			} else {
				seenProviders[providerKey] = seenProvider{role: r.name, token: r.cfg.APIToken}
			}
		}
	}
	return nil
}

// ensureSetupModelProvider creates or updates the underlying model provider for
// a single setup-wizard model selection and returns (providerID, modelName).
// llmType identifies the role the selection plays so that any newly added
// model carries the correct Type when written to ES.
func ensureSetupModelProvider(ctx *orm.Context, m *SetupModelConfig, llmType core.LLMType) (string, string, error) {
	if ctx == nil {
		return "", "", fmt.Errorf("model provider setup context is required")
	}
	if m == nil {
		return "", "", fmt.Errorf("model selection is required")
	}
	sp := m.ModelProvider
	sp.ID = strings.TrimSpace(sp.ID)
	clientID := strings.TrimSpace(sp.ClientID)
	if sp.ID != "" && clientID != "" {
		return "", "", fmt.Errorf("client_id cannot be combined with an existing provider id")
	}
	if len(clientID) > 200 {
		return "", "", fmt.Errorf("client_id is too long")
	}

	// A direct-access context is only valid for the owner created by the
	// current first-start request. Never use it to update another tenant's
	// provider, including when setup is retried after a partial failure.
	directAccess, _ := ctx.Get(setupDirectAccessKey).(bool)
	ownerID, _ := ctx.Get(setupOwnerIDKey).(string)
	if directAccess && ownerID == "" {
		return "", "", fmt.Errorf("first-start model setup requires an owner")
	}

	customProviderID := ""
	if sp.ID == "" && clientID != "" {
		customProviderID = setupCustomProviderID(ownerID, clientID)
		sp.ID = customProviderID
	}

	modelName := strings.TrimSpace(m.ModelID)
	if m.Model != nil {
		modelName = strings.TrimSpace(m.Model.ID)
	}
	if modelName == "" {
		return "", "", fmt.Errorf("model id is required")
	}
	var modelDef *SetupModelDef
	if m.Model != nil {
		definition := *m.Model
		definition.ID = modelName
		modelDef = &definition
	}

	dimension := m.Dimension
	if dimension == 0 && modelDef != nil {
		dimension = modelDef.Dimension
	}
	if dimension != 0 && (llmType != core.LLMTypeEmbedding || !isSupportedEmbeddingDimensionForModel(modelName, dimension)) {
		return "", "", fmt.Errorf("invalid embedding dimension %d for model [%s]", dimension, modelName)
	}
	if modelDef != nil && m.Dimension != 0 && modelDef.Dimension != 0 && m.Dimension != modelDef.Dimension {
		return "", "", fmt.Errorf("conflicting model dimension values for model [%s]", modelName)
	}
	if modelDef != nil && llmType != core.LLMTypeLanguage && modelDef.SupportReasoning {
		return "", "", fmt.Errorf("support_reasoning is only valid for language models")
	}
	if sp.ID == sentenceTransformersProviderID && llmType != core.LLMTypeEmbedding {
		return "", "", fmt.Errorf("the local Sentence Transformers provider only supports embedding models")
	}

	// Existing provider (builtin or previously created): update API key,
	// optionally appending a freshly defined model.
	if sp.ID != "" {
		provider := core.ModelProvider{}
		provider.ID = sp.ID
		// Keep system fields so the public first-start path can enforce
		// ownership instead of mistaking an ownerless provider for its own.
		exists, err := orm.GetWithSystemFields(ctx, &provider)
		if err != nil {
			return "", "", err
		}
		if !exists {
			if customProviderID != "" {
				providerID, err := createCustomSetupProvider(ctx, sp, modelName, modelDef, llmType, dimension, m.APIToken, ownerID, customProviderID)
				if err != nil {
					return "", "", err
				}
				return providerID, modelName, nil
			}
			if sp.ID != sentenceTransformersProviderID {
				return "", "", fmt.Errorf("model provider [%s] not found", sp.ID)
			}
			// The local provider is built from server-side configuration, never
			// from the public catalog (which intentionally hides its URL/key).
			provider = localSentenceTransformersProvider(append([]core.Model(nil), fallbackSentenceTransformersModels...))
			provider.ID = sentenceTransformersProviderID
			provider.APIKey = sentenceTransformersAPIKey()
			if ownerID != "" {
				provider.SetOwnerID(ownerID)
			}
			if m.APIToken != "" {
				provider.APIKey = m.APIToken
			}
			if modelDef != nil {
				upsertProviderModelWithDimension(&provider, *modelDef, llmType, dimension)
			} else {
				found := false
				for i := range provider.Models {
					if provider.Models[i].Name == modelName {
						if provider.Models[i].Type != "" && provider.Models[i].Type != llmType {
							return "", "", fmt.Errorf("model [%s] has type %s, not %s", modelName, provider.Models[i].Type, llmType)
						}
						if dimension > 0 {
							provider.Models[i].Dimension = dimension
						}
						found = true
						break
					}
				}
				if !found {
					if dimension == 0 {
						return "", "", fmt.Errorf("local model [%s] has no known dimension; provide one", modelName)
					}
					provider.Models = append(provider.Models, core.Model{Name: modelName, Type: llmType, Dimension: dimension})
				}
			}
			if err := provider.ValidateModels(); err != nil {
				return "", "", err
			}
			if err := orm.Create(ctx, &provider); err != nil {
				return "", "", err
			}
			common.GeneralObjectCache.Delete(common.ModelProviderCachePrimary, provider.ID)
			return provider.ID, modelName, nil
		}
		if customProviderID != "" {
			if strings.TrimSpace(sp.Name) == "" || strings.TrimSpace(sp.APIType) == "" {
				return "", "", fmt.Errorf("custom model provider requires name and api_type")
			}
			// A retry may correct fields from the interrupted attempt. Update
			// only the idempotently identified custom provider, never a builtin
			// or another owner's provider.
			provider.Name = sp.Name
			provider.Description = sp.Description
			provider.Icon = sp.Icon
			provider.BaseURL = sp.BaseURL
			provider.APIType = sp.APIType
			provider.Builtin = false
		}
		if directAccess && provider.GetOwnerID() != ownerID {
			return "", "", fmt.Errorf("model provider [%s] does not belong to the setup owner", sp.ID)
		}
		// An omitted token means "keep the existing secret". In particular,
		// selecting a local model must not erase COCO_CODE_SEARCH_API_KEY.
		if m.APIToken != "" {
			provider.APIKey = m.APIToken
		}
		provider.Enabled = true
		if modelDef != nil {
			upsertProviderModelWithDimension(&provider, *modelDef, llmType, dimension)
		} else {
			found := false
			for i := range provider.Models {
				if provider.Models[i].Name != modelName {
					continue
				}
				found = true
				if provider.Models[i].Type != "" && provider.Models[i].Type != llmType {
					return "", "", fmt.Errorf("model [%s] on provider [%s] has type %s, not %s", modelName, sp.ID, provider.Models[i].Type, llmType)
				}
				if dimension > 0 {
					provider.Models[i].Dimension = dimension
				}
				break
			}
			if !found {
				// Hub discovery can return a model that is not yet in the
				// persisted local provider. An explicit dimension is enough to
				// register that dense local model safely.
				if sp.ID == sentenceTransformersProviderID && llmType == core.LLMTypeEmbedding && dimension > 0 {
					provider.Models = append(provider.Models, core.Model{Name: modelName, Type: llmType, Dimension: dimension})
				} else {
					return "", "", fmt.Errorf("model [%s] not found on provider [%s]; provide a model definition", modelName, sp.ID)
				}
			}
		}
		if err := provider.ValidateModels(); err != nil {
			return "", "", err
		}
		if err := orm.Update(ctx, &provider); err != nil {
			return "", "", err
		}
		common.GeneralObjectCache.Delete(common.ModelProviderCachePrimary, provider.ID)
		return provider.ID, modelName, nil
	}

	// Custom provider without an idempotency key retains the original
	// create-new behavior for API compatibility. The setup UI supplies a key
	// so interrupted first-start requests can resume the same provider.
	providerID, err := createCustomSetupProvider(ctx, sp, modelName, modelDef, llmType, dimension, m.APIToken, ownerID, "")
	if err != nil {
		return "", "", err
	}
	return providerID, modelName, nil
}

// createCustomSetupProvider validates and persists a new custom provider. An
// explicit providerID is used only for an idempotency-key retry; otherwise the
// ORM generates the ID as before.
func createCustomSetupProvider(ctx *orm.Context, sp SetupModelProvider, modelName string, modelDef *SetupModelDef, llmType core.LLMType, dimension int, apiToken, ownerID, providerID string) (string, error) {
	if strings.TrimSpace(sp.Name) == "" || strings.TrimSpace(sp.APIType) == "" {
		return "", fmt.Errorf("custom model provider requires name and api_type")
	}
	provider := &core.ModelProvider{
		Name:        sp.Name,
		Description: sp.Description,
		Icon:        sp.Icon,
		BaseURL:     sp.BaseURL,
		APIType:     sp.APIType,
		APIKey:      apiToken,
		Enabled:     true,
		Builtin:     false,
	}
	provider.ID = providerID
	provider.Models = []core.Model{newProviderModelWithDimension(modelName, modelDef, llmType, dimension)}
	if ownerID != "" {
		provider.SetOwnerID(ownerID)
	}
	if err := provider.ValidateModels(); err != nil {
		return "", err
	}
	if err := orm.Create(ctx, provider); err != nil {
		return "", err
	}
	common.GeneralObjectCache.Delete(common.ModelProviderCachePrimary, provider.ID)
	return provider.ID, nil
}

// newProviderModel builds a Model for an ES write, carrying the role's
// LLM type and (when provided) the SupportReasoning flag.
func newProviderModel(name string, def *SetupModelDef, llmType core.LLMType) core.Model {
	return newProviderModelWithDimension(name, def, llmType, 0)
}

func newProviderModelWithDimension(name string, def *SetupModelDef, llmType core.LLMType, dimension int) core.Model {
	m := core.Model{Name: name, Type: llmType, Dimension: dimension}
	if def != nil {
		m.SupportReasoning = def.SupportReasoning
		if m.Dimension == 0 {
			m.Dimension = def.Dimension
		}
	}
	return m
}

// upsertProviderModel adds the freshly-defined model to provider.Models, or
// updates the matching entry in place when one with the same name already
// exists.
func upsertProviderModel(provider *core.ModelProvider, def SetupModelDef, llmType core.LLMType) {
	upsertProviderModelWithDimension(provider, def, llmType, 0)
}

func upsertProviderModelWithDimension(provider *core.ModelProvider, def SetupModelDef, llmType core.LLMType, dimension int) {
	for i := range provider.Models {
		if provider.Models[i].Name == def.ID {
			provider.Models[i].Type = llmType
			provider.Models[i].SupportReasoning = def.SupportReasoning
			if dimension > 0 {
				provider.Models[i].Dimension = dimension
			} else if def.Dimension > 0 {
				provider.Models[i].Dimension = def.Dimension
			}
			return
		}
	}
	provider.Models = append(provider.Models, newProviderModelWithDimension(def.ID, &def, llmType, dimension))
}
