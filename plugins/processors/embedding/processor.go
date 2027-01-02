/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package embedding

import (
	"context"
	"fmt"

	log "github.com/cihub/seelog"
	"github.com/tmc/langchaingo/embeddings"
	"infini.sh/coco/core"
	"infini.sh/coco/modules/assistant/langchain"
	"infini.sh/coco/modules/common"
	llmmodule "infini.sh/coco/modules/llm"
	"infini.sh/framework/core/config"
	"infini.sh/framework/core/errors"
	"infini.sh/framework/core/global"
	"infini.sh/framework/core/param"
	"infini.sh/framework/core/pipeline"
	"infini.sh/framework/core/queue"
	"infini.sh/framework/core/util"
)

const ProcessorName = "document_embedding"

type Config struct {
	MessageField    param.ParaKey      `config:"message_field"`
	OutputQueue     *queue.QueueConfig `config:"output_queue"`
	ModelProviderID string             `config:"model_provider"`
	ModelName       string             `config:"model"`
}

type DocumentEmbeddingProcessor struct {
	config      *Config
	outputQueue *queue.QueueConfig
}

func init() {
	pipeline.RegisterProcessorPlugin(ProcessorName, New)
}

func New(c *config.Config) (pipeline.Processor, error) {
	cfg := Config{MessageField: core.PipelineContextDocuments}

	if err := c.Unpack(&cfg); err != nil {
		log.Error(err)
		return nil, fmt.Errorf("failed to unpack the configuration of %s processor: %s", ProcessorName, err)
	}

	/*
		Validate configuration
	*/
	if cfg.MessageField == "" {
		cfg.MessageField = core.PipelineContextDocuments
	}

	processor := DocumentEmbeddingProcessor{config: &cfg}

	if cfg.OutputQueue != nil {
		processor.outputQueue = queue.SmartGetOrInitConfig(cfg.OutputQueue)
	}

	return &processor, nil
}

func (processor *DocumentEmbeddingProcessor) Name() string {
	return ProcessorName
}

func (processor *DocumentEmbeddingProcessor) Process(ctx *pipeline.Context) error {
	obj := ctx.Get(processor.config.MessageField)

	if obj == nil {
		log.Warnf("processor [%s] receives an empty pipeline context", processor.Name())
		return nil
	}

	messages, ok := obj.([]queue.Message)
	if !ok {
		log.Warnf("processor [%s] context value is not []queue.Message", processor.Name())
		return nil
	}
	if global.Env().IsDebug {
		log.Tracef("processor [%s] get %v messages from context", processor.Name(), len(messages))
	}

	if len(messages) == 0 {
		return nil
	}

	// Track which documents have been enqueued
	enqueued := make(map[int]bool)

	for i := range messages {
		// Check shutdown before processing each document
		if global.ShuttingDown() {
			log.Debugf("[%s] shutting down, skipping remaining %d documents", processor.Name(), len(messages)-i)
			return errors.New("shutting down")
		}

		docBytes := messages[i].Data
		doc := core.Document{}
		err := util.FromJSONBytes(docBytes, &doc)
		if err != nil {
			log.Errorf("processor [%s] failed to deserialize document: %s", processor.Name(), err)
			continue
		}

		modified, errs := generateEmbedding(ctx.Context, &doc, processor.config)
		/* Log out the corresponding state */
		if len(errs) != 0 {
			// generateEmbedding commits changes atomically. On error, modified is
			// always false and the original message below is forwarded unchanged.
			log.Errorf("processor [%s] failed to generate embeddings for document [%s/%s] due to error [%v]", processor.Name(), doc.Title, doc.ID, errs)
		} else {
			if modified {
				log.Infof("processor [%s] embeddings of document [%s/%s] generated", processor.Name(), doc.Title, doc.ID)
			} else {
				log.Infof("processor [%s] skipped document [%s/%s]", processor.Name(), doc.Title, doc.ID)
			}
		}

		if modified {
			// Update messages[i].Data if doc gets modified
			messages[i].Data = util.MustToJSONBytes(doc)

			// Enqueue immediately after processing
			if processor.outputQueue != nil {
				if err := queue.Push(processor.outputQueue, messages[i].Data); err != nil {
					log.Errorf("processor [%s] failed to push document [%s/%s] to output queue: %v", processor.Name(), doc.Title, doc.ID, err)
				} else {
					enqueued[i] = true
				}
			}
		}
	}

	// Enqueue any documents that were skipped (not enqueued during processing)
	if processor.outputQueue != nil {
		for i := range messages {
			if !enqueued[i] {
				if err := queue.Push(processor.outputQueue, messages[i].Data); err != nil {
					log.Errorf("processor [%s] failed to push skipped document [%d] to output queue: %v", processor.Name(), i, err)
				}
			}
		}
	}

	return nil
}

// Generate embeddings for [document.Chunks] and [document.AiInsights.Embedding].
//
// Return a bool value indicating if `document` gets modified or not.
func generateEmbedding(ctx context.Context, document *core.Document, processorConfig *Config) (bool, []error) {
	embedder, dimension, err := getEmbedderClientWithDimension(processorConfig)
	if err != nil {
		return false, []error{err}
	}
	return generateEmbeddingWithClient(ctx, document, embedder, dimension)
}

// generateEmbeddingWithClient stages every vector on a copy of the document.
// The caller's document is changed only if all chunk and AI-insights embeddings
// succeed, so Process cannot persist a partially embedded document.
func generateEmbeddingWithClient(ctx context.Context, document *core.Document, embedder embeddings.EmbedderClient, dimension int) (bool, []error) {
	staged := *document
	staged.Chunks = append([]core.DocumentChunk(nil), document.Chunks...)

	var modified bool
	var finalErrs []error

	chunkGenerated, err := generateChunkEmbeddings(ctx, embedder, staged.Chunks, dimension)
	if chunkGenerated {
		modified = true
	}
	if err != nil {
		finalErrs = append(finalErrs, err)
	}

	// Generate embedding for document.AiInsights.Text
	if staged.AiInsights.Text != "" {
		embedding, err := embedder.CreateEmbedding(ctx, []string{staged.AiInsights.Text})
		if err != nil {
			finalErrs = append(finalErrs, err)
		} else if len(embedding) != 1 {
			finalErrs = append(finalErrs, fmt.Errorf("embedding count mismatch for ai_insights: got %d vectors for 1 input", len(embedding)))
		} else if err := validateEmbeddingDimension(embedding[0], "ai_insights", dimension); err != nil {
			finalErrs = append(finalErrs, err)
		} else {
			staged.AiInsights.Embedding.SetValue(embedding[0])
			modified = true
		}
	}

	if len(finalErrs) != 0 {
		return false, finalErrs
	}
	if modified {
		if chunkGenerated {
			document.Chunks = staged.Chunks
		}
		document.AiInsights = staged.AiInsights
	}
	return modified, nil
}

// generateChunkEmbeddings generates embeddings for document chunks.
//
// Return a bool value indicating if `chunks` get modified or not.
func generateChunkEmbeddings(ctx context.Context, embedder embeddings.EmbedderClient, chunks []core.DocumentChunk, expectedDimensions ...int) (bool, error) {
	dimension := core.RequiredEmbeddingDimension
	if len(expectedDimensions) > 0 && expectedDimensions[0] > 0 {
		dimension = expectedDimensions[0]
	}
	if !core.IsSupportedEmbeddingDimension(dimension) {
		return false, fmt.Errorf("unsupported embedding dimension %d", dimension)
	}
	nChunks := len(chunks)
	if nChunks == 0 {
		return false, nil
	}
	// Stage writes as well: direct callers of this helper must not observe a
	// prefix of successfully generated batches when a later batch fails.
	staged := append([]core.DocumentChunk(nil), chunks...)

	batchSize := 10
	batch := make([]string, 0, batchSize)
	for batchStart := 0; batchStart < nChunks; batchStart += batchSize {
		batch = batch[:0]

		batchEnd := batchStart + batchSize
		if batchEnd > nChunks {
			batchEnd = nChunks
		}

		for _, chunk := range staged[batchStart:batchEnd] {
			batch = append(batch, chunk.Text)
		}

		embeddings, err := embedder.CreateEmbedding(ctx, batch)
		if err != nil {
			return false, errors.New(fmt.Sprintf("failed to generated embeddings due to error: %s", err))
		}
		if len(embeddings) != len(batch) {
			return false, fmt.Errorf("embedding count mismatch: got %d vectors for %d inputs", len(embeddings), len(batch))
		}

		for relativeIdx, embedding := range embeddings {
			idx := batchStart + relativeIdx
			if err := validateEmbeddingDimension(embedding, "chunk", dimension); err != nil {
				return false, err
			}
			embeddingWrapper := core.Embedding{}
			embeddingWrapper.SetValue(embedding)
			staged[idx].Embedding = embeddingWrapper
		}
	}

	copy(chunks, staged)
	return true, nil
}

// helper function to verify that an embedding vector has the dimension
// required by Coco semantic search, so that documents with wrong-sized
// vectors are rejected instead of being indexed silently.
func validateEmbeddingDimension(embedding []float32, source string, expectedDimensions ...int) error {
	expected := core.RequiredEmbeddingDimension
	if len(expectedDimensions) > 0 && expectedDimensions[0] > 0 {
		expected = expectedDimensions[0]
	}
	if !core.IsSupportedEmbeddingDimension(expected) {
		return fmt.Errorf("unsupported embedding dimension %d for %s", expected, source)
	}
	if len(embedding) != expected {
		return fmt.Errorf("embedding dimension mismatch for %s: got %d, want %d", source, len(embedding), expected)
	}
	return nil
}

// According to the specified configuration, init the "EmbedderClient" and
// return it. The wrapper preserves the original API for existing callers.
func getEmbedderClient(cfg *Config) (embeddings.EmbedderClient, error) {
	embedder, _, err := getEmbedderClientWithDimension(cfg)
	return embedder, err
}

func getEmbedderClientWithDimension(cfg *Config) (embeddings.EmbedderClient, int, error) {
	if cfg == nil {
		return nil, 0, fmt.Errorf("embedding processor config is nil")
	}
	modelId := llmmodule.ResolveModel(core.LLMTypeEmbedding, &core.ModelId{ProviderID: cfg.ModelProviderID, ID: cfg.ModelName})
	if modelId == nil {
		return nil, 0, fmt.Errorf("no embedding model configured: set model_provider/model in pipeline config or configure a default embedding model in settings")
	}
	dimension, err := llmmodule.EmbeddingDimension(modelId)
	if err != nil {
		return nil, 0, err
	}
	provider, err := common.GetModelProvider(modelId.ProviderID)
	if err != nil {
		log.Error("failed to get model provider: ", err)
		return nil, 0, err
	}
	if provider == nil {
		return nil, 0, fmt.Errorf("model provider [%s] not found", modelId.ProviderID)
	}

	model := langchain.GetEmbeddingLLM(provider.BaseURL, provider.APIType, modelId.ID, provider.APIKey, dimension)
	// Check if the LLM client supports embeddings
	embedder, ok := model.(embeddings.EmbedderClient)

	if !ok {
		errorMsg := fmt.Sprintf("Model [%s/%s] does not support embeddings", modelId.ProviderID, modelId.ID)
		log.Error(errorMsg)
		return nil, 0, errors.New(errorMsg)
	}

	return embedder, dimension, nil
}
