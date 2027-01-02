/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package document

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	log "github.com/cihub/seelog"
	"infini.sh/coco/core"
	llmmodule "infini.sh/coco/modules/llm"
	"infini.sh/framework/core/elastic"
	"infini.sh/framework/core/orm"
	"infini.sh/framework/core/security"
	"infini.sh/framework/core/util"
	"infini.sh/framework/modules/security/share"
)

var sharingService = share.NewSharingService()

// helper function to build the Elasticsearch field path for the document-level
// embedding used by semantic search. Existing callers retain the original
// 1024-dimensional default; resolved models can provide their own dimension.
func documentEmbeddingField(expectedDimensions ...int) string {
	dimension := core.RequiredEmbeddingDimension
	if len(expectedDimensions) > 0 && expectedDimensions[0] > 0 {
		dimension = expectedDimensions[0]
	}
	return "ai_insights.embedding.embedding" + strconv.Itoa(dimension)
}

//func QueryDocuments(ctx1 context.Context, builder *orm.QueryBuilder, query string, datasource, integrationID, category, subcategory, richCategory string, outputDocs *[]core.Document) (*orm.SimpleResult, error) {
//	filters := BuildFilters(category, subcategory, richCategory)
//	builder.Filter(filters...)
//	return InternalQueryDocuments(ctx1, builder, query, datasource, integrationID, outputDocs)
//}

func QueryDocuments(ctx1 context.Context, builder *orm.QueryBuilder, query string,
	datasource, integrationID, category, subcategory, richCategory, searchType string, fuzziness int,
	outputDocs *[]core.Document) (*orm.SimpleResult, error) {
	log.Trace("old datasource:", datasource, ",integrationID:", integrationID)

	reqUser := security.MustGetUserFromContext(ctx1)
	userID := reqUser.MustGetUserID()
	teamsID, _ := reqUser.GetStringArray(orm.TeamsIDKey)

	defaultFields := []string{"title.keyword^100", "title^10", "title.pinyin^4", "combined_fulltext"}

	builder.Query(query)
	builder.DefaultQueryField(defaultFields...)
	// Omit these fields. The frontend does not need them, and they are large enough
	// to slow us down.
	builder.Exclude("payload.*", "document_chunk", "ai_insights.embedding")
	// Let framework skip the buildFuzzinessQuery() call as we did it here.
	builder.SkipFuzziness()

	semanticEmbeddingField := documentEmbeddingField()
	var embeddingModelID *core.ModelId
	embeddingDimension := 0
	if searchType == "semantic" || searchType == "hybrid" {
		embeddingModelID = llmmodule.ResolveModel(core.LLMTypeEmbedding, nil)
		if embeddingModelID == nil {
			return nil, fmt.Errorf("no embedding model configured for semantic search")
		}
		dimension, err := llmmodule.EmbeddingDimension(embeddingModelID)
		if err != nil {
			return nil, err
		}
		embeddingDimension = dimension
		semanticEmbeddingField = documentEmbeddingField(dimension)
	}

	/*
		Search type support:
	*/
	// Keyword clauses stay in the builder. Semantic and hybrid clauses are
	// added after query embedding so the vector can be supplied directly to
	// Easysearch without requiring a semantic_query_enricher pipeline.
	var hybridTextClause *orm.Clause
	switch searchType {
	case "semantic":
		// The vector query is applied after authorization filters are built.
	case "hybrid":
		textClauses, err := orm.BuildFuzzinessQueryClauses(query, fuzziness, defaultFields)
		if err != nil {
			return nil, err
		}
		if len(textClauses) == 1 {
			hybridTextClause = textClauses[0]
		} else {
			hybridTextClause = orm.ShouldQuery(textClauses...)
		}
	case "keyword":
		textClauses, err := orm.BuildFuzzinessQueryClauses(query, fuzziness, defaultFields)
		if err != nil {
			return nil, err
		}
		if len(textClauses) == 1 {
			builder.Must(textClauses[0])
		} else {
			builder.Must(orm.ShouldQuery(textClauses...))
		}
	default:
		return nil, fmt.Errorf("invalid search_type: %s, must be one of: semantic, hybrid, keyword", searchType)
	}

	filters := BuildFilters(category, subcategory, richCategory)

	rules, err := sharingService.GetDirectResourceRulesByResourceTypeAndUserID(userID, teamsID, "datasource", nil, share.View)
	if err != nil {
		panic(err)
	}
	log.Trace("rules: ", util.ToJson(rules, true))

	directAccessDatasources := []string{}
	checkingScopeDatasources := []string{}
	for _, rule := range rules {
		checkingScopeDatasources = append(checkingScopeDatasources, rule.ResourceID)
		directAccessDatasources = append(directAccessDatasources, rule.ResourceID)
	}

	rules, err = sharingService.GetAllCategoryVisibleWithChildrenSharedObjects(userID, teamsID, "datasource")
	if err != nil {
		panic(err)
	}

	for _, rule := range rules {
		checkingScopeDatasources = append(checkingScopeDatasources, rule.ResourceCategoryID)
	}
	//get all directly assigned rules assign to document level
	queryDatasourceIDs := []string{}
	if datasource == "" || util.ContainStr(datasource, "*") {
	} else {
		queryDatasourceIDs = strings.Split(datasource, ",")
	}

	//(user own datasource + shared datasource) intersect query datasource
	checkingScopeDatasources, mergedFullAccessDatasourceIDS, disabledIDs := BuildDatasourceFilter(userID, checkingScopeDatasources, directAccessDatasources, queryDatasourceIDs, integrationID, true)

	// User has no accessible datasources, return empty result directly to avoid unfiltered search.
	if len(checkingScopeDatasources) == 0 && len(mergedFullAccessDatasourceIDS) == 0 {
		return &orm.SimpleResult{Raw: []byte(`{"hits":{"total":{"value":0,"relation":"eq"},"hits":[]}}`), Total: 0}, nil
	}

	if len(disabledIDs) > 0 {
		filters = append(filters, orm.MustNotQuery(orm.TermsQuery("source.id", disabledIDs)))
	}

	log.Trace("CheckingScopeDatasources:", checkingScopeDatasources, ",directAccessDatasources:", directAccessDatasources, ",queryDatasourceIDs:", queryDatasourceIDs, ",new mergedFullAccessDatasourceIDS:", mergedFullAccessDatasourceIDS, ",disabledIDs:", disabledIDs, ",integrationID:", integrationID)

	shouldClauses := []*orm.Clause{}

	if len(mergedFullAccessDatasourceIDS) > 0 {
		//make sure checking scope include user's own datasource ids
		checkingScopeDatasources = append(checkingScopeDatasources, mergedFullAccessDatasourceIDS...)
		shouldClauses = append(shouldClauses, orm.TermsQuery("source.id", mergedFullAccessDatasourceIDS)) //shared with user
	}

	if len(checkingScopeDatasources) > 0 {
		filters = append(filters, orm.MustQuery(orm.TermsQuery("source.id", checkingScopeDatasources)))
	}

	//filter enabled doc
	filters = append(filters, orm.BoolQuery(orm.Should, orm.TermQuery("disabled", false), orm.MustNotQuery(orm.ExistsQuery("disabled"))).Parameter("minimum_should_match", 1))

	if searchType == "semantic" || searchType == "hybrid" {
		filters = append(filters, orm.ExistsQuery(semanticEmbeddingField))
	}

	builder.Filter(filters...)

	rules, err = sharingService.GetDirectResourceRulesByResourceCategoryAndUserID(userID, teamsID, "document", "datasource", checkingScopeDatasources, share.None)
	if err != nil {
		panic(err)
	}
	log.Trace("doc rules:", util.ToJson(rules, true))
	allowdDocs := []string{}
	deniedDocs := []string{}
	for _, rule := range rules {
		if rule.Permission > share.None {
			allowdDocs = append(allowdDocs, rule.ResourceID)
		} else {
			deniedDocs = append(deniedDocs, rule.ResourceID)
		}
	}

	shouldClauses = append(shouldClauses, orm.TermQuery(core.SystemOwnerQueryField, userID)) //user is the owner

	if len(allowdDocs) > 0 {
		shouldClauses = append(shouldClauses, orm.TermsQuery("id", allowdDocs)) //direct shared with user
	}

	builder.Must(orm.BoolQuery(orm.Should, shouldClauses...).Parameter("minimum_should_match", 1))

	if len(deniedDocs) > 0 {
		builder.Must(orm.BoolQuery(orm.MustNot, orm.TermsQuery("id", deniedDocs)))
	}

	if searchType == "semantic" || searchType == "hybrid" {
		vector, err := embedDocumentQuery(ctx1, query, embeddingModelID, embeddingDimension)
		if err != nil {
			return nil, err
		}
		if err := applyVectorQuery(builder, nearestNeighborsQuery(semanticEmbeddingField, vector), hybridTextClause); err != nil {
			return nil, err
		}
	}

	ctx := orm.NewContextWithParent(ctx1)
	ctx.DirectReadAccess()

	orm.WithModel(ctx, &core.Document{})
	log.Trace(builder.ToString())

	err, resp := elastic.SearchV2WithResultItemMapper(ctx, outputDocs, builder, nil)
	if err != nil || resp == nil {
		return nil, err
	}

	return resp, nil
}
