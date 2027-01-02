/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package codesearch

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	httprouter "infini.sh/framework/core/api/router"
)

func TestIsAllowedProxyPath(t *testing.T) {
	allowed := []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/config"},
		{http.MethodGet, "/api/search"},
		{http.MethodGet, "/api/sources"},
		{http.MethodGet, "/api/jobs"},
		{http.MethodGet, "/api/jobs/summary"},
		{http.MethodGet, "/api/jobs/abc-123"},
		{http.MethodGet, "/api/jobs/abc-123/logs"},
		{http.MethodGet, "/api/workers"},
		{http.MethodPost, "/api/ingest/github"},
		{http.MethodPost, "/api/ingest/aosp"},
		{http.MethodPost, "/api/ingest/site"},
		{http.MethodPost, "/api/ingest/arxiv"},
		{http.MethodPost, "/api/jobs/abc-123/retry"},
		{http.MethodDelete, "/api/sources/src-1"},
	}
	for _, tc := range allowed {
		if !isAllowedProxyPath(tc.method, tc.path) {
			t.Errorf("expected %s %s to be allowed", tc.method, tc.path)
		}
	}

	denied := []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/auth/me"},
		{http.MethodPost, "/api/auth/login"},
		{http.MethodGet, "/api/settings"},
		{http.MethodPut, "/api/settings"},
		{http.MethodPost, "/api/embeddings"},
		{http.MethodPost, "/v1/embeddings"},
		{http.MethodDelete, "/api/jobs/abc-123"},
		{http.MethodGet, "/api/jobs/a/b/c"},
		{http.MethodGet, "/health"},
		{http.MethodGet, "/api/"},
	}
	for _, tc := range denied {
		if isAllowedProxyPath(tc.method, tc.path) {
			t.Errorf("expected %s %s to be denied", tc.method, tc.path)
		}
	}
}

func TestNormalizeProxyPathRejectsTraversal(t *testing.T) {
	bad := []string{
		"",
		"/../secret",
		"/api/../auth/me",
		"/api/%2e%2e/auth/me",
		"/api\\search",
		"/api/search\x00",
		"/other/path",
	}
	for _, raw := range bad {
		if got, ok := normalizeProxyPath(raw); ok {
			t.Errorf("expected %q to be rejected, got %q", raw, got)
		}
	}
}

func TestProxyForwardsMethodQueryBodyAndAPIKey(t *testing.T) {
	var gotMethod, gotPath, gotQuery, gotAPIKey, gotBody, gotContentType string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotMethod = r.Method
		gotPath = r.URL.Path
		gotQuery = r.URL.RawQuery
		gotAPIKey = r.Header.Get("X-API-Key")
		gotContentType = r.Header.Get("Content-Type")
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		_, _ = w.Write([]byte(`{"job_id":"j1"}`))
	}))
	defer upstream.Close()

	handler := &ProxyHandler{
		BaseURL: upstream.URL + "/v1",
		APIKey:  "secret-key",
		Client:  upstream.Client(),
	}

	req := httptest.NewRequest(
		http.MethodPost,
		"/code_search/proxy/api/ingest/github?dry=1",
		strings.NewReader(`{"repo":"owner/repo"}`),
	)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()

	handler.Proxy(rec, req, httprouter.Params{{Key: "path", Value: "/api/ingest/github"}})

	if rec.Code != http.StatusAccepted {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusAccepted)
	}
	if gotMethod != http.MethodPost {
		t.Errorf("method = %q, want POST", gotMethod)
	}
	if gotPath != "/api/ingest/github" {
		t.Errorf("path = %q, want /api/ingest/github", gotPath)
	}
	if gotQuery != "dry=1" {
		t.Errorf("query = %q, want dry=1", gotQuery)
	}
	if gotAPIKey != "secret-key" {
		t.Errorf("X-API-Key = %q, want secret-key", gotAPIKey)
	}
	if gotContentType != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", gotContentType)
	}
	if gotBody != `{"repo":"owner/repo"}` {
		t.Errorf("body = %q", gotBody)
	}
	if rec.Body.String() != `{"job_id":"j1"}` {
		t.Errorf("response body = %q", rec.Body.String())
	}
}

func TestProxyRejectsDisallowedPath(t *testing.T) {
	handler := &ProxyHandler{BaseURL: "http://127.0.0.1:1"}
	req := httptest.NewRequest(http.MethodGet, "/code_search/proxy/api/auth/me", nil)
	rec := httptest.NewRecorder()

	handler.Proxy(rec, req, httprouter.Params{{Key: "path", Value: "/api/auth/me"}})

	if rec.Code != http.StatusNotFound {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusNotFound)
	}
}

func TestProxyPreservesNoContentStatus(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodDelete || r.URL.Path != "/api/sources/src-42" {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer upstream.Close()

	handler := &ProxyHandler{BaseURL: upstream.URL, Client: upstream.Client()}
	req := httptest.NewRequest(http.MethodDelete, "/code_search/proxy/api/sources/src-42", nil)
	rec := httptest.NewRecorder()

	handler.Proxy(rec, req, httprouter.Params{{Key: "path", Value: "/api/sources/src-42"}})

	if rec.Code != http.StatusNoContent {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusNoContent)
	}
	if rec.Body.Len() != 0 {
		t.Errorf("expected empty body for 204, got %q", rec.Body.String())
	}
}

func TestProxyReturnsBadGatewayWhenUpstreamDown(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	upstream.Close()

	handler := &ProxyHandler{BaseURL: upstream.URL, Client: upstream.Client()}
	req := httptest.NewRequest(http.MethodGet, "/code_search/proxy/api/search?q=foo", nil)
	rec := httptest.NewRecorder()

	handler.Proxy(rec, req, httprouter.Params{{Key: "path", Value: "/api/search"}})

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusBadGateway)
	}
}
