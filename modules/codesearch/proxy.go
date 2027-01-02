/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package codesearch

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"strings"
	"time"

	httprouter "infini.sh/framework/core/api/router"
)

const (
	defaultBaseURL = "http://127.0.0.1:8000"
	maxProxyBody   = 10 << 20 // 10 MiB
	maxUpstream    = 32 << 20 // 32 MiB
)

// ProxyHandler forwards authenticated Coco UI requests to the code-search
// FastAPI service using the server's configured API key, so the browser never
// needs a second login or access to COCO_CODE_SEARCH_API_KEY.
type ProxyHandler struct {
	BaseURL string
	APIKey  string
	Client  *http.Client
}

// allowedProxyRoutes restricts proxied requests to the code-search endpoints
// used by the Coco UI. Auth, embedding, and arbitrary paths are rejected.
func isAllowedProxyPath(method, cleanPath string) bool {
	if !strings.HasPrefix(cleanPath, "/api/") {
		return false
	}
	rest := strings.TrimPrefix(cleanPath, "/api/")
	parts := strings.Split(rest, "/")

	switch method {
	case http.MethodGet:
		switch rest {
		case "config", "search", "sources", "jobs", "jobs/summary", "workers":
			return true
		}
		if len(parts) == 2 && parts[0] == "jobs" && parts[1] != "" {
			return true
		}
		if len(parts) == 3 && parts[0] == "jobs" && parts[1] != "" && parts[2] == "logs" {
			return true
		}
	case http.MethodPost:
		switch rest {
		case "ingest/github", "ingest/aosp", "ingest/site", "ingest/arxiv":
			return true
		}
		if len(parts) == 3 && parts[0] == "jobs" && parts[1] != "" && parts[2] == "retry" {
			return true
		}
	case http.MethodDelete:
		if len(parts) == 2 && parts[0] == "sources" && parts[1] != "" {
			return true
		}
	}
	return false
}

func (h *ProxyHandler) baseURL() string {
	endpoint := strings.TrimSpace(h.BaseURL)
	if endpoint == "" {
		endpoint = strings.TrimSpace(os.Getenv("COCO_CODE_SEARCH_URL"))
	}
	if endpoint == "" {
		endpoint = defaultBaseURL
	}
	endpoint = strings.TrimRight(endpoint, "/")
	return strings.TrimSuffix(endpoint, "/v1")
}

func (h *ProxyHandler) apiKey() string {
	if h.APIKey != "" {
		return h.APIKey
	}
	return os.Getenv("COCO_CODE_SEARCH_API_KEY")
}

func (h *ProxyHandler) httpClient() *http.Client {
	if h.Client != nil {
		return h.Client
	}
	return &http.Client{Timeout: 60 * time.Second}
}

func normalizeProxyPath(raw string) (string, bool) {
	if raw == "" {
		return "", false
	}
	if strings.Contains(raw, "\\") || strings.ContainsRune(raw, 0) {
		return "", false
	}
	if unescaped, err := url.PathUnescape(raw); err == nil {
		if strings.Contains(unescaped, "..") || strings.Contains(unescaped, "\\") || strings.ContainsRune(unescaped, 0) {
			return "", false
		}
	} else {
		return "", false
	}
	if !strings.HasPrefix(raw, "/") {
		raw = "/" + raw
	}
	cleaned := path.Clean(raw)
	if !strings.HasPrefix(cleaned, "/api/") {
		return "", false
	}
	return cleaned, true
}

func (h *ProxyHandler) Proxy(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
	cleanPath, ok := normalizeProxyPath(ps.ByName("path"))
	if !ok || !isAllowedProxyPath(req.Method, cleanPath) {
		writeJSONError(w, http.StatusNotFound, "code search endpoint not allowed")
		return
	}

	targetBase, err := url.Parse(h.baseURL())
	if err != nil || targetBase.Scheme == "" || targetBase.Host == "" {
		writeJSONError(w, http.StatusBadGateway, "invalid COCO_CODE_SEARCH_URL")
		return
	}
	targetURL := *targetBase
	targetURL.Path = strings.TrimRight(targetBase.Path, "/") + cleanPath
	targetURL.RawQuery = req.URL.RawQuery

	var body io.Reader
	if req.Body != nil && req.Method != http.MethodGet && req.Method != http.MethodHead {
		data, err := io.ReadAll(io.LimitReader(req.Body, maxProxyBody+1))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "failed to read request body")
			return
		}
		if len(data) > maxProxyBody {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large")
			return
		}
		body = bytes.NewReader(data)
	}

	ctx, cancel := context.WithTimeout(req.Context(), 60*time.Second)
	defer cancel()

	upstreamReq, err := http.NewRequestWithContext(ctx, req.Method, targetURL.String(), body)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to build upstream request")
		return
	}
	upstreamReq.Header.Set("Accept", "application/json")
	if ct := req.Header.Get("Content-Type"); ct != "" {
		upstreamReq.Header.Set("Content-Type", ct)
	}
	if key := h.apiKey(); key != "" {
		upstreamReq.Header.Set("X-API-Key", key)
	}

	resp, err := h.httpClient().Do(upstreamReq)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "code-search service unavailable")
		return
	}
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); ct != "" {
		w.Header().Set("Content-Type", ct)
	} else {
		w.Header().Set("Content-Type", "application/json")
	}
	w.WriteHeader(resp.StatusCode)
	if resp.StatusCode != http.StatusNoContent {
		_, _ = io.Copy(w, io.LimitReader(resp.Body, maxUpstream))
	}
}

func writeJSONError(w http.ResponseWriter, status int, detail string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(`{"detail":"` + escapeJSON(detail) + `"}`))
}

func escapeJSON(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}
