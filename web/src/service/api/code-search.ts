import { request } from '../request';

export type CodeSearchMode = 'hybrid' | 'vector' | 'keyword';
export type CodeJobStatus = 'queued' | 'running' | 'succeeded' | 'failed';
export type CodeIngestType = 'github' | 'aosp' | 'site' | 'arxiv';

export interface CodeSearchConfig {
  vector_store: string;
  embedding_provider: string;
  embedding_model: string;
  embedding_dim: number;
  job_poll_interval: number;
  job_retry_interval: number;
  job_max_attempts: number;
  aosp_branch: string;
  aosp_projects: string[];
}

export interface CodeSearchQuery {
  q: string;
  mode?: CodeSearchMode;
  limit?: number;
  source_id?: string;
}

export interface CodeSearchResult {
  chunk_id: string;
  document_id?: string;
  source_id?: string;
  chunk_index?: number;
  content: string;
  start_line?: number | null;
  end_line?: number | null;
  symbol?: string | null;
  path?: string;
  title?: string | null;
  metadata?: {
    url?: string;
    language?: string;
    [key: string]: unknown;
  };
  score?: number;
  vector_score?: number;
  keyword_score?: number;
}

export interface CodeSearchResponse {
  query: string;
  mode: CodeSearchMode;
  results: CodeSearchResult[];
}

export interface CodeSource {
  id: string;
  type: string;
  name: string;
  ref?: string | null;
  url?: string | null;
  status: string;
  metadata?: Record<string, unknown>;
  created_at?: string;
  updated_at?: string;
}

export interface CodeJob {
  id: string;
  kind: string;
  payload?: Record<string, unknown>;
  status: CodeJobStatus;
  attempts: number;
  max_attempts: number;
  error?: string | null;
  stats?: Record<string, number>;
  created_at?: string;
  updated_at?: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface CodeJobSummary {
  queued: number;
  running: number;
  succeeded: number;
  failed: number;
}

export interface CodeJobEvent {
  id: number;
  job_id: string;
  level: string;
  message: string;
  created_at: string;
}

export interface CodeJobLogsResponse {
  job_id: string;
  events: CodeJobEvent[];
}

export interface CodeWorker {
  worker_id: string;
  hostname: string;
  pid: number;
  status: 'active' | 'stale';
  age_seconds: number | null;
  current_job_id?: string | null;
  jobs_succeeded: number;
  jobs_failed: number;
  started_at?: string;
  last_seen_at?: string;
}

export interface CodeWorkersResponse {
  stale_after_seconds: number;
  workers: CodeWorker[];
}

export interface IngestGithubParams {
  repo: string;
  ref?: string;
}

export interface IngestAospParams {
  branch?: string;
  projects?: string[];
  manifest_url?: string;
  allow_full?: boolean;
}

export interface IngestSiteParams {
  url: string;
  max_pages?: number;
}

export interface IngestArxivParams {
  paper_ids?: string[] | null;
  query?: string | null;
  max_results?: number;
  include_pdf?: boolean;
}

export interface IngestJobResponse {
  job_id: string;
  status_url: string;
}

const PROXY_PREFIX = '/code_search/proxy/api';

export function fetchCodeSearchConfig() {
  return request<CodeSearchConfig>({
    method: 'get',
    url: `${PROXY_PREFIX}/config`
  });
}

export function searchCode(params: CodeSearchQuery) {
  return request<CodeSearchResponse>({
    method: 'get',
    params,
    url: `${PROXY_PREFIX}/search`
  });
}

export function fetchCodeSources() {
  return request<CodeSource[]>({
    method: 'get',
    url: `${PROXY_PREFIX}/sources`
  });
}

export function deleteCodeSource(sourceId: string) {
  return request<void>({
    method: 'delete',
    url: `${PROXY_PREFIX}/sources/${encodeURIComponent(sourceId)}`
  });
}

export function fetchCodeJobs(params: { limit?: number; status?: CodeJobStatus } = {}) {
  return request<CodeJob[]>({
    method: 'get',
    params: { limit: params.limit ?? 50, status: params.status || undefined },
    url: `${PROXY_PREFIX}/jobs`
  });
}

export function fetchCodeJobsSummary() {
  return request<CodeJobSummary>({
    method: 'get',
    url: `${PROXY_PREFIX}/jobs/summary`
  });
}

export function fetchCodeJob(jobId: string) {
  return request<CodeJob>({
    method: 'get',
    url: `${PROXY_PREFIX}/jobs/${encodeURIComponent(jobId)}`
  });
}

export function fetchCodeJobLogs(jobId: string, limit = 500) {
  return request<CodeJobLogsResponse>({
    method: 'get',
    params: { limit },
    url: `${PROXY_PREFIX}/jobs/${encodeURIComponent(jobId)}/logs`
  });
}

export function retryCodeJob(jobId: string) {
  return request<CodeJob>({
    method: 'post',
    url: `${PROXY_PREFIX}/jobs/${encodeURIComponent(jobId)}/retry`
  });
}

export function fetchCodeWorkers() {
  return request<CodeWorkersResponse>({
    method: 'get',
    url: `${PROXY_PREFIX}/workers`
  });
}

export function submitCodeIngest(
  type: CodeIngestType,
  data: IngestGithubParams | IngestAospParams | IngestSiteParams | IngestArxivParams
) {
  return request<IngestJobResponse>({
    data,
    method: 'post',
    url: `${PROXY_PREFIX}/ingest/${type}`
  });
}
