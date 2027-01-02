import { request } from '../request';

export interface SetupModelProvider {
  id: string;
  client_id?: string;
  name: string;
  api_type?: string;
  base_url?: string;
  enabled?: boolean;
  builtin?: boolean;
  models?: Array<{
    id?: string;
    name: string;
    type?: string;
    dimension?: number;
    support_reasoning?: boolean;
  }>;
}

export interface SetupModelCatalog {
  providers: SetupModelProvider[];
  local_embedding_models?: Array<{
    id: string;
    name: string;
    type: string;
    dimension?: number;
    local?: boolean;
  }>;
  local_runtime_available?: boolean;
  catalog_warning?: string;
}

/** Get the model choices available before the first administrator logs in. */
export function fetchSetupModelCatalog(language?: string) {
  return request<SetupModelCatalog>({
    method: 'get',
    url: '/setup/_initialize/model_catalog',
    params: language ? { language } : undefined
  });
}

/** setup */
export function setup(data: any) {
  return request({
    data,
    method: 'post',
    url: '/setup/_initialize'
  });
}

export function setupModel(data: any) {
  return request({
    data,
    method: 'post',
    url: '/setup/_initialize/default_model'
  });
}
