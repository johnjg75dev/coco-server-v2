import { DeleteOutlined, ReloadOutlined, SearchOutlined } from '@ant-design/icons';
import { Alert, Button, Card, Empty, Input, InputNumber, Popconfirm, Select, Space, Spin, Tag, Typography, message } from 'antd';
import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  deleteCodeSource,
  fetchCodeSearchConfig,
  fetchCodeSources,
  searchCode,
  type CodeSearchConfig,
  type CodeSearchMode,
  type CodeSearchResult,
  type CodeSource
} from '@/service/api/code-search';

const { Text } = Typography;

interface SearchTabProps {
  readonly canManage: boolean;
}

export default function SearchTab({ canManage }: SearchTabProps) {
  const { t } = useTranslation();
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<CodeSearchMode>('hybrid');
  const [limit, setLimit] = useState(10);
  const [sourceId, setSourceId] = useState<string | undefined>();
  const [results, setResults] = useState<CodeSearchResult[]>([]);
  const [sources, setSources] = useState<CodeSource[]>([]);
  const [config, setConfig] = useState<CodeSearchConfig | null>(null);
  const [searching, setSearching] = useState(false);
  const [searched, setSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSources = useCallback(async () => {
    const res = await fetchCodeSources();
    if (!res.error && Array.isArray(res.data)) {
      setSources(res.data);
    }
  }, []);

  useEffect(() => {
    loadSources();
    fetchCodeSearchConfig().then(res => {
      if (!res.error && res.data) {
        setConfig(res.data);
      }
    });
  }, [loadSources]);

  const handleSearch = async () => {
    const trimmed = query.trim();
    if (!trimmed) return;
    setSearching(true);
    setError(null);
    const res = await searchCode({ limit, mode, q: trimmed, source_id: sourceId });
    setSearched(true);
    setSearching(false);
    if (res.error) {
      setResults([]);
      setError(res.error.message || t('page.code_search.search.error'));
      return;
    }
    setResults(res.data?.results ?? []);
  };

  const handleDeleteSource = async (id: string) => {
    const res = await deleteCodeSource(id);
    if (res.error) {
      message.error(t('page.code_search.sources.deleteFailed'));
      return;
    }
    message.success(t('common.deleteSuccess'));
    if (sourceId === id) {
      setSourceId(undefined);
    }
    loadSources();
  };

  return (
    <div className="flex flex-col gap-16px">
      <Card
        bordered={false}
        size="small"
        title={t('page.code_search.search.title')}
        extra={
          config ? (
            <Space size={8}>
              <Tag>{config.vector_store}</Tag>
              <Tag color="blue">{config.embedding_model}</Tag>
            </Space>
          ) : null
        }
      >
        <div className="flex flex-wrap items-center gap-12px">
          <Input
            allowClear
            className="min-w-280px flex-1"
            placeholder={t('page.code_search.search.placeholder')}
            prefix={<SearchOutlined />}
            value={query}
            onChange={e => setQuery(e.target.value)}
            onPressEnter={handleSearch}
          />
          <Select<CodeSearchMode>
            style={{ width: 150 }}
            value={mode}
            options={[
              { label: t('page.code_search.search.modeHybrid'), value: 'hybrid' },
              { label: t('page.code_search.search.modeVector'), value: 'vector' },
              { label: t('page.code_search.search.modeKeyword'), value: 'keyword' }
            ]}
            onChange={setMode}
          />
          <Select<string | undefined>
            allowClear
            placeholder={t('page.code_search.search.allSources')}
            style={{ minWidth: 180 }}
            value={sourceId}
            options={sources.map(src => ({ label: src.name, value: src.id }))}
            onChange={value => setSourceId(value || undefined)}
          />
          <InputNumber
            max={100}
            min={1}
            style={{ width: 88 }}
            value={limit}
            onChange={value => setLimit(typeof value === 'number' ? value : 10)}
          />
          <Button
            loading={searching}
            type="primary"
            onClick={handleSearch}
          >
            {t('page.code_search.search.submit')}
          </Button>
          <Button
            icon={<ReloadOutlined />}
            onClick={loadSources}
          >
            {t('page.code_search.sources.refresh')}
          </Button>
        </div>

        {sources.length > 0 && (
          <div className="mt-12px flex flex-wrap items-center gap-8px">
            <Text type="secondary">{t('page.code_search.sources.label')}:</Text>
            {sources.map(src => (
              <Tag
                className="flex items-center gap-4px"
                color={src.status === 'ready' || src.status === 'indexed' ? 'success' : 'default'}
                key={src.id}
              >
                <span>
                  {src.name} ({src.status})
                </span>
                {canManage && (
                  <Popconfirm
                    title={t('page.code_search.sources.deleteConfirm', { name: src.name })}
                    onConfirm={() => handleDeleteSource(src.id)}
                  >
                    <DeleteOutlined className="cursor-pointer opacity-70 hover:opacity-100" />
                  </Popconfirm>
                )}
              </Tag>
            ))}
          </div>
        )}
      </Card>

      {error && (
        <Alert
          showIcon
          message={error}
          type="error"
        />
      )}

      <Spin spinning={searching}>
        {results.length === 0 ? (
          searched && !error ? (
            <Empty description={t('page.code_search.search.empty')} />
          ) : null
        ) : (
          <div className="flex flex-col gap-12px">
            <Text type="secondary">{t('page.code_search.search.resultCount', { count: results.length })}</Text>
            {results.map(item => {
              const lines =
                item.start_line != null || item.end_line != null
                  ? `L${item.start_line ?? '?'}-L${item.end_line ?? '?'}`
                  : null;
              return (
                <Card
                  key={item.chunk_id}
                  size="small"
                  title={
                    <div className="flex flex-wrap items-center gap-8px">
                      <span className="break-all font-semibold">{item.title || item.path || item.chunk_id}</span>
                      {item.symbol && <Tag color="geekblue">{item.symbol}</Tag>}
                      {item.metadata?.language && <Tag color="cyan">{item.metadata.language}</Tag>}
                      {lines && <Tag>{lines}</Tag>}
                    </div>
                  }
                  extra={
                    <Space size={6}>
                      {typeof item.score === 'number' && (
                        <Tag color="blue">score {item.score.toFixed(4)}</Tag>
                      )}
                      {typeof item.vector_score === 'number' && (
                        <Tag>vec {item.vector_score.toFixed(3)}</Tag>
                      )}
                      {typeof item.keyword_score === 'number' && (
                        <Tag>kw {item.keyword_score.toFixed(3)}</Tag>
                      )}
                    </Space>
                  }
                >
                  <div className="mb-8px flex flex-wrap items-center justify-between gap-8px text-12px text-[#666] dark:text-white/70">
                    <span className="break-all">{item.path}</span>
                    {item.metadata?.url && (
                      <a
                        href={item.metadata.url}
                        rel="noopener noreferrer"
                        target="_blank"
                      >
                        {t('page.code_search.search.openSource')}
                      </a>
                    )}
                  </div>
                  <pre className="m-0 max-h-340px overflow-auto rounded-6px bg-[#f6f8fa] p-12px text-12px leading-relaxed font-mono dark:bg-[#141414]">
                    <code>{item.content}</code>
                  </pre>
                </Card>
              );
            })}
          </div>
        )}
      </Spin>
    </div>
  );
}
