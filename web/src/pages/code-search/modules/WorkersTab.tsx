import { ReloadOutlined } from '@ant-design/icons';
import { Button, Table, Tag, Typography } from 'antd';
import type { TableColumnsType } from 'antd';
import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { fetchCodeWorkers, type CodeWorker } from '@/service/api/code-search';

const { Text } = Typography;

interface WorkersTabProps {
  readonly active: boolean;
}

function formatAge(seconds: number | null) {
  if (seconds == null) return '—';
  if (seconds < 90) return `${Math.round(seconds)}s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)}m ago`;
  return `${(seconds / 3600).toFixed(1)}h ago`;
}

export default function WorkersTab({ active }: WorkersTabProps) {
  const { t } = useTranslation();
  const [workers, setWorkers] = useState<CodeWorker[]>([]);
  const [staleThreshold, setStaleThreshold] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);

  const loadWorkers = useCallback(async () => {
    setLoading(true);
    const res = await fetchCodeWorkers();
    setLoading(false);
    if (!res.error && res.data) {
      setWorkers(res.data.workers ?? []);
      setStaleThreshold(res.data.stale_after_seconds ?? null);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    loadWorkers();
    const timer = window.setInterval(() => {
      if (!document.hidden) {
        loadWorkers();
      }
    }, 5000);
    return () => window.clearInterval(timer);
  }, [active, loadWorkers]);

  const columns: TableColumnsType<CodeWorker> = [
    {
      dataIndex: 'worker_id',
      ellipsis: true,
      title: t('page.code_search.workers.columns.worker')
    },
    {
      dataIndex: 'hostname',
      title: t('page.code_search.workers.columns.host')
    },
    {
      dataIndex: 'pid',
      title: 'PID',
      width: 90
    },
    {
      dataIndex: 'status',
      render: (status: 'active' | 'stale') => (
        <Tag color={status === 'active' ? 'success' : 'error'}>{status.toUpperCase()}</Tag>
      ),
      title: t('page.code_search.workers.columns.status'),
      width: 110
    },
    {
      dataIndex: 'age_seconds',
      render: (age: number | null) => formatAge(age),
      title: t('page.code_search.workers.columns.heartbeat'),
      width: 120
    },
    {
      dataIndex: 'current_job_id',
      ellipsis: true,
      render: (value?: string | null) => value || '—',
      title: t('page.code_search.workers.columns.currentJob')
    },
    {
      dataIndex: 'jobs_succeeded',
      title: t('page.code_search.workers.columns.succeeded'),
      width: 90
    },
    {
      dataIndex: 'jobs_failed',
      title: t('page.code_search.workers.columns.failed'),
      width: 90
    },
    {
      dataIndex: 'started_at',
      render: (value?: string) => (value ? new Date(value).toLocaleString() : '—'),
      title: t('page.code_search.workers.columns.startedAt'),
      width: 180
    }
  ];

  return (
    <div className="flex flex-col gap-12px">
      <div className="flex items-center justify-between gap-12px">
        <Text type="secondary">
          {staleThreshold != null
            ? t('page.code_search.workers.staleThreshold', { seconds: staleThreshold })
            : t('page.code_search.workers.hint')}
        </Text>
        <Button
          icon={<ReloadOutlined />}
          loading={loading}
          onClick={loadWorkers}
        >
          {t('common.refresh')}
        </Button>
      </div>
      <Table<CodeWorker>
        columns={columns}
        dataSource={workers}
        loading={loading}
        pagination={false}
        rowKey="worker_id"
        scroll={{ x: 960 }}
        size="small"
      />
    </div>
  );
}
