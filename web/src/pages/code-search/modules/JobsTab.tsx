import { FileTextOutlined, ReloadOutlined } from '@ant-design/icons';
import { Button, Card, Col, Empty, Modal, Row, Segmented, Space, Spin, Statistic, Table, Tag, message } from 'antd';
import type { TableColumnsType } from 'antd';
import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  fetchCodeJobLogs,
  fetchCodeJobs,
  fetchCodeJobsSummary,
  retryCodeJob,
  type CodeJob,
  type CodeJobEvent,
  type CodeJobStatus,
  type CodeJobSummary
} from '@/service/api/code-search';

interface JobsTabProps {
  readonly canManage: boolean;
  readonly active: boolean;
}

const STATUS_COLOR: Record<CodeJobStatus, string> = {
  failed: 'error',
  queued: 'processing',
  running: 'warning',
  succeeded: 'success'
};

const LEVEL_COLOR: Record<string, string> = {
  debug: 'default',
  error: 'error',
  info: 'processing',
  warn: 'warning',
  warning: 'warning'
};

export default function JobsTab({ active, canManage }: JobsTabProps) {
  const { t } = useTranslation();
  const [statusFilter, setStatusFilter] = useState<'all' | CodeJobStatus>('all');
  const [jobs, setJobs] = useState<CodeJob[]>([]);
  const [summary, setSummary] = useState<CodeJobSummary>({ failed: 0, queued: 0, running: 0, succeeded: 0 });
  const [loading, setLoading] = useState(false);
  const [retryingId, setRetryingId] = useState<string | null>(null);
  const [logModal, setLogModal] = useState<{ events: CodeJobEvent[]; jobId: string | null; loading: boolean }>({
    events: [],
    jobId: null,
    loading: false
  });
  const [errorModal, setErrorModal] = useState<CodeJob | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    const [jobsRes, summaryRes] = await Promise.all([
      fetchCodeJobs({ limit: 50, status: statusFilter === 'all' ? undefined : statusFilter }),
      fetchCodeJobsSummary()
    ]);
    setLoading(false);
    if (!jobsRes.error && Array.isArray(jobsRes.data)) {
      setJobs(jobsRes.data);
    }
    if (!summaryRes.error && summaryRes.data) {
      setSummary(summaryRes.data);
    }
  }, [statusFilter]);

  useEffect(() => {
    if (!active) return;
    loadData();
    const timer = window.setInterval(() => {
      if (!document.hidden) {
        loadData();
      }
    }, 5000);
    return () => window.clearInterval(timer);
  }, [active, loadData]);

  const openLogs = async (jobId: string) => {
    setLogModal({ events: [], jobId, loading: true });
    const res = await fetchCodeJobLogs(jobId);
    setLogModal({
      events: !res.error ? (res.data?.events ?? []) : [],
      jobId,
      loading: false
    });
  };

  const handleRetry = async (jobId: string) => {
    setRetryingId(jobId);
    const res = await retryCodeJob(jobId);
    setRetryingId(null);
    if (res.error) {
      message.error(t('page.code_search.jobs.retryFailed'));
      return;
    }
    message.success(t('page.code_search.jobs.requeued'));
    loadData();
  };

  const columns: TableColumnsType<CodeJob> = [
    {
      dataIndex: 'kind',
      title: t('page.code_search.jobs.columns.kind'),
      width: 110
    },
    {
      dataIndex: 'status',
      render: (status: CodeJobStatus) => <Tag color={STATUS_COLOR[status]}>{status.toUpperCase()}</Tag>,
      title: t('page.code_search.jobs.columns.status'),
      width: 120
    },
    {
      dataIndex: 'id',
      ellipsis: true,
      title: t('page.code_search.jobs.columns.id')
    },
    {
      render: (_, record) => `${record.attempts}/${record.max_attempts}`,
      title: t('page.code_search.jobs.columns.attempts'),
      width: 100
    },
    {
      dataIndex: 'stats',
      ellipsis: true,
      render: (stats?: Record<string, number>) =>
        stats && Object.keys(stats).length > 0 ? JSON.stringify(stats) : '—',
      title: t('page.code_search.jobs.columns.stats')
    },
    {
      dataIndex: 'created_at',
      render: (value?: string) => (value ? new Date(value).toLocaleString() : '—'),
      title: t('page.code_search.jobs.columns.createdAt'),
      width: 180
    },
    {
      fixed: 'right',
      render: (_, record) => (
        <Space size={4}>
          <Button
            icon={<FileTextOutlined />}
            size="small"
            onClick={() => openLogs(record.id)}
          >
            {t('page.code_search.jobs.logs')}
          </Button>
          {record.error && (
            <Button
              danger
              size="small"
              onClick={() => setErrorModal(record)}
            >
              {t('page.code_search.jobs.error')}
            </Button>
          )}
          {record.status === 'failed' && canManage && (
            <Button
              loading={retryingId === record.id}
              size="small"
              type="primary"
              onClick={() => handleRetry(record.id)}
            >
              {t('page.code_search.jobs.retry')}
            </Button>
          )}
        </Space>
      ),
      title: t('common.operation'),
      width: 240
    }
  ];

  return (
    <div className="flex flex-col gap-16px">
      <Row gutter={[12, 12]}>
        {(['queued', 'running', 'succeeded', 'failed'] as CodeJobStatus[]).map(key => (
          <Col
            key={key}
            md={6}
            sm={12}
            xs={12}
          >
            <Card size="small">
              <Statistic
                title={key.toUpperCase()}
                value={summary[key]}
              />
            </Card>
          </Col>
        ))}
      </Row>

      <div className="flex flex-wrap items-center justify-between gap-12px">
        <Segmented<'all' | CodeJobStatus>
          value={statusFilter}
          options={[
            { label: t('page.code_search.jobs.all'), value: 'all' },
            { label: 'Queued', value: 'queued' },
            { label: 'Running', value: 'running' },
            { label: 'Succeeded', value: 'succeeded' },
            { label: 'Failed', value: 'failed' }
          ]}
          onChange={value => setStatusFilter(value)}
        />
        <Button
          icon={<ReloadOutlined />}
          loading={loading}
          onClick={loadData}
        >
          {t('common.refresh')}
        </Button>
      </div>

      <Table<CodeJob>
        columns={columns}
        dataSource={jobs}
        loading={loading}
        pagination={{ pageSize: 20 }}
        rowKey="id"
        scroll={{ x: 960 }}
        size="small"
      />

      <Modal
        open={Boolean(logModal.jobId)}
        title={t('page.code_search.jobs.logsTitle', { jobId: logModal.jobId ?? '' })}
        width={820}
        footer={[
          <Button
            key="refresh"
            icon={<ReloadOutlined />}
            onClick={() => logModal.jobId && openLogs(logModal.jobId)}
          >
            {t('common.refresh')}
          </Button>,
          <Button
            key="close"
            type="primary"
            onClick={() => setLogModal({ events: [], jobId: null, loading: false })}
          >
            {t('common.close')}
          </Button>
        ]}
        onCancel={() => setLogModal({ events: [], jobId: null, loading: false })}
      >
        <Spin spinning={logModal.loading}>
          {logModal.events.length === 0 ? (
            <Empty description={t('page.code_search.jobs.noLogs')} />
          ) : (
            <div className="max-h-420px overflow-auto rounded-6px bg-[#f6f8fa] p-12px text-12px font-mono dark:bg-[#141414]">
              {logModal.events.map(ev => (
                <div
                  className="mb-4px whitespace-pre-wrap break-all"
                  key={ev.id}
                >
                  <span className="mr-8px text-[#888]">{new Date(ev.created_at).toLocaleString()}</span>
                  <Tag
                    className="mr-8px"
                    color={LEVEL_COLOR[ev.level.toLowerCase()] ?? 'default'}
                  >
                    {ev.level.toUpperCase()}
                  </Tag>
                  <span>{ev.message}</span>
                </div>
              ))}
            </div>
          )}
        </Spin>
      </Modal>

      <Modal
        footer={null}
        open={Boolean(errorModal)}
        title={t('page.code_search.jobs.errorTitle', { jobId: errorModal?.id ?? '' })}
        width={720}
        onCancel={() => setErrorModal(null)}
      >
        <pre className="m-0 max-h-360px overflow-auto rounded-6px bg-[#fff2f0] p-12px text-12px font-mono dark:bg-[#2a1215]">
          {errorModal?.error}
        </pre>
      </Modal>
    </div>
  );
}
