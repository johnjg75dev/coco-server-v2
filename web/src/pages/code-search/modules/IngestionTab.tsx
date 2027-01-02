import { Button, Card, Checkbox, Col, Form, Input, InputNumber, Row, Select, message } from 'antd';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  submitCodeIngest,
  type CodeIngestType,
  type IngestAospParams,
  type IngestArxivParams,
  type IngestGithubParams,
  type IngestSiteParams
} from '@/service/api/code-search';

interface IngestionTabProps {
  readonly canManage: boolean;
  readonly onJobSubmitted?: (jobId: string) => void;
}

const DEFAULT_AOSP_PROJECTS =
  'platform/frameworks/base,platform/frameworks/native,platform/system/core,platform/system/security';

export default function IngestionTab({ canManage, onJobSubmitted }: IngestionTabProps) {
  const { t } = useTranslation();
  const [submitting, setSubmitting] = useState<CodeIngestType | null>(null);
  const [arxivMode, setArxivMode] = useState<'ids' | 'query'>('ids');

  const submit = async (
    type: CodeIngestType,
    payload: IngestGithubParams | IngestAospParams | IngestSiteParams | IngestArxivParams
  ) => {
    setSubmitting(type);
    const res = await submitCodeIngest(type, payload);
    setSubmitting(null);
    if (res.error) {
      message.error(t('page.code_search.ingest.submitFailed'));
      return;
    }
    const jobId = res.data?.job_id;
    message.success(t('page.code_search.ingest.submitted', { jobId: jobId ?? '' }));
    if (jobId) {
      onJobSubmitted?.(jobId);
    }
  };

  return (
    <Row gutter={[16, 16]}>
      <Col
        lg={12}
        xs={24}
      >
        <Card
          size="small"
          title={t('page.code_search.ingest.github.title')}
        >
          <p className="mb-12px text-13px text-[#666] dark:text-white/70">
            {t('page.code_search.ingest.github.desc')}
          </p>
          <Form
            disabled={!canManage}
            initialValues={{ ref: 'main' }}
            layout="vertical"
            onFinish={values => submit('github', { ref: values.ref || 'main', repo: values.repo.trim() })}
          >
            <Form.Item
              label={t('page.code_search.ingest.github.repo')}
              name="repo"
              rules={[{ message: t('page.code_search.ingest.github.repoRequired'), required: true }]}
            >
              <Input placeholder="owner/repository" />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.github.ref')}
              name="ref"
            >
              <Input placeholder="main" />
            </Form.Item>
            <Button
              disabled={!canManage}
              htmlType="submit"
              loading={submitting === 'github'}
              type="primary"
            >
              {t('page.code_search.ingest.start')}
            </Button>
          </Form>
        </Card>
      </Col>

      <Col
        lg={12}
        xs={24}
      >
        <Card
          size="small"
          title={t('page.code_search.ingest.site.title')}
        >
          <p className="mb-12px text-13px text-[#666] dark:text-white/70">
            {t('page.code_search.ingest.site.desc')}
          </p>
          <Form
            disabled={!canManage}
            initialValues={{ max_pages: 20 }}
            layout="vertical"
            onFinish={values =>
              submit('site', {
                max_pages: values.max_pages,
                url: values.url.trim()
              })
            }
          >
            <Form.Item
              label={t('page.code_search.ingest.site.url')}
              name="url"
              rules={[
                { message: t('page.code_search.ingest.site.urlRequired'), required: true },
                { message: t('page.code_search.ingest.site.urlInvalid'), type: 'url' }
              ]}
            >
              <Input placeholder="https://example.com/docs" />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.site.maxPages')}
              name="max_pages"
            >
              <InputNumber
                className="w-full"
                max={1000}
                min={1}
              />
            </Form.Item>
            <Button
              disabled={!canManage}
              htmlType="submit"
              loading={submitting === 'site'}
              type="primary"
            >
              {t('page.code_search.ingest.start')}
            </Button>
          </Form>
        </Card>
      </Col>

      <Col
        lg={12}
        xs={24}
      >
        <Card
          size="small"
          title={t('page.code_search.ingest.aosp.title')}
        >
          <p className="mb-12px text-13px text-[#666] dark:text-white/70">
            {t('page.code_search.ingest.aosp.desc')}
          </p>
          <Form
            disabled={!canManage}
            initialValues={{
              allow_full: false,
              branch: 'android-latest-release',
              manifest_url: 'https://android.googlesource.com/platform/manifest',
              projects: DEFAULT_AOSP_PROJECTS
            }}
            layout="vertical"
            onFinish={values =>
              submit('aosp', {
                allow_full: Boolean(values.allow_full),
                branch: values.branch?.trim() || undefined,
                manifest_url: values.manifest_url?.trim() || undefined,
                projects: (values.projects || '')
                  .split(',')
                  .map((p: string) => p.trim())
                  .filter(Boolean)
              })
            }
          >
            <Form.Item
              label={t('page.code_search.ingest.aosp.branch')}
              name="branch"
            >
              <Input />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.aosp.manifestUrl')}
              name="manifest_url"
            >
              <Input />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.aosp.projects')}
              name="projects"
            >
              <Input.TextArea rows={3} />
            </Form.Item>
            <Form.Item
              name="allow_full"
              valuePropName="checked"
            >
              <Checkbox>{t('page.code_search.ingest.aosp.allowFull')}</Checkbox>
            </Form.Item>
            <Button
              disabled={!canManage}
              htmlType="submit"
              loading={submitting === 'aosp'}
              type="primary"
            >
              {t('page.code_search.ingest.start')}
            </Button>
          </Form>
        </Card>
      </Col>

      <Col
        lg={12}
        xs={24}
      >
        <Card
          size="small"
          title={t('page.code_search.ingest.arxiv.title')}
        >
          <p className="mb-12px text-13px text-[#666] dark:text-white/70">
            {t('page.code_search.ingest.arxiv.desc')}
          </p>
          <Form
            disabled={!canManage}
            initialValues={{ include_pdf: true, max_results: 5, mode: 'ids' }}
            layout="vertical"
            onFinish={values => {
              const isIds = arxivMode === 'ids';
              return submit('arxiv', {
                include_pdf: Boolean(values.include_pdf),
                max_results: values.max_results,
                paper_ids: isIds
                  ? (values.input || '')
                      .split(/[,\s]+/)
                      .map((id: string) => id.trim())
                      .filter(Boolean)
                  : null,
                query: isIds ? null : values.input?.trim() || null
              });
            }}
          >
            <Form.Item
              label={t('page.code_search.ingest.arxiv.mode')}
              name="mode"
            >
              <Select
                options={[
                  { label: t('page.code_search.ingest.arxiv.modeIds'), value: 'ids' },
                  { label: t('page.code_search.ingest.arxiv.modeQuery'), value: 'query' }
                ]}
                onChange={value => setArxivMode(value)}
              />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.arxiv.input')}
              name="input"
              rules={[{ message: t('page.code_search.ingest.arxiv.inputRequired'), required: true }]}
            >
              <Input placeholder={arxivMode === 'ids' ? '1706.03762, hep-th/9901001' : 'cat:cs.AI'} />
            </Form.Item>
            <Form.Item
              label={t('page.code_search.ingest.arxiv.maxResults')}
              name="max_results"
            >
              <InputNumber
                className="w-full"
                max={25}
                min={1}
              />
            </Form.Item>
            <Form.Item
              name="include_pdf"
              valuePropName="checked"
            >
              <Checkbox>{t('page.code_search.ingest.arxiv.includePdf')}</Checkbox>
            </Form.Item>
            <Button
              disabled={!canManage}
              htmlType="submit"
              loading={submitting === 'arxiv'}
              type="primary"
            >
              {t('page.code_search.ingest.start')}
            </Button>
          </Form>
        </Card>
      </Col>
    </Row>
  );
}
