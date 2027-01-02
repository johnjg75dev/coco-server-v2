import { Tabs } from 'antd';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useSearchParams } from 'react-router-dom';

import { useAuth } from '@/hooks/business/auth';

import IngestionTab from './modules/IngestionTab';
import JobsTab from './modules/JobsTab';
import SearchTab from './modules/SearchTab';
import WorkersTab from './modules/WorkersTab';

type TabKey = 'search' | 'ingestion' | 'jobs' | 'workers';

export function Component() {
  const { t } = useTranslation();
  const { hasAuth } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const canManage = Boolean(hasAuth('coco#code_search/update'));

  const initialTab = (searchParams.get('tab') as TabKey) || 'search';
  const [activeKey, setActiveKey] = useState<TabKey>(
    ['search', 'ingestion', 'jobs', 'workers'].includes(initialTab) ? initialTab : 'search'
  );

  const handleChange = (key: string) => {
    const tab = key as TabKey;
    setActiveKey(tab);
    setSearchParams({ tab });
  };

  return (
    <ACard styles={{ body: { padding: '8px 20px 20px' } }}>
      <Tabs
        activeKey={activeKey}
        items={[
          {
            children: <SearchTab canManage={canManage} />,
            key: 'search',
            label: t('page.code_search.tabs.search')
          },
          {
            children: (
              <IngestionTab
                canManage={canManage}
                onJobSubmitted={() => handleChange('jobs')}
              />
            ),
            key: 'ingestion',
            label: t('page.code_search.tabs.ingestion')
          },
          {
            children: (
              <JobsTab
                active={activeKey === 'jobs'}
                canManage={canManage}
              />
            ),
            key: 'jobs',
            label: t('page.code_search.tabs.jobs')
          },
          {
            children: <WorkersTab active={activeKey === 'workers'} />,
            key: 'workers',
            label: t('page.code_search.tabs.workers')
          }
        ]}
        onChange={handleChange}
      />
    </ACard>
  );
}
