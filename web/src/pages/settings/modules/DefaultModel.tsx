import { Button, Form, Spin } from 'antd';
import '../index.scss';
import { fetchSettings, updateSettings } from '@/service/api/server';
import { useLoading, useRequest } from '@sa/hooks';
import { searchModelPovider } from '@/service/api/model-provider';
import { formatESSearchResult } from '@/service/request/es';
import { setDefaultModel } from '@/store/slice/server';
import ModelSelect from '@/pages/ai-assistant/modules/ModelSelect';
import { ChevronDown, ChevronUp } from 'lucide-react';

type ModelProviderItem = any;

const findModel = (provider: ModelProviderItem, value: any) => {
  return (provider?.models || []).find((model: any) => {
    const matchesName = value.name !== undefined && model.name === value.name;
    const matchesID = value.id !== undefined &&
      (model.id === value.id ||
        `${provider.id}_${model.name}` === value.id ||
        ((value.provider_id !== undefined || value.providerId !== undefined || value.provider !== undefined) &&
          model.name === value.id));
    return matchesName || matchesID;
  });
};

const findProviderAndModel = (value: any, providers: ModelProviderItem[]) => {
  let provider = providers.find((item: any) =>
    item.id === value.provider_id || item.id === value.providerId || item.id === value.provider
  );
  let model = provider ? findModel(provider, value) : null;

  if (!provider && typeof value.id === 'string') {
    // Composite IDs are provider ID + "_" + model name. Match the complete
    // provider prefix instead of splitting at the first underscore: provider
    // IDs such as gitee_ai and model names such as my_model both contain it.
    const candidates = providers
      .filter((item: any) => value.id.startsWith(`${item.id}_`))
      .sort((a: any, b: any) => b.id.length - a.id.length);
    for (const candidate of candidates) {
      const modelName = value.id.slice(candidate.id.length + 1);
      const candidateModel = (candidate.models || []).find((item: any) =>
        item.name === modelName || item.id === value.id || item.name === value.name
      );
      provider = candidate;
      model = candidateModel || null;
      if (model) break;
    }
  }

  if (!provider || !model) {
    for (const item of providers) {
      const candidate = (item.models || []).find((modelItem: any) =>
        (value.id !== undefined && (modelItem.id === value.id || modelItem.name === value.id)) ||
        (value.name !== undefined && modelItem.name === value.name)
      );
      if (candidate) {
        provider = item;
        model = candidate;
        break;
      }
    }
  }

  return { provider, model };
};

const embeddingDimensionForSelection = (value: any, providers: ModelProviderItem[]) => {
  if (!value || typeof value !== 'object') return 0;
  const { model } = findProviderAndModel(value, providers);
  return Number(value.dimension ?? value.model?.dimension ?? model?.dimension) || 0;
};

const hasModelIdentity = (value: any) => {
  return Boolean(value.id || value.name || value.provider_id || value.providerId || value.provider);
};

const mapDefaultModelValue = (value: any, key: string, providers: ModelProviderItem[]) => {
  if (!value || typeof value !== 'object') return value;
  if (!hasModelIdentity(value)) {
    return value;
  }

  const { provider, model } = findProviderAndModel(value, providers);
  if (provider && model) {
    return {
      provider_id: provider.id,
      id: `${provider.id}_${model.name}`,
      name: model.name,
      ...(key === 'embedding_model' ? { dimension: value.dimension ?? model.dimension ?? 0 } : {})
    };
  }

  if (value.provider_id && value.id) {
    // Settings are persisted as ModelId{provider_id, id: model name}. Keep
    // that name intact when the provider is not in the current catalog; only
    // an already-composite value with an explicit name needs no reconstruction.
    const hasExplicitName = typeof value.name === 'string' && value.name.length > 0;
    const name = hasExplicitName ? value.name : String(value.id);
    const prefix = `${value.provider_id}_`;
    const id = hasExplicitName && String(value.id).startsWith(prefix)
      ? String(value.id)
      : `${prefix}${name}`;
    return {
      provider_id: value.provider_id,
      id,
      name,
      ...(key === 'embedding_model' ? { dimension: value.dimension ?? 0 } : {})
    };
  }

  return value;
};

const formatDefaultModelValues = (params: any, providers: ModelProviderItem[]) => {
  return Object.keys(params).reduce((acc: any, key: string) => {
    const value = params[key];
    if (value && typeof value === 'object' && (value.name !== undefined || value.provider_id !== undefined)) {
      acc[key] = {};
      if (value.name !== undefined || value.id !== undefined) acc[key].id = value.name ?? value.id;
      if (value.provider_id !== undefined) acc[key].provider_id = value.provider_id;
      if (key === 'embedding_model') {
        acc[key].dimension = embeddingDimensionForSelection(value, providers);
      }
    } else {
      acc[key] = value;
    }
    return acc;
  }, {});
};

interface ModelSelectItemProps {
  readonly label: string;
  readonly desc?: string;
  readonly name: string;
  readonly modelProviderList?: ModelProviderItem[];
  readonly type?: string;
  readonly onRefresh?: () => void;
}

const ModelSelectItem = ({ label, desc, name, modelProviderList = [], type, onRefresh }: ModelSelectItemProps) => {
  const providers = useMemo(() => {
    if (!type) return modelProviderList;
    return modelProviderList.map(item => ({
      ...item,
      models: item.models?.filter((model: any) => model.type === type)
    }));
  }, [modelProviderList, type]);

  return (
    <Form.Item label=' '>
      <div className='m-b-4px'>{label}</div>
      {desc && <div className='m-b-8px color-[var(--ant-color-text-tertiary)]'>{desc}</div>}
      <Form.Item noStyle name={name}>
        <ModelSelect
          providers={providers}
          showSettings={false}
          showTemplate={false}
          onRefresh={onRefresh}
          allowClear
        />
      </Form.Item>
    </Form.Item>
  );
};

const DefaultModel = memo(() => {
  const [form] = Form.useForm();
  const { t } = useTranslation();
  const { hasAuth } = useAuth();
  const permissions = {
    update: hasAuth('coco#system/update'),
    fetchModelProviders: hasAuth('coco#model_provider/search')
  };

  const { endLoading, loading, startLoading } = useLoading();
  const [modelProviderList, setModelProviderList] = useState<ModelProviderItem[]>([]);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const dispatch = useAppDispatch();

  const { data, loading: dataLoading, run } = useRequest(fetchSettings, { manual: true });

  const fetchModelProvider = async () => {
    startLoading();
    try {
      const res = await searchModelPovider({ from: 0, size: 10000, filter: { enabled: [true] } });
      if (res?.data) {
        const newResult = formatESSearchResult(res.data);
        setModelProviderList(newResult.data as ModelProviderItem[]);
      }
    } finally {
      endLoading();
    }
  };

  useEffect(() => {
    run();
    if (permissions.fetchModelProviders) {
      fetchModelProvider();
    }
  }, []);

  const onModelRefresh = useMemo(() => {
    if (!permissions.fetchModelProviders) return undefined;
    return () => {
      fetchModelProvider();
    };
  }, [permissions.fetchModelProviders]);

  const handleSubmit = async () => {
    const params = await form.validateFields();
    startLoading();
    try {
      const defaultModel = formatDefaultModelValues(params, modelProviderList);
      const result = await updateSettings({ default_model: defaultModel });
      if (result?.data?.acknowledged) {
        dispatch(setDefaultModel(defaultModel));
        window.$message?.success(t('common.updateSuccess'));
      }
    } finally {
      endLoading();
    }
  };

  useMount(() => {
    run();
  });

  useEffect(() => {
    if (data?.default_model) {
      const mapped = Object.keys(data.default_model).reduce((acc: any, key: string) => {
        acc[key] = mapDefaultModelValue(data.default_model[key], key, modelProviderList);
        return acc;
      }, {});
      form.setFieldsValue(mapped);
    }
  }, [JSON.stringify(data), modelProviderList]);

  return (
    <ListContainer>
      <Spin spinning={dataLoading || loading}>
        <Form className='settings-form py-24px' colon={false} form={form} labelAlign='left'>
          <Form.Item
            label={(
              <span className='color-[var(--ant-color-text-tertiary)]'>
                {t('page.settings.default_model.labels.default_model')}
              </span>
            )}
          >
            <div className='color-[var(--ant-color-text-tertiary)]'>{t('page.settings.default_model.labels.default_model_desc')}</div>
          </Form.Item>
          <ModelSelectItem
            label={t('page.guide.languageModel.title')}
            desc={t('page.guide.languageModel.desc')}
            name='language_model'
            modelProviderList={modelProviderList}
            type='language'
            onRefresh={onModelRefresh}
          />
          <ModelSelectItem
            label={t('page.guide.visionModel.title')}
            desc={t('page.guide.visionModel.desc')}
            name='vision_model'
            modelProviderList={modelProviderList}
            type='vision'
            onRefresh={onModelRefresh}
          />
          <ModelSelectItem
            label={t('page.guide.embeddingModel.title')}
            desc={t('page.guide.embeddingModel.desc')}
            name='embedding_model'
            modelProviderList={modelProviderList}
            type='embedding'
            onRefresh={onModelRefresh}
          />
          <Form.Item label=' '>
            <Button className='p-0' type='link' onClick={() => setShowAdvanced(!showAdvanced)}>
              {t('common.advanced')} {showAdvanced ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </Button>
          </Form.Item>
          {showAdvanced ? (
            <>
              <Form.Item
                label={<span className='color-[var(--ant-color-text-tertiary)]'>{t('page.settings.default_model.labels.ai_assistant')}</span>}
              >
                <div className='color-[var(--ant-color-text-tertiary)]'>{t('page.settings.default_model.labels.ai_assistant_desc')}</div>
              </Form.Item>
              <ModelSelectItem
                label={t('page.settings.default_model.labels.intent_analysis_model')}
                name='intent_analysis_model'
                modelProviderList={modelProviderList}
                type='language'
                onRefresh={onModelRefresh}
              />
              <ModelSelectItem
                label={t('page.settings.default_model.labels.picking_doc_model')}
                name='picking_doc_model'
                modelProviderList={modelProviderList}
                type='language'
                onRefresh={onModelRefresh}
              />
              <ModelSelectItem
                label={t('page.settings.default_model.labels.picking_tool_model')}
                name='picking_tool_model'
                modelProviderList={modelProviderList}
                type='language'
                onRefresh={onModelRefresh}
              />
              <ModelSelectItem
                label={t('page.settings.default_model.labels.answering_model')}
                name='answering_model'
                modelProviderList={modelProviderList}
                type='language'
                onRefresh={onModelRefresh}
              />
            </>
          ) : null}
          {permissions.update ? (
            <Form.Item label=' '>
              <Button type='primary' onClick={() => handleSubmit()}>
                {t('common.update')}
              </Button>
            </Form.Item>
          ) : null}
        </Form>
      </Spin>
    </ListContainer>
  );
});

export default DefaultModel;
