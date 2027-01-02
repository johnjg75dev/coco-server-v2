import { Alert, Button, Form, Spin } from 'antd';
import type { FormInstance } from 'antd/lib';

import { fetchSetupModelCatalog, setup } from '@/service/api/guide';
import type { SetupModelProvider } from '@/service/api/guide';

import { CUSTOM_MODEL_ID, CUSTOM_PROVIDER_ID, ModelForm } from './DefaultModel';
import UserForm from './UserForm';

type ModelKey = 'embedding' | 'language' | 'vision';

const hasModelInput = (selection: any) => {
  if (!selection) return false;
  return Boolean(
    selection.model_provider?.id ||
    selection.model_provider?.name ||
    selection.model_id ||
    selection.model?.id ||
    selection.dimension ||
    selection.api_token
  );
};

const formatModelValues = (values: any, providers: SetupModelProvider[], role: ModelKey) => {
  if (!values) return values;
  const { model_id, model, model_provider, dimension, ...rest } = values;
  const { id, ...restProvider } = model_provider || {};
  const provider = providers.find(item => item.id === id);
  const selectedModel = provider?.models?.find(
    item => item.name === model_id || item.name === model?.id
  );
  const outputDimension = dimension || selectedModel?.dimension;
  const useModelDefinition = !model_id || model_id === CUSTOM_MODEL_ID || id === 'sentence-transformers';
  let normalizedModel = model ? { ...model } : undefined;
  if (useModelDefinition && model_id && !normalizedModel) {
    normalizedModel = { id: model_id === CUSTOM_MODEL_ID ? model?.id : model_id };
  }
  if (normalizedModel && outputDimension) {
    normalizedModel.dimension = outputDimension;
  }
  const outputProvider = id === CUSTOM_PROVIDER_ID
    ? { ...restProvider, client_id: `${id}:${role}` }
    : model_provider;
  return {
    ...rest,
    ...(outputDimension ? { dimension: outputDimension } : {}),
    model_provider: outputProvider,
    ...(useModelDefinition ? { model: normalizedModel } : { model_id })
  };
};

const findSelectedModel = (providers: SetupModelProvider[], providerID?: string, selection?: any) => {
  return providers
    .find(item => item.id === providerID)
    ?.models?.find(item => item.name === selection?.model_id || item.name === selection?.model?.id);
};

const isLocalProvider = (providerID?: string, provider?: SetupModelProvider, selection?: any) => {
  return providerID === 'sentence-transformers' ||
    provider?.api_type === 'ollama' ||
    (providerID === CUSTOM_PROVIDER_ID && selection?.model_provider?.api_type === 'ollama');
};

const requiresDimension = ({ key, providerID, selection, selectedModel }: {
  key: ModelKey;
  providerID?: string;
  selection?: any;
  selectedModel?: { dimension?: number };
}) => {
  return key === 'embedding' &&
    (providerID === 'sentence-transformers' || providerID === CUSTOM_PROVIDER_ID) &&
    !selection?.dimension &&
    !selectedModel?.dimension;
};

const Guide = memo(() => {
  const [accountForm] = Form.useForm();
  const [languageForm] = Form.useForm();
  const [visionForm] = Form.useForm();
  const [embeddingForm] = Form.useForm();
  const [providers, setProviders] = useState<SetupModelProvider[]>([]);
  const [catalogWarning, setCatalogWarning] = useState('');
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const apiTokenCache = useRef<Record<string, string>>({});
  const router = useRouterPush();
  const { t } = useTranslation();

  const modelForms: Record<ModelKey, FormInstance> = {
    language: languageForm,
    vision: visionForm,
    embedding: embeddingForm
  };

  const sections: Array<{ key: ModelKey; title: string; desc: string }> = [
    {
      key: 'language',
      title: t('page.guide.languageModel.title'),
      desc: t('page.guide.languageModel.desc')
    },
    {
      key: 'vision',
      title: t('page.guide.visionModel.title'),
      desc: t('page.guide.visionModel.desc')
    },
    {
      key: 'embedding',
      title: t('page.guide.embeddingModel.title'),
      desc: t('page.guide.embeddingModel.desc')
    }
  ];

  const loadCatalog = async () => {
    setCatalogLoading(true);
    setCatalogWarning('');
    const { data, error } = await fetchSetupModelCatalog(accountForm.getFieldValue('language'));
    if (data?.providers) {
      setProviders(data.providers);
      setCatalogWarning(data.catalog_warning || '');
    } else if (error) {
      setCatalogWarning(t('page.guide.catalogError'));
    }
    setCatalogLoading(false);
  };

  useEffect(() => {
    loadCatalog();
  }, []);

  const validateModelSection = async (key: ModelKey) => {
    const form = modelForms[key];
    let selection = form.getFieldsValue()[key];
    // An empty section means "configure later". Once the user starts filling
    // it in, use the same required-field validation as the settings wizard.
    if (!hasModelInput(selection)) return null;
    selection = (await form.validateFields())[key];

    const providerID = selection?.model_provider?.id;
    const provider = providers.find(item => item.id === providerID);
    if (!isLocalProvider(providerID, provider, selection) && !selection?.api_token) {
      throw new Error(t('page.guide.apiTokenRequired'));
    }
    const selectedModel = findSelectedModel(providers, providerID, selection);
    if (requiresDimension({ key, providerID, selection, selectedModel })) {
      throw new Error(t('page.guide.dimensionRequired'));
    }
    return selection;
  };

  const handleSubmit = async () => {
    try {
      setSubmitting(true);
      setSubmitError('');
      const account = await accountForm.validateFields();
      const defaultModel: Record<string, any> = {};
      const keys = Object.keys(modelForms) as ModelKey[];
      const selections = await Promise.all(keys.map(key => validateModelSection(key)));
      keys.forEach((key, index) => {
        const selection = selections[index];
        if (selection?.model_provider?.id) {
          defaultModel[`${key}_model`] = formatModelValues(selection, providers, key);
        }
      });

      const { error } = await setup({
        name: account.name,
        email: account.email,
        password: account.password,
        language: account.language,
        default_model: defaultModel
      });
      if (error) {
        setSubmitError((error as any)?.message || t('page.guide.catalogError'));
      } else {
        router.routerPushByKey('login');
      }
    } catch (error) {
      // Ant Design displays field validation errors. Keep custom validation
      // and request errors visible without clearing the entered values.
      if (error instanceof Error && error.message) {
        setSubmitError(error.message);
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="size-full overflow-auto px-6 py-8 md:px-10">
      <div className="mx-auto w-full max-w-720px">
        <UserForm form={accountForm} showSubmit={false} />

        {submitError ? (
          <Alert className="m-b-24px" showIcon type="error" message={submitError} />
        ) : null}

        {catalogWarning ? (
          <Alert
            className="m-b-24px"
            showIcon
            type="warning"
            message={catalogWarning}
            action={providers.length === 0 ? <Button size="small" onClick={loadCatalog}>{t('common.refresh')}</Button> : undefined}
          />
        ) : null}

        <Spin spinning={catalogLoading}>
          <div className="flex flex-col gap-20px">
            {sections.map(section => (
              <section
                className="rounded-8px border border-[var(--ant-color-border)] p-20px"
                key={section.key}
              >
                <div className="m-b-4px text-18px color-[var(--ant-color-text-heading)]">{section.title}</div>
                <div className="m-b-20px text-13px color-[var(--ant-color-text-tertiary)]">{section.desc}</div>
                <ModelForm
                  allowCustom
                  apiTokenCache={apiTokenCache}
                  apiTokenRequired={false}
                  form={modelForms[section.key]}
                  name={section.key}
                  modelProviderList={providers}
                />
              </section>
            ))}
          </div>
        </Spin>

        <div className="m-t-24px flex items-center justify-between gap-16px">
          <div className="text-12px color-[var(--ant-color-text-tertiary)]">
            {t('page.guide.setupLaterHint')}
          </div>
          <Button
            loading={submitting}
            size="large"
            type="primary"
            onClick={handleSubmit}
          >
            {t('page.guide.finishSetup')}
          </Button>
        </div>
      </div>
    </div>
  );
});

export default Guide;
