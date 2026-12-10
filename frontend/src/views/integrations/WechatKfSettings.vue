<template>
  <div class="wechat-kf">
    <div class="wechat-kf__icon" aria-hidden="true"><t-icon name="chat" /></div>
    <div class="wechat-kf__summary">
      <h3>{{ t('integrations.wechatKf.title') }}</h3>
      <p>{{ t('integrations.wechatKf.description') }}</p>
    </div>
    <t-tag v-if="settings" :theme="settings.configured ? 'success' : 'default'" variant="light">
      {{ t(settings.configured ? 'integrations.wechatKf.ready' : 'integrations.wechatKf.pending') }}
    </t-tag>
    <t-button v-if="canConfigure" variant="outline" @click="openSettings">{{ t('integrations.wechatKf.edit') }}</t-button>
    <t-tag v-else theme="default" variant="light">{{ t('integrations.wechatKf.adminRequired') }}</t-tag>
  </div>

  <SettingDrawer
    v-if="canConfigure"
    v-model:visible="visible"
    :title="t('integrations.wechatKf.title')"
    :description="t('integrations.wechatKf.description')"
    icon="chat"
    width="560px"
    :confirm-disabled="loading || saving || testing || loadingAccounts || !loaded"
    :confirm-loading="saving"
    :cancel-disabled="saving"
    :close-on-overlay-click="!saving"
    :close-on-esc-keydown="!saving"
    @confirm="saveSettings"
  >
    <template #footer-left>
      <t-button v-if="loaded" variant="outline" :loading="testing" :disabled="saving || testing || loadingAccounts" @click="testConnections">
        {{ t('integrations.wechatKf.test') }}
      </t-button>
    </template>
    <div v-if="loading" class="wechat-kf__loading"><t-loading size="small" /></div>
    <div v-else-if="!loaded" class="wechat-kf__error" role="alert">
      <p>{{ t('integrations.wechatKf.loadError') }}</p>
      <t-button variant="outline" @click="loadSettings">{{ t('integrations.wechatKf.retry') }}</t-button>
    </div>
    <form v-else class="wechat-kf__form" @submit.prevent="saveSettings">
      <div v-if="error" class="wechat-kf__error" role="alert">{{ error }}</div>
      <fieldset v-for="group in fieldGroups" :key="group.title" :disabled="saving || testing || loadingAccounts">
        <legend>{{ t(`integrations.wechatKf.${group.title}`) }}</legend>
        <label v-for="field in group.fields" :key="field.name" class="wechat-kf__field">
          <span>{{ t(`integrations.wechatKf.${field.label}`) }}</span>
          <t-select
            v-if="field.name === 'WEKNORA_KNOWLEDGE_BASE_IDS'"
            v-model="selectedKnowledgeBaseIds"
            :aria-label="t('integrations.wechatKf.knowledgeIds')"
            :placeholder="t('integrations.wechatKf.knowledgePlaceholder')"
            :options="knowledgeBaseOptions"
            :loading="knowledgeBasesLoading"
            :disabled="saving || testing || loadingAccounts"
            multiple
            filterable
            clearable
          />
          <t-select
            v-else-if="field.name === 'WECHAT_KF_OPEN_KFID' && accountOptions.length"
            v-model="form[field.name]"
            :aria-label="t('integrations.wechatKf.accountId')"
            :options="accountOptions"
            :disabled="saving || testing || loadingAccounts"
            filterable
            @change="connectionResults = undefined"
          />
          <input
            v-else
            v-model="form[field.name]"
            :type="field.secret ? 'password' : 'text'"
            :autocomplete="field.secret ? 'new-password' : 'off'"
            :placeholder="field.secret && settings?.secrets[field.name] ? t('integrations.wechatKf.keepSecret') : ''"
            spellcheck="false"
            autocapitalize="none"
            @input="onFieldInput(field.name)"
          />
          <small v-if="field.hint" class="wechat-kf__input-hint">{{ t(`integrations.wechatKf.${field.hint}`) }}</small>
          <div v-if="field.name === 'WECHAT_KF_OPEN_KFID'" class="wechat-kf__account-actions">
            <t-button type="button" variant="outline" size="small" :loading="loadingAccounts" @click="loadAccounts">
              {{ t('integrations.wechatKf.fetchAccounts') }}
            </t-button>
            <small v-if="accountListEmpty" class="wechat-kf__input-hint" role="status">{{ t('integrations.wechatKf.noAccounts') }}</small>
          </div>
        </label>
        <p v-if="group.hint" class="wechat-kf__field-hint">{{ t(`integrations.wechatKf.${group.hint}`) }}</p>
        <div v-if="group.title === 'knowledgeSection' && knowledgeBasesError" class="wechat-kf__field-hint" role="alert">
          {{ t('integrations.wechatKf.knowledgeLoadError') }}
          <t-button type="button" variant="text" size="small" @click="loadKnowledgeBases">
            {{ t('integrations.wechatKf.retry') }}
          </t-button>
        </div>
      </fieldset>
      <div class="wechat-kf__callback">
        <strong>{{ t('integrations.wechatKf.callback') }}</strong>
        <div class="wechat-kf__callback-address">
          <code>{{ callbackAddress }}</code>
          <t-button size="small" variant="text" @click="copyCallback">{{ t('common.copy') }}</t-button>
        </div>
        <p>{{ t(callbackUsesHttps ? 'integrations.wechatKf.callbackPublicHint' : 'integrations.wechatKf.callbackHint') }}</p>
      </div>
      <ul v-if="connectionResults" class="wechat-kf__checks" aria-live="polite">
        <li v-for="check in connectionItems" :key="check.label">
          <t-icon :name="check.result.ok ? 'check-circle' : 'error-circle'" :class="check.result.ok ? 'wechat-kf__check-ok' : 'wechat-kf__error'" />
          <div><strong>{{ t(check.label) }}</strong><p>{{ check.result.message }}</p></div>
        </li>
      </ul>
    </form>
  </SettingDrawer>
</template>

<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { MessagePlugin } from 'tdesign-vue-next'
import SettingDrawer from '@/components/settings/SettingDrawer.vue'
import { useChatResourcesStore } from '@/stores/chatResources'
import { copyWithToast } from '@/utils/clipboard'
import { get, post, put } from '@/utils/request'

defineProps<{ canConfigure: boolean }>()

interface SettingsState {
  configured: boolean
  values: Record<string, string>
  secrets: Record<string, boolean>
}

type SettingsResponse = { success: boolean; data: SettingsState; message?: string }
type ConnectionResult = { ok: boolean; message: string }
type ConnectionResults = { wechat: ConnectionResult; weknora: ConnectionResult }
type ConnectionResponse = { success: boolean; data: ConnectionResults; message?: string }
type AccountListResponse = { success: boolean; data: { open_kfid: string; name: string }[]; message?: string }

const settingsPath = '/api/v1/system/admin/wechat-kf/settings'
const testPath = '/api/v1/system/admin/wechat-kf/test'
const accountsPath = '/api/v1/system/admin/wechat-kf/accounts'
const callbackPath = '/api/v1/wechat-kf/callback'
const callbackUsesHttps = window.location.protocol === 'https:'
const callbackAddress = callbackUsesHttps ? `${window.location.origin}${callbackPath}` : callbackPath
const fieldGroups = [
  { title: 'accountSection', hint: 'accountHelp', fields: [
    { name: 'WECHAT_KF_CORP_ID', label: 'corpId' },
    { name: 'WECHAT_KF_SECRET', label: 'secret', secret: true },
    { name: 'WECHAT_KF_OPEN_KFID', label: 'accountId', hint: 'accountIdHint' },
    { name: 'WECHAT_KF_CALLBACK_TOKEN', label: 'callbackToken', secret: true },
    { name: 'WECHAT_KF_ENCODING_AES_KEY', label: 'encodingKey', secret: true },
  ] },
  { title: 'knowledgeSection', fields: [
    { name: 'WEKNORA_BASE_URL', label: 'baseUrl', hint: 'baseUrlHint' },
    { name: 'WEKNORA_API_KEY', label: 'apiKey', hint: 'apiKeyHint', secret: true },
    { name: 'WEKNORA_KNOWLEDGE_BASE_IDS', label: 'knowledgeIds', hint: 'knowledgeHint' },
  ] },
]

const { t } = useI18n()
const chatResources = useChatResourcesStore()
const settings = ref<SettingsState>()
const form = reactive<Record<string, string>>({})
const visible = ref(false)
const loaded = ref(false)
const loading = ref(false)
const saving = ref(false)
const testing = ref(false)
const loadingAccounts = ref(false)
const accountListEmpty = ref(false)
const accountOptions = ref<{ label: string; value: string }[]>([])
const connectionResults = ref<ConnectionResults>()
const knowledgeBasesLoading = ref(false)
const knowledgeBasesError = ref(false)

/** Convert between the selectable IDs and the format used by saved settings. */
const selectedKnowledgeBaseIds = computed<string[]>({
  get: () => (form.WEKNORA_KNOWLEDGE_BASE_IDS || '').split(',').map(id => id.trim()).filter(Boolean),
  set: (ids) => {
    form.WEKNORA_KNOWLEDGE_BASE_IDS = ids.join(',')
    connectionResults.value = undefined
  },
})

/** Keep saved selections visible even when their names are unavailable in this space. */
const knowledgeBaseOptions = computed(() => {
  const options = chatResources.rawKnowledgeBases.map((kb) => ({ label: kb.name || String(kb.id), value: String(kb.id) }))
  const availableIds = new Set(options.map(option => option.value))
  return options.concat(selectedKnowledgeBaseIds.value.filter(id => !availableIds.has(id)).map(id => ({ label: id, value: id })))
})

const connectionItems = computed(() => connectionResults.value ? [
  { label: 'integrations.wechatKf.accountSection', result: connectionResults.value.wechat },
  { label: 'integrations.wechatKf.knowledgeSection', result: connectionResults.value.weknora },
] : [])
const error = ref('')
let loadGeneration = 0

/** Load public fields and clear any credential values typed during the last edit. */
function setSettings(state: SettingsState) {
  settings.value = state
  connectionResults.value = undefined
  accountOptions.value = []
  accountListEmpty.value = false
  for (const group of fieldGroups) {
    for (const field of group.fields) {
      form[field.name] = field.secret ? '' : state.values[field.name] ?? ''
    }
  }
}

/** Discard results that refer to previous credentials. */
function onFieldInput(name: string) {
  connectionResults.value = undefined
  if (name === 'WECHAT_KF_CORP_ID' || name === 'WECHAT_KF_SECRET') {
    accountOptions.value = []
    accountListEmpty.value = false
  }
}

/** Reload the configuration through the existing WeKnora session. */
async function loadSettings() {
  const generation = ++loadGeneration
  loading.value = true
  loaded.value = false
  error.value = ''
  try {
    const response = await get<SettingsResponse>(settingsPath)
    if (generation === loadGeneration && visible.value && response.success && response.data) {
      setSettings(response.data)
      loaded.value = true
    }
  } catch {
    // The drawer displays a retry action when loading fails.
  } finally {
    if (generation === loadGeneration) loading.value = false
  }
}

/** Open the native settings drawer and fetch the latest persisted values. */
function openSettings() {
  visible.value = true
  void loadSettings()
  void loadKnowledgeBases()
}

/** Refresh the current space's knowledge bases independently of the saved settings. */
async function loadKnowledgeBases() {
  if (knowledgeBasesLoading.value) return
  knowledgeBasesLoading.value = true
  knowledgeBasesError.value = false
  try {
    await chatResources.ensureKnowledgeBases()
  } catch {
    knowledgeBasesError.value = true
  } finally {
    knowledgeBasesLoading.value = false
  }
}

/** Fetch account names authorized for this app before the rest of the form is filled. */
async function loadAccounts() {
  if (loadingAccounts.value || saving.value || testing.value) return
  loadingAccounts.value = true
  accountListEmpty.value = false
  error.value = ''
  const generation = loadGeneration
  try {
    const { WECHAT_KF_CORP_ID, WECHAT_KF_SECRET } = form
    const response = await post<AccountListResponse>(accountsPath, { WECHAT_KF_CORP_ID, WECHAT_KF_SECRET })
    if (generation !== loadGeneration || !visible.value) return
    if (!response.success) {
      error.value = response.message || t('integrations.wechatKf.accountLoadError')
      return
    }
    accountOptions.value = response.data.map(({ open_kfid, name }) => ({ label: name || open_kfid, value: open_kfid }))
    accountListEmpty.value = !accountOptions.value.length
  } catch (failure) {
    if (generation !== loadGeneration || !visible.value) return
    const message = (failure as { message?: unknown } | undefined)?.message
    error.value = typeof message === 'string' ? message : t('integrations.wechatKf.accountLoadError')
  } finally {
    loadingAccounts.value = false
  }
}

/** Copy the public callback URL when accessed over HTTPS, or the path for a separate ingress. */
function copyCallback() {
  return copyWithToast(callbackAddress, 'integrations.wechatKf.callbackCopied')
}

/** Test the current form without saving credentials or sending a customer message. */
async function testConnections() {
  if (!loaded.value || saving.value || testing.value || loadingAccounts.value) return
  testing.value = true
  error.value = ''
  connectionResults.value = undefined
  const generation = loadGeneration
  try {
    const response = await post<ConnectionResponse>(testPath, { ...form })
    if (generation !== loadGeneration || !visible.value) return
    if (response.success && response.data) {
      connectionResults.value = response.data
    } else {
      error.value = response.message || t('integrations.wechatKf.testError')
    }
  } catch (failure) {
    if (generation !== loadGeneration || !visible.value) return
    const message = (failure as { message?: unknown } | undefined)?.message
    error.value = typeof message === 'string' ? message : t('integrations.wechatKf.testError')
  } finally {
    testing.value = false
  }
}

/** Save and activate settings without displaying previously stored credentials. */
async function saveSettings() {
  if (!loaded.value || saving.value || testing.value || loadingAccounts.value) return
  saving.value = true
  error.value = ''
  try {
    const response = await put<SettingsResponse>(settingsPath, { ...form })
    if (!response.success || !response.data) {
      error.value = response.message || t('integrations.wechatKf.saveError')
      return
    }
    setSettings(response.data)
    visible.value = false
    MessagePlugin.success(t('integrations.wechatKf.saved'))
  } catch (failure) {
    const message = (failure as { message?: unknown } | undefined)?.message
    error.value = typeof message === 'string' ? message : t('integrations.wechatKf.saveError')
  } finally {
    saving.value = false
  }
}
</script>

<style scoped lang="less">
.wechat-kf {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  padding: 14px 16px;
  margin-bottom: 20px;
  border: 1px solid var(--td-component-border);
  border-radius: 8px;
  background: var(--td-bg-color-container);
}

.wechat-kf__icon {
  display: grid;
  width: 34px;
  height: 34px;
  place-items: center;
  border-radius: 7px;
  font-size: 18px;
  color: var(--td-brand-color);
  background: var(--td-brand-color-light);
}

.wechat-kf__summary {
  flex: 1 1 170px;
  min-width: 0;
  h3 { margin: 0 0 4px; font-size: var(--app-text-md); }
  p { margin: 0; color: var(--td-text-color-secondary); font-size: var(--app-text-sm); }
}

.wechat-kf__loading { display: grid; min-height: 180px; place-items: center; }
.wechat-kf__error { color: var(--td-error-color); line-height: 1.6; }
.wechat-kf__form {
  display: grid;
  gap: 18px;
  fieldset { min-width: 0; margin: 0; padding: 12px 14px 15px; border: 1px solid var(--td-component-border); border-radius: 7px; }
  legend { padding-inline: 5px; font-weight: 600; }
}

.wechat-kf__field {
  display: grid;
  gap: 6px;
  margin-top: 11px;
  input {
    width: 100%;
    padding: 8px 10px;
    min-height: 36px;
    color: var(--td-text-color-primary);
    background: var(--td-bg-color-container);
    border: 1px solid var(--td-component-border);
    border-radius: var(--td-radius-default);
    font: inherit;
    &:focus-visible { outline: 2px solid var(--td-brand-color); outline-offset: 1px; }
  }
}

.wechat-kf__callback {
  color: var(--td-text-color-secondary);
  font-size: var(--app-text-sm);
  p { margin: 5px 0 0; }
}

.wechat-kf__callback-address {
  display: flex;
  align-items: center;
  gap: 6px;
  code { min-width: 0; overflow-wrap: anywhere; }
}

.wechat-kf__field-hint {
  margin: 10px 0 0;
  color: var(--td-text-color-secondary);
  font-size: var(--app-text-sm);
  line-height: 1.55;
}

.wechat-kf__input-hint {
  color: var(--td-text-color-secondary);
  font-size: var(--app-text-sm);
  line-height: 1.55;
}

.wechat-kf__account-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.wechat-kf__checks {
  display: grid;
  gap: 12px;
  margin: 0;
  padding: 13px;
  list-style: none;
  border: 1px solid var(--td-component-border);
  border-radius: 7px;
  li { display: flex; align-items: flex-start; gap: 8px; }
  p { margin: 3px 0 0; color: var(--td-text-color-secondary); font-size: var(--app-text-sm); }
}

.wechat-kf__check-ok { color: var(--td-success-color); }
</style>
