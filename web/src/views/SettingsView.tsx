import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiDelete, apiGet, apiPost, apiPostForm } from "../api";
import type { BootstrapResponse, CatalogView, ProviderItem } from "../types";
import { EmptyState, Icon, Spinner, useToast } from "../components/ui";
import { cx, fmtDateTime } from "../utils";
import { ModelsPanel } from "./ModelsPanel";

const SECTIONS = [
  { key: "providers", label: "AI 服务" },
  { key: "models", label: "模型与上下文" },
  { key: "transcribe", label: "转写与 OCR" },
  { key: "accounts", label: "账号与来源" },
  { key: "storage", label: "存储与输出" },
] as const;

type SectionKey = (typeof SECTIONS)[number]["key"];

function normalizeSection(value: string | null | undefined): SectionKey {
  return (SECTIONS.some((s) => s.key === value) ? value : "providers") as SectionKey;
}

interface SettingsViewProps {
  section: string;
  onSection: (section: string) => void;
  bootstrap: BootstrapResponse | null;
  onBootstrapReload: () => Promise<void>;
}

export function SettingsView({ section, onSection, bootstrap, onBootstrapReload }: SettingsViewProps) {
  const active = normalizeSection(section);
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const onTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = -1;
    if (event.key === "ArrowDown" || event.key === "ArrowRight") next = (idx + 1) % SECTIONS.length;
    else if (event.key === "ArrowUp" || event.key === "ArrowLeft") next = (idx - 1 + SECTIONS.length) % SECTIONS.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = SECTIONS.length - 1;
    if (next < 0) return;
    event.preventDefault();
    onSection(SECTIONS[next].key);
    tabRefs.current[SECTIONS[next].key]?.focus();
  };

  return (
    <section id="view-settings" className="view" aria-labelledby="settings-heading">
      <div className="view-head">
        <div>
          <h1 id="settings-heading">设置</h1>
          <p className="view-sub">配置 AI 服务、默认模型与存储位置。修改只影响之后提交的任务。</p>
        </div>
      </div>

      <div className="settings-layout">
        <nav className="settings-nav" aria-label="设置分区" role="tablist" aria-orientation="vertical">
          {SECTIONS.map((s, idx) => {
            const isActive = s.key === active;
            return (
              <button
                key={s.key}
                type="button"
                role="tab"
                id={`stab-${s.key}`}
                aria-controls={`settings-panel-${s.key}`}
                aria-selected={isActive}
                tabIndex={isActive ? 0 : -1}
                className={cx("settings-tab", isActive && "is-active")}
                data-settings-tab={s.key}
                ref={(el) => { tabRefs.current[s.key] = el; }}
                onClick={() => onSection(s.key)}
                onKeyDown={(e) => onTabKeyDown(e, idx)}
              >
                {s.label}
              </button>
            );
          })}
        </nav>

        <div className="settings-panels">
          <section
            className="settings-panel"
            id="settings-panel-providers"
            role="tabpanel"
            aria-labelledby="stab-providers"
            hidden={active !== "providers"}
          >
            {active === "providers" && <ProvidersPanel bootstrap={bootstrap} onBootstrapReload={onBootstrapReload} onOpenModels={() => onSection("models")} />}
          </section>
          <section
            className="settings-panel"
            id="settings-panel-models"
            role="tabpanel"
            aria-labelledby="stab-models"
            hidden={active !== "models"}
          >
            {active === "models" && <ModelsPanel bootstrap={bootstrap} />}
          </section>
          <section
            className="settings-panel"
            id="settings-panel-transcribe"
            role="tabpanel"
            aria-labelledby="stab-transcribe"
            hidden={active !== "transcribe"}
          >
            {active === "transcribe" && <TranscribePanel bootstrap={bootstrap} />}
          </section>
          <section
            className="settings-panel"
            id="settings-panel-accounts"
            role="tabpanel"
            aria-labelledby="stab-accounts"
            hidden={active !== "accounts"}
          >
            {active === "accounts" && <AccountsPanel />}
          </section>
          <section
            className="settings-panel"
            id="settings-panel-storage"
            role="tabpanel"
            aria-labelledby="stab-storage"
            hidden={active !== "storage"}
          >
            {active === "storage" && <StoragePanel bootstrap={bootstrap} onBootstrapReload={onBootstrapReload} />}
          </section>
        </div>
      </div>
    </section>
  );
}

// --------------------------------------------------------------------------- AI 服务（旧版偏好 Provider + 模型目录概览）
function ProvidersPanel({
  bootstrap,
  onBootstrapReload,
  onOpenModels,
}: {
  bootstrap: BootstrapResponse | null;
  onBootstrapReload: () => Promise<void>;
  onOpenModels: () => void;
}) {
  const toast = useToast();
  const [items, setItems] = useState<ProviderItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [providerId, setProviderId] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [selectOnSave, setSelectOnSave] = useState(true);
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [catalog, setCatalog] = useState<CatalogView | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiGet<{ ok: boolean; selected_id?: string | null; items: ProviderItem[] }>("/api/preferences/summary-providers");
      setItems(data.items || []);
      setSelectedId(data.selected_id || null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "加载 Provider 偏好失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const data = await apiGet<CatalogView>("/api/models/catalog");
        if (!cancelled && data.ok !== false) setCatalog(data);
      } catch { /* the models panel reports catalog errors in detail */ }
    })();
    return () => { cancelled = true; };
  }, []);

  const openNew = () => {
    setEditingId(null);
    setName(""); setProviderId(""); setBaseUrl(""); setModel(""); setApiKey(""); setSelectOnSave(true); setFormError(null);
    setFormOpen(true);
  };
  const openEdit = (item: ProviderItem) => {
    setEditingId(item.id);
    setName(item.name); setProviderId(item.id); setBaseUrl(item.base_url); setModel(item.model); setApiKey(""); setSelectOnSave(item.id === selectedId); setFormError(null);
    setFormOpen(true);
  };

  const saveProvider = async (event: React.FormEvent) => {
    event.preventDefault();
    setFormError(null);
    if (!name.trim() || !baseUrl.trim() || !model.trim()) {
      setFormError("请填写 Provider 名称、API Base 与模型。");
      return;
    }
    setSaving(true);
    try {
      const form = new FormData();
      form.append("provider_id", (providerId.trim() || editingId || name.trim()).toLowerCase().replace(/\s+/g, "-"));
      form.append("name", name.trim());
      form.append("base_url", baseUrl.trim());
      form.append("model", model.trim());
      if (apiKey.trim()) form.append("api_key", apiKey.trim());
      if (selectOnSave) form.append("select", "true");
      const data = await apiPostForm<{ ok: boolean; items: ProviderItem[]; selected_id?: string | null; catalog_bridge?: string; catalog_bridge_error?: string }>("/api/preferences/summary-providers", form);
      setItems(data.items || []);
      setSelectedId(data.selected_id || null);
      setFormOpen(false);
      setApiKey("");
      toast.push(editingId ? "Provider 已更新" : "Provider 已添加");
      await onBootstrapReload();
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : "保存 Provider 失败");
    } finally {
      setSaving(false);
    }
  };

  const selectProvider = async (item: ProviderItem) => {
    setBusyId(item.id);
    try {
      const form = new FormData();
      form.append("provider_id", item.id);
      const data = await apiPostForm<{ ok: boolean; selected_id?: string; catalog_bridge?: string }>("/api/preferences/summary-providers/select", form);
      setSelectedId(data.selected_id || item.id);
      toast.push(`已将「${item.name}」设为默认摘要 Provider`);
      await onBootstrapReload();
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "切换默认 Provider 失败", "error");
    } finally {
      setBusyId(null);
    }
  };

  const removeProvider = async (item: ProviderItem) => {
    setBusyId(item.id);
    try {
      const data = await apiDelete<{ ok: boolean; items: ProviderItem[]; selected_id?: string | null }>(`/api/preferences/summary-providers/${encodeURIComponent(item.id)}`);
      setItems(data.items || []);
      setSelectedId(data.selected_id || null);
      toast.push(`已删除 Provider「${item.name}」`);
      await onBootstrapReload();
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "删除 Provider 失败", "error");
    } finally {
      setBusyId(null);
    }
  };

  const resolved = catalog?.resolved || {};
  return (
    <>
      <div className="panel-heading">
        <h2>AI 服务</h2>
        <p>管理摘要、校准与画面识别所用的模型服务。推荐在「模型与上下文」中使用新版模型目录（支持协议、上下文窗口、推理等级与预算预览）；这里保留下方的旧版摘要 Provider 偏好管理。</p>
      </div>

      <div className="card catalog-overview">
        <div className="section-head-row" style={{ margin: 0 }}>
          <h3 className="card-title" style={{ margin: 0 }}>模型目录概览</h3>
          <button type="button" className="btn btn-sm btn-secondary" onClick={onOpenModels}>
            <Icon name="i-zap" className="icon icon-sm" />打开模型与上下文设置
          </button>
        </div>
        <div className="catalog-roles">
          {(["summary", "calibration", "vision"] as const).map((role) => {
            const r = resolved[role];
            return (
              <div key={role} className="catalog-role-item">
                <span className="kv-label">{role === "summary" ? "摘要" : role === "calibration" ? "校准" : "画面识别"}</span>
                {r && r.resolved ? (
                  <>
                    <strong>{r.model_ref}</strong>
                    <span className="field-hint">
                      推理 {r.reasoning?.level || r.reasoning_level || "off"} · {r.protocol || r.api || "—"} · {r.credential?.configured ? `凭据已配置${r.credential.source ? `（${r.credential.source}）` : ""}` : "凭据未配置"}
                    </span>
                  </>
                ) : (
                  <span className="field-hint">{role === "calibration" ? "继承摘要模型" : "尚未选择可用模型"}</span>
                )}
              </div>
            );
          })}
        </div>
        <p className="field-hint">
          目录校验：{catalog?.validation?.ok ? "通过" : catalog ? "存在问题（请到模型与上下文查看）" : "—"}
          {catalog?.mode ? ` · 模式 ${catalog.mode}` : ""}{typeof catalog?.revision === "number" ? ` · revision ${catalog.revision}` : ""}
        </p>
      </div>

      <div className="section-head-row">
        <h3 className="section-title">旧版摘要 Provider 偏好</h3>
        <button type="button" className="btn btn-sm btn-secondary" onClick={openNew}>
          <Icon name="i-plus" className="icon icon-sm" />添加 Provider
        </button>
      </div>
      <p className="field-hint" style={{ marginTop: -6 }}>
        这是旧版单页 UI 使用的 Provider 列表（保存在本机 <code>configs/web_ui/preferences.json</code>）。当模型目录里存在匹配的 (Base URL, 模型) 时，设为默认会同步更新目录中的摘要选择。
      </p>

      {formOpen && (
        <form className="card provider-form" onSubmit={saveProvider}>
          <h3>{editingId ? `编辑 Provider：${editingId}` : "添加 Provider"}</h3>
          <div className="form-grid two">
            <label className="field">
              <span>Provider 名称</span>
              <input type="text" value={name} onChange={(e) => { setName(e.target.value); if (!editingId) setProviderId(e.target.value.toLowerCase().replace(/\s+/g, "-")); }} placeholder="例如 SiliconFlow / OpenAI / 本地模型" required maxLength={60} />
            </label>
            <label className="field">
              <span>Provider ID <em>（小写，用作唯一标识）</em></span>
              <input type="text" value={providerId} onChange={(e) => setProviderId(e.target.value)} placeholder="例如 siliconflow" required maxLength={60} />
            </label>
            <label className="field">
              <span>API Base URL</span>
              <input type="url" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="https://api.example.com/v1/chat/completions" required />
            </label>
            <label className="field">
              <span>模型</span>
              <input type="text" value={model} onChange={(e) => setModel(e.target.value)} placeholder="例如 deepseek-ai/DeepSeek-V4-Flash" required />
            </label>
          </div>
          <label className="field">
            <span>API Key <em>（只写；留空 = 保持已保存的密钥不变）</em></span>
            <input type="password" autoComplete="off" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="不显示已保存的密钥" />
          </label>
          <label className="inline-check">
            <input type="checkbox" checked={selectOnSave} onChange={(e) => setSelectOnSave(e.target.checked)} />
            <span>保存后设为默认摘要 Provider</span>
          </label>
          {formError && <p className="field-error" role="alert">{formError}</p>}
          <div className="form-actions">
            <button type="button" className="btn btn-ghost" onClick={() => setFormOpen(false)}>取消</button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving ? <Spinner className="icon icon-sm" /> : <Icon name="i-check" className="icon icon-sm" />}保存 Provider
            </button>
          </div>
        </form>
      )}

      {loading && items.length === 0 && <div className="card skeleton-card" aria-hidden="true"><span className="skeleton-line short" /><span className="skeleton-line" /></div>}
      {error && (
        <div className="callout callout-danger" role="alert">
          <Icon name="i-alert" /><div><strong>加载失败</strong><p>{error}</p></div>
          <div className="callout-actions"><button type="button" className="btn btn-sm btn-secondary" onClick={() => void load()}>重试</button></div>
        </div>
      )}
      {!loading && !error && items.length === 0 && (
        <EmptyState icon="i-zap" title="还没有旧版 Provider">
          可以点击「添加 Provider」，或直接使用「模型与上下文」中的新版模型目录。
        </EmptyState>
      )}
      {items.length > 0 && (
        <div className="provider-list">
          {items.map((item) => {
            const isSelected = item.id === selectedId;
            return (
              <article key={item.id} className={cx("provider-card", isSelected && "is-default")} data-provider={item.id}>
                <div className="provider-top">
                  <div className="provider-id">
                    <span className="provider-logo" aria-hidden="true">{(item.name || item.id).slice(0, 2).toUpperCase()}</span>
                    <div>
                      <h3>{item.name} {isSelected && <span className="tag tag-accent">默认</span>}{!item.enabled && <span className="tag">已禁用</span>}</h3>
                      <p className="provider-url">{item.base_url}</p>
                    </div>
                  </div>
                  <span className={cx("status-inline", item.has_api_key && "status-success")}>
                    <span className="status-dot" aria-hidden="true" />
                    {item.has_api_key ? "已保存密钥" : "未保存密钥"}
                  </span>
                </div>
                <dl className="provider-facts">
                  <div><dt>Provider ID</dt><dd><code>{item.id}</code>{item.source ? <span className="field-hint"> · {item.source}</span> : null}</dd></div>
                  <div><dt>默认模型</dt><dd><span className="model-chip">{item.model}</span></dd></div>
                </dl>
                <div className="provider-actions">
                  {!isSelected && (
                    <button type="button" className="btn btn-sm btn-secondary" onClick={() => void selectProvider(item)} disabled={busyId === item.id}>
                      {busyId === item.id ? <Spinner className="icon icon-sm" /> : null}设为默认
                    </button>
                  )}
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => openEdit(item)}>编辑</button>
                  <button type="button" className="btn btn-sm btn-ghost danger-text" onClick={() => void removeProvider(item)} disabled={busyId === item.id}>
                    删除
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}

      <div className="callout callout-info">
        <Icon name="i-info" />
        <div>
          <strong>密钥如何保存？</strong>
          <p>Provider 密钥只写入本机偏好或密钥库，页面与任务结果仅显示是否已保存或掩码；导出的工件与日志不包含密钥。新版模型目录禁止任何密钥字段。</p>
        </div>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- 转写与 OCR（只读生效默认值）
function TranscribePanel({ bootstrap }: { bootstrap: BootstrapResponse | null }) {
  const d = bootstrap?.defaults;
  const o = bootstrap?.options;
  if (!d || !o) {
    return <div className="card skeleton-card" aria-hidden="true"><span className="skeleton-line short" /><span className="skeleton-line" /></div>;
  }
  const modelInfo = o.whisper_model_info?.[d.whisper_model];
  return (
    <>
      <div className="panel-heading">
        <h2>转写与 OCR</h2>
        <p>这里显示当前生效的默认值（来自环境变量与配置文件）。默认值只读展示；每个任务可在「新建任务 → 高级选项」中覆盖转写模型、采集策略、OCR 后端与语言。</p>
      </div>

      <div className="settings-group">
        <h3>语音转写</h3>
        <dl className="meta-grid" style={{ border: "none", background: "transparent", padding: 0 }}>
          <div><dt>默认转写模型</dt><dd>{d.whisper_model}{modelInfo ? `（${modelInfo.size || ""} ${modelInfo.speed ? "· " + modelInfo.speed : ""}）` : ""}</dd></div>
          <div><dt>识别语言</dt><dd>{d.language || "自动"}</dd></div>
          <div><dt>转写后端</dt><dd>{d.transcription_backend}</dd></div>
          <div><dt>转写预设</dt><dd>{d.transcription_preset_id || "默认"}</dd></div>
          <div><dt>转写超时</dt><dd>{d.transcribe_timeout} 秒</dd></div>
          <div><dt>采集策略</dt><dd>{d.acquisition_mode}</dd></div>
        </dl>
        <details className="form-accordion">
          <summary><span><strong>可用转写模型与预设</strong><small>来自当前配置</small></span><Icon name="i-chevron-down" className="icon icon-sm accordion-chevron" /></summary>
          <div className="form-accordion-body">
            <ul className="plain-list">
              {(o.whisper_models || []).map((m) => {
                const info = o.whisper_model_info?.[m];
                return <li key={m}><code>{m}</code>{info ? ` — ${info.size || ""} ${info.accuracy ? "· 准确度 " + info.accuracy : ""} ${info.best_for ? "· " + info.best_for : ""}` : ""}</li>;
              })}
            </ul>
            <h4 style={{ margin: "10px 0 4px", fontSize: 12 }}>转写预设</h4>
            <ul className="plain-list">
              {(o.transcription_presets?.items || []).map((p) => <li key={p.id}><code>{p.id}</code> — {p.name}{p.model ? ` · ${p.model}` : ""}</li>)}
            </ul>
          </div>
        </details>
      </div>

      <div className="settings-group">
        <h3>画面字幕识别（OCR）</h3>
        <dl className="meta-grid" style={{ border: "none", background: "transparent", padding: 0 }}>
          <div><dt>OCR 后端</dt><dd>{d.vision_backend}</dd></div>
          <div><dt>默认 OCR 配置</dt><dd>{d.vision_api_config_id || "自动匹配"}</dd></div>
          <div><dt>默认 OCR 模型</dt><dd>{d.vision_model || "未设置"}</dd></div>
          <div><dt>采样间隔</dt><dd>{d.vision_sample_ms} 毫秒</dd></div>
          <div><dt>最短字幕时长</dt><dd>{d.vision_min_duration_ms} 毫秒</dd></div>
          <div><dt>单次识别超时</dt><dd>{d.vision_timeout} 秒</dd></div>
        </dl>
        <div className="callout callout-info">
          <Icon name="i-info" />
          <div>
            <strong>默认开启节流：字幕区域裁剪 + 变化门控</strong>
            <p>内部 OCR 只识别画面下方的字幕区域；相邻帧画面几乎不变时复用结果，并周期性复检，减少重复调用与费用。失败会记入运行日志，不会静默跳过。</p>
          </div>
        </div>
      </div>

      <div className="callout callout-accent">
        <Icon name="i-sparkle" />
        <div>
          <strong>长文不会被静默截断</strong>
          <p>转写超过单次输入上限时，Vivid 自动分块摘要再汇总；若只覆盖了部分内容或触发规则回退，结果会明确标记为<strong>降级</strong>并给出原因与覆盖范围。当前单次输入上限：{d.llm_max_chars === 0 ? "自动" : `${Number(d.llm_max_chars).toLocaleString("en-US")} 字符`}。</p>
        </div>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- 账号与来源（Bilibili 登录）
interface BiliStatus { is_login?: boolean; cookie_present?: boolean; uname?: string | null; mid?: number | null; expired?: boolean }
interface QrInfo { qrcode_key: string; url: string; status?: string; qrcode_svg?: string }

function AccountsPanel() {
  const toast = useToast();
  const [status, setStatus] = useState<BiliStatus | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [qr, setQr] = useState<QrInfo | null>(null);
  const [qrBusy, setQrBusy] = useState(false);
  const [pollMessage, setPollMessage] = useState<string>("");
  const pollTimer = useRef<number | null>(null);
  const [loggedOutBusy, setLoggedOutBusy] = useState(false);

  const loadStatus = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const data = await apiGet<{ ok: boolean; status: BiliStatus }>("/api/bilibili/auth/status");
      setStatus(data.status || {});
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "读取 Bilibili 登录状态失败", "error");
    } finally {
      setLoadingStatus(false);
    }
  }, [toast]);

  useEffect(() => { void loadStatus(); }, [loadStatus]);
  useEffect(() => () => { if (pollTimer.current) window.clearInterval(pollTimer.current); }, []);

  const stopPolling = () => {
    if (pollTimer.current) { window.clearInterval(pollTimer.current); pollTimer.current = null; }
  };

  const startQr = async () => {
    stopPolling();
    setQrBusy(true);
    setQr(null);
    setPollMessage("");
    try {
      const data = await apiPost<{ ok: boolean; qrcode: QrInfo }>("/api/bilibili/auth/qrcode", {});
      setQr(data.qrcode);
      setPollMessage("请使用 Bilibili App 扫码登录");
      pollTimer.current = window.setInterval(async () => {
        try {
          const polled = await apiGet<{ ok: boolean; status?: string; message?: string }>(`/api/bilibili/auth/poll?qrcode_key=${encodeURIComponent(data.qrcode.qrcode_key)}`);
          if (polled.ok) {
            stopPolling();
            setPollMessage(polled.status === "success" ? "登录成功，凭据已保存到本机" : polled.message || "登录流程完成");
            setQr(null);
            toast.push("Bilibili 登录成功");
            await loadStatus();
          } else {
            const map: Record<string, string> = { waiting_for_scan: "等待扫码…", waiting_for_confirmation: "已扫码，请在手机上确认…", expired: "二维码已过期，请重新生成" };
            setPollMessage(map[polled.status || ""] || polled.message || "等待扫码…");
            if (polled.status === "expired") stopPolling();
          }
        } catch {
          /* transient polling failure: keep trying until QR expires */
        }
      }, 2000);
    } catch (err) {
      setPollMessage(err instanceof ApiError ? err.message : "生成二维码失败");
    } finally {
      setQrBusy(false);
    }
  };

  const logout = async () => {
    setLoggedOutBusy(true);
    stopPolling();
    setQr(null);
    try {
      const data = await apiPost<{ ok: boolean; logout?: { cleared?: boolean; message?: string } }>("/api/bilibili/auth/logout", {});
      toast.push(data.ok ? "已注销并清除本机 Bilibili 登录态" : (data.logout?.message || "注销完成"));
      await loadStatus();
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "注销失败", "error");
    } finally {
      setLoggedOutBusy(false);
    }
  };

  const loggedIn = Boolean(status?.is_login);
  return (
    <>
      <div className="panel-heading">
        <h2>账号与来源</h2>
        <p>管理 Bilibili 登录态与本地下载来源。登录凭据只保存在这台设备上，不进入任务结果、工件或日志。</p>
      </div>

      <div className="settings-group">
        <h3>Bilibili 登录</h3>
        <article className="provider-card">
          <div className="provider-top">
            <div className="provider-id">
              <span className="provider-logo" aria-hidden="true">B站</span>
              <div>
                <h3>Bilibili 账号 {loggedIn ? <span className="tag tag-accent">已登录</span> : status?.cookie_present ? <span className="tag">已保存凭据（已过期）</span> : <span className="tag">未登录</span>}</h3>
                <p className="provider-url">
                  {loadingStatus ? "正在读取登录状态…" : loggedIn ? `${status?.uname || "已登录用户"}${status?.mid ? ` · UID ${status.mid}` : ""}` : status?.cookie_present ? "已保存的 Cookie 已过期或无效，请重新登录" : "尚未登录；未登录时仍可处理公开内容或本地文件"}
                </p>
              </div>
            </div>
            <span className={cx("status-inline", loggedIn && "status-success")}>
              <span className="status-dot" aria-hidden="true" />
              {loggedIn ? "登录态可用" : "未登录"}
            </span>
          </div>
          <p className="field-hint">登录后可以获取更高清晰度与会员内容。Cookie 只在本机用于下载；扫码登录与手工填写 Cookie 的方式都会保留（手工 Cookie 可在旧版界面或环境变量中设置）。</p>
          <div className="provider-actions">
            <button type="button" className="btn btn-sm btn-secondary" onClick={() => void startQr()} disabled={qrBusy}>
              {qrBusy ? <Spinner className="icon icon-sm" /> : <Icon name="i-zap" className="icon icon-sm" />}扫码登录 Bilibili
            </button>
            <button type="button" className="btn btn-sm btn-secondary" onClick={() => void loadStatus()} disabled={loadingStatus}>
              {loadingStatus ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}校验登录态
            </button>
            <button type="button" className="btn btn-sm btn-ghost danger-text" onClick={() => void logout()} disabled={loggedOutBusy || (!loggedIn && !status?.cookie_present)}>
              注销并清除
            </button>
          </div>
        </article>

        {qr && (
          <div className="card qr-panel" role="region" aria-label="Bilibili 扫码登录二维码">
            <div className="qr-box">
              {qr.qrcode_svg ? (
                // The SVG is generated locally by the backend (qrcode library); it contains no scripts.
                <div className="qr-svg" aria-label="登录二维码" dangerouslySetInnerHTML={{ __html: qr.qrcode_svg }} />
              ) : (
                <div className="preview-empty"><span>二维码图像不可用，请打开链接：<a href={qr.url} target="_blank" rel="noreferrer">{qr.url}</a></span></div>
              )}
              <div>
                <strong>{pollMessage}</strong>
                <p className="field-hint">二维码由本机服务向 Bilibili 申请；若长时间未更新请重新生成。登录成功后凭据保存在本机。</p>
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => { stopPolling(); setQr(null); }}>关闭二维码</button>
              </div>
            </div>
          </div>
        )}
        {!qr && pollMessage && <p className="field-hint" role="status">{pollMessage}</p>}
      </div>

      <div className="settings-group">
        <h3>下载来源</h3>
        <div className="setting-list">
          <div className="setting-row">
            <div><strong>抖音</strong><p>需要本机可用的 Chrome / Edge 浏览器会话完成签名校验；首次使用会自动打开浏览器。</p></div>
            <span className="field-hint">依赖本机浏览器</span>
          </div>
          <div className="setting-row">
            <div><strong>通用站点（yt-dlp）</strong><p>用于 YouTube 及其他 yt-dlp 支持的站点。</p></div>
            <span className="field-hint">随项目依赖安装</span>
          </div>
          <div className="setting-row">
            <div><strong>本地文件</strong><p>在「新建任务 → 本地文件」中拖入或选择视频与音频；无需登录。</p></div>
            <span className="field-hint">无需配置</span>
          </div>
        </div>
      </div>

      <div className="callout callout-info">
        <Icon name="i-info" />
        <div>
          <strong>需要更多旧版账号选项？</strong>
          <p>手工填写 Bilibili Cookie / SESSDATA 等高级选项仍保留在 <a href="/legacy">旧版界面</a> 中；也可以直接设置环境变量 <code>VIVID_BILI_COOKIE</code> / <code>BILI_SESSDATA</code>。</p>
        </div>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- 存储与输出
function StoragePanel({ bootstrap, onBootstrapReload }: { bootstrap: BootstrapResponse | null; onBootstrapReload: () => Promise<void> }) {
  const toast = useToast();
  const [dirInput, setDirInput] = useState(bootstrap?.defaults.data_dir || "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { setDirInput(bootstrap?.defaults.data_dir || ""); }, [bootstrap?.defaults.data_dir]);

  const saveDir = async (event: React.FormEvent) => {
    event.preventDefault();
    const value = dirInput.trim();
    if (!value) { setError("请输入输出目录路径。"); return; }
    setSaving(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("data_dir", value);
      const data = await apiPostForm<{ ok: boolean; data_dir: string }>("/api/preferences/output-dir", form);
      toast.push(`默认输出目录已设置为 ${data.data_dir}`);
      await onBootstrapReload();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "保存输出目录失败");
    } finally {
      setSaving(false);
    }
  };

  const openDataDir = async () => {
    const dir = bootstrap?.defaults.data_dir;
    if (!dir) return;
    try {
      await apiPost(`/api/open-folder?path=${encodeURIComponent(dir)}`, {});
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "无法打开目录", "error");
    }
  };

  return (
    <>
      <div className="panel-heading">
        <h2>存储与输出</h2>
        <p>任务工件保存在本机。Vivid 不会上传视频或结果到云端，除非你在任务中选择了外部模型服务。</p>
      </div>

      <div className="settings-group">
        <h3>输出位置</h3>
        <form onSubmit={saveDir}>
          <label className="field">
            <span>默认输出目录</span>
            <div className="path-field">
              <input type="text" value={dirInput} onChange={(e) => setDirInput(e.target.value)} aria-label="默认输出目录" />
              <button type="submit" className="btn btn-secondary" disabled={saving || dirInput.trim() === (bootstrap?.defaults.data_dir || "")}>
                {saving ? <Spinner className="icon icon-sm" /> : null}设为默认目录
              </button>
              <button type="button" className="btn btn-ghost" onClick={() => void openDataDir()}>
                <Icon name="i-folder" className="icon icon-sm" />打开目录
              </button>
            </div>
          </label>
          {error && <p className="field-error" role="alert">{error}</p>}
        </form>
        <p className="field-hint">每个任务会在此目录下生成以标题命名的文件夹，内含 <code>artifacts/</code>（逐字稿、摘要、校准稿、向量源文件等）。新任务会使用更新后的默认目录。</p>
      </div>

      <div className="settings-group">
        <h3>当前生效设置</h3>
        <div className="setting-list">
          <div className="setting-row">
            <div><strong>保留中间文件</strong><p>新建任务时默认保留抽取的音频与下载的媒体；可在「新建任务 → 输出」中为单个任务关闭。</p></div>
            <span className="field-hint">{bootstrap?.defaults.keep_files ? "默认保留" : "默认清理"}</span>
          </div>
          <div className="setting-row">
            <div><strong>单次输入上限（默认）</strong><p>超过此字符预算的转写会自动分层摘要；可在模型设置与新建任务中调整（0 = 自动）。</p></div>
            <span className="field-hint">{bootstrap?.defaults.llm_max_chars === 0 ? "自动" : `${Number(bootstrap?.defaults.llm_max_chars || 0).toLocaleString("en-US")} 字符`}</span>
          </div>
          <div className="setting-row">
            <div><strong>默认输出格式</strong><p>新建任务时预选的输出方案：逐字稿、摘要或两者兼有。</p></div>
            <span className="field-hint">{bootstrap?.defaults.output_format || "both"}</span>
          </div>
        </div>
      </div>

      <div className="settings-group">
        <h3>旧版工具与批量导出</h3>
        <div className="setting-list">
          <div className="setting-row">
            <div><strong>批量导出选中任务（ZIP）</strong><p>在任务列表勾选多个任务后，使用列表上方的「导出所选（ZIP）」按钮。也可以使用旧版界面的「导出选中任务」。</p></div>
            <a className="btn btn-sm btn-secondary" href="/legacy">打开旧版界面</a>
          </div>
          <div className="setting-row">
            <div><strong>旧版高级偏好</strong><p>输出目录、OCR/摘要 OpenAI 兼容默认值、旧版 Provider 与手工 Cookie 配置仍可在旧版界面中管理。</p></div>
            <a className="btn btn-sm btn-secondary" href="/legacy">打开旧版界面</a>
          </div>
        </div>
      </div>

      <div className="callout callout-info">
        <Icon name="i-info" />
        <div>
          <strong>关于「模型与上下文」里的高级设置</strong>
          <p>模型目录保存在 <code>configs/models/catalog.json</code>；密钥保存在本机环境、密钥库或 DSH 引用中。存储位置与密钥均不随任务结果导出。</p>
        </div>
      </div>
    </>
  );
}
