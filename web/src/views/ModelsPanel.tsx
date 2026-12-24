import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiDelete, apiGet, apiPost, apiPut } from "../api";
import type {
  BootstrapResponse,
  CatalogModel,
  CatalogProvider,
  CatalogView,
  ModelRole,
  ResolvedRoleView,
  SelectionView,
  ValidationIssue,
  ValidationResult,
} from "../types";
import { EmptyState, Icon, Spinner, Switch, useToast } from "../components/ui";
import { cx, fmtNumber } from "../utils";

const ROLES: Array<{ key: ModelRole; title: string; desc: string; diagnosticPurpose: string }> = [
  { key: "summary", title: "摘要模型", desc: "生成概览、核心观点、争议与建议。", diagnosticPurpose: "summary" },
  { key: "calibration", title: "校准模型", desc: "生成中英文校准稿；留空时继承摘要模型。", diagnosticPurpose: "summary" },
  { key: "vision", title: "画面字幕识别", desc: "OCR 使用的视觉模型（需支持图片输入）。", diagnosticPurpose: "vision" },
];

const LEVELS = ["off", "low", "medium", "high", "xhigh", "max"];
const LEVEL_LABEL: Record<string, string> = { off: "关", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" };
const PROTOCOLS = [
  { value: "openai_chat", label: "OpenAI Chat Completions（openai_chat）" },
  { value: "anthropic_messages", label: "Anthropic Messages（anthropic_messages）" },
];

const ROLE_TITLE: Record<string, string> = { summary: "摘要", calibration: "校准", vision: "画面识别", vision_ocr: "画面识别" };

interface DraftCompat {
  max_tokens_field: string;
  supports_reasoning_effort: boolean;
  anthropic_version: string;
  stream: boolean;
  system_role: string;
}

interface DraftLevel { enabled: boolean; wireText: string; budget: string }

interface DraftModel {
  key: string;
  id: string;
  name: string;
  enabled: boolean;
  context_window: string;
  max_output_tokens: string;
  modalities: string[];
  compat: DraftCompat;
  reasoningDefault: string;
  levels: Record<string, DraftLevel>;
  expanded: boolean;
}

interface DraftProvider {
  key: string;
  id: string;
  name: string;
  enabled: boolean;
  api: string;
  base_url: string;
  api_path: string;
  api_key_env: string;
  dsh_ref: string;
  credential_sources: string;
  compat: DraftCompat;
  models: DraftModel[];
}

let keyCounter = 0;
const nextKey = (prefix: string) => `${prefix}-${++keyCounter}`;

function emptyCompat(): DraftCompat {
  return { max_tokens_field: "", supports_reasoning_effort: false, anthropic_version: "", stream: false, system_role: "" };
}

function emptyLevels(): Record<string, DraftLevel> {
  const out: Record<string, DraftLevel> = {};
  for (const level of LEVELS) out[level] = { enabled: false, wireText: "", budget: "" };
  return out;
}

function compatFrom(raw: unknown): DraftCompat {
  const c = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  return {
    max_tokens_field: typeof c.max_tokens_field === "string" ? c.max_tokens_field : "",
    supports_reasoning_effort: Boolean(c.supports_reasoning_effort),
    anthropic_version: typeof c.anthropic_version === "string" ? c.anthropic_version : "",
    stream: Boolean(c.stream),
    system_role: typeof c.system_role === "string" ? c.system_role : "",
  };
}

function compatTo(c: DraftCompat): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (c.max_tokens_field.trim()) out.max_tokens_field = c.max_tokens_field.trim();
  if (c.supports_reasoning_effort) out.supports_reasoning_effort = true;
  if (c.anthropic_version.trim()) out.anthropic_version = c.anthropic_version.trim();
  if (c.stream) out.stream = true;
  if (c.system_role.trim()) out.system_role = c.system_role.trim();
  return out;
}

function draftFromView(view: CatalogView): DraftProvider[] {
  const providers = view.providers || [];
  return providers.map((p) => {
    const models = p.models || [];
    return {
      key: nextKey("p"),
      id: p.id || "",
      name: p.name || "",
      enabled: p.enabled !== false,
      api: p.api || "openai_chat",
      base_url: p.base_url || "",
      api_path: typeof p.api_path === "string" ? p.api_path : "",
      api_key_env: p.api_key_env || "",
      dsh_ref: p.dsh_ref || "",
      credential_sources: Array.isArray(p.credential_sources) ? p.credential_sources.join(", ") : "",
      compat: compatFrom(p.compat),
      models: models.map((m) => {
        const reasoning = m.reasoning || {};
        const levels = emptyLevels();
        const declared = reasoning.levels || {};
        for (const level of LEVELS) {
          const spec = declared[level];
          if (spec) {
            levels[level] = {
              enabled: true,
              wireText: JSON.stringify(spec.wire || {}, null, 2),
              budget: spec.budget_tokens === null || spec.budget_tokens === undefined ? "" : String(spec.budget_tokens),
            };
          }
        }
        return {
          key: nextKey("m"),
          id: m.id || "",
          name: typeof m.name === "string" ? m.name : "",
          enabled: m.enabled !== false,
          context_window: m.context_window === null || m.context_window === undefined ? "" : String(m.context_window),
          max_output_tokens: m.max_output_tokens === null || m.max_output_tokens === undefined ? "" : String(m.max_output_tokens),
          modalities: Array.isArray(m.input_modalities) ? m.input_modalities.filter((x) => typeof x === "string") : [],
          compat: compatFrom(m.compat),
          reasoningDefault: reasoning.default || "off",
          levels,
          expanded: false,
        };
      }),
    };
  });
}

interface BuildResult { document: Record<string, unknown> | null; localErrors: ValidationIssue[] }

function buildDocument(
  schema: string,
  revision: number | undefined,
  defaults: Record<string, unknown> | undefined,
  selected: Record<string, SelectionView | null>,
  providers: DraftProvider[],
): BuildResult {
  const localErrors: ValidationIssue[] = [];
  const docProviders = providers.map((p, pi) => {
    const base = `providers[${pi}]`;
    const out: Record<string, unknown> = { id: p.id.trim(), api: p.api, base_url: p.base_url.trim() };
    if (p.name.trim()) out.name = p.name.trim();
    if (p.api_path.trim()) out.api_path = p.api_path.trim();
    if (p.api_key_env.trim()) out.api_key_env = p.api_key_env.trim();
    if (p.dsh_ref.trim()) out.dsh_ref = p.dsh_ref.trim();
    const sources = p.credential_sources.split(",").map((s) => s.trim()).filter(Boolean);
    if (sources.length) out.credential_sources = sources;
    if (!p.enabled) out.enabled = false;
    const compat = compatTo(p.compat);
    if (Object.keys(compat).length) out.compat = compat;
    out.models = p.models.map((m, mi) => {
      const mbase = `${base}.models[${mi}]`;
      const mo: Record<string, unknown> = { id: m.id.trim() };
      if (m.name.trim()) mo.name = m.name.trim();
      if (!m.enabled) mo.enabled = false;
      if (m.context_window.trim() !== "") {
        const n = Number(m.context_window);
        mo.context_window = Number.isFinite(n) ? n : m.context_window;
      }
      if (m.max_output_tokens.trim() !== "") {
        const n = Number(m.max_output_tokens);
        mo.max_output_tokens = Number.isFinite(n) ? n : m.max_output_tokens;
      }
      if (m.modalities.length) mo.input_modalities = m.modalities;
      const mcompat = compatTo(m.compat);
      if (Object.keys(mcompat).length) mo.compat = mcompat;
      const levels: Record<string, unknown> = {};
      for (const level of LEVELS) {
        const d = m.levels[level];
        if (!d.enabled) continue;
        let wire: unknown = {};
        const text = d.wireText.trim();
        if (text) {
          try {
            wire = JSON.parse(text);
          } catch {
            localErrors.push({
              code: "invalid_json",
              severity: "error",
              path: `${mbase}.reasoning.levels.${level}.wire`,
              message: `「${level}」等级的 wire 不是合法 JSON。`,
            });
            continue;
          }
          if (typeof wire !== "object" || wire === null || Array.isArray(wire)) {
            localErrors.push({
              code: "invalid_reasoning_wire",
              severity: "error",
              path: `${mbase}.reasoning.levels.${level}.wire`,
              message: `「${level}」等级的 wire 必须是一个 JSON 对象（例如 {"reasoning_effort":"low"}）。`,
            });
            continue;
          }
        }
        const entry: Record<string, unknown> = { wire };
        if (d.budget.trim() !== "") {
          const n = Number(d.budget);
          entry.budget_tokens = Number.isFinite(n) ? n : d.budget;
        }
        levels[level] = entry;
      }
      const reasoning: Record<string, unknown> = {};
      if (m.reasoningDefault) reasoning.default = m.reasoningDefault;
      if (Object.keys(levels).length) reasoning.levels = levels;
      if (Object.keys(reasoning).length) mo.reasoning = reasoning;
      return mo;
    });
    return out;
  });

  const docSelected: Record<string, unknown> = {};
  for (const role of ["summary", "calibration", "vision"] as const) {
    const s = selected[role];
    if (!s) {
      docSelected[role] = null;
      continue;
    }
    const entry: Record<string, unknown> = { model: s.model };
    if (s.reasoning) entry.reasoning = s.reasoning;
    if (s.fallbacks && s.fallbacks.length) entry.fallbacks = s.fallbacks.map((f) => ({ model: f.model, ...(f.reasoning ? { reasoning: f.reasoning } : {}) }));
    docSelected[role] = entry;
  }
  const document: Record<string, unknown> = {
    schema,
    revision,
    selected: docSelected,
    providers: docProviders,
  };
  if (defaults && Object.keys(defaults).length) document.defaults = defaults;
  return { document: localErrors.length ? null : document, localErrors };
}

function issueKey(issue: ValidationIssue): string {
  return `${issue.code}:${issue.path || ""}:${issue.message}`;
}

// --------------------------------------------------------------------------- role selection + budget + diagnostics
function RoleCard({
  role,
  view,
  allModels,
  onSaved,
  onError,
}: {
  role: { key: ModelRole; title: string; desc: string; diagnosticPurpose: string };
  view: CatalogView;
  allModels: Array<{ ref: string; label: string; model: CatalogModel }>;
  onSaved: () => Promise<void>;
  onError: (message: string) => void;
}) {
  const toast = useToast();
  const revision = typeof view.revision === "number" ? view.revision : undefined;
  const current: SelectionView | null = view.selected?.[role.key] ?? null;
  const effectiveSelection: SelectionView | null =
    role.key === "calibration" && !current ? (view.selected?.summary ?? null) : current;
  const [model, setModel] = useState(effectiveSelection?.model || "");
  const [reasoning, setReasoning] = useState(effectiveSelection?.reasoning || "off");
  const [saving, setSaving] = useState(false);
  const [errors, setErrors] = useState<ValidationIssue[]>([]);
  const [budgetChars, setBudgetChars] = useState<string>(
    view.resolved?.[role.key]?.budget?.llm_max_chars_setting !== null && view.resolved?.[role.key]?.budget?.llm_max_chars_setting !== undefined
      ? String(view.resolved?.[role.key]?.budget?.llm_max_chars_setting)
      : "",
  );
  const [budgetView, setBudgetView] = useState<ResolvedRoleView | null>(null);
  const [budgetBusy, setBudgetBusy] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<Record<string, unknown> | null>(null);
  const [testTimeout, setTestTimeout] = useState("20");
  const [testKey, setTestKey] = useState("");
  const [testError, setTestError] = useState<string | null>(null);

  // Sync local form when the catalog view reloads and the user has no unsaved edit in flight.
  const signature = `${current?.model || ""}|${current?.reasoning || ""}|${view.revision ?? ""}`;
  const lastSignature = useRef(signature);
  useEffect(() => {
    if (lastSignature.current === signature) return;
    lastSignature.current = signature;
    setModel(effectiveSelection?.model || "");
    setReasoning(effectiveSelection?.reasoning || "off");
  }, [signature, effectiveSelection?.model, effectiveSelection?.reasoning]);

  const resolved = view.resolved?.[role.key] || null;
  const budget = budgetView?.budget || resolved?.budget || null;
  const chosenModel = allModels.find((m) => m.ref === model)?.model || null;
  const levels = chosenModel?.reasoning?.available_levels && chosenModel.reasoning.available_levels.length
    ? chosenModel.reasoning.available_levels
    : ["off"];

  const dirty = (current?.model || "") !== model || (current?.reasoning || "off") !== reasoning;

  const saveSelection = async (clear = false) => {
    setSaving(true);
    setErrors([]);
    try {
      const body: Record<string, unknown> = { role: role.key, selection: clear ? null : { model, reasoning } };
      if (revision !== undefined) body.expected_revision = revision;
      const data = await apiPost<{ ok: boolean }>("/api/models/selection", body);
      if (data.ok === false) throw new ApiError("保存选择失败", "model_config_invalid", 400);
      toast.push(clear ? `已清空${role.title}的选择` : `${role.title}已更新`);
      await onSaved();
    } catch (err) {
      const issues = err instanceof ApiError && Array.isArray(err.details?.issues) ? (err.details!.issues as ValidationIssue[]) : [];
      setErrors(issues.length ? issues : [{ code: err instanceof ApiError ? err.code : "error", severity: "error", path: "", message: err instanceof ApiError ? err.message : "保存失败" }]);
    } finally {
      setSaving(false);
    }
  };

  const refreshBudget = async () => {
    setBudgetBusy(true);
    try {
      const qs = new URLSearchParams();
      if (budgetChars.trim() !== "" && Number.isFinite(Number(budgetChars))) qs.set("llm_max_chars", String(Math.max(0, Math.round(Number(budgetChars)))));
      if (model) qs.set("model", model);
      if (reasoning) qs.set("reasoning", reasoning);
      const data = await apiGet<ResolvedRoleView & { ok: boolean }>(`/api/ui/models/resolve/${role.key}${qs.toString() ? `?${qs.toString()}` : ""}`);
      setBudgetView(data);
      toast.push("预算预览已更新");
    } catch (err) {
      setErrors([{ code: err instanceof ApiError ? err.code : "error", severity: "error", path: `selected.${role.key}`, message: err instanceof ApiError ? err.message : "预算预览失败" }]);
      toast.push(err instanceof ApiError ? err.message : "预算预览失败", "error");
    } finally {
      setBudgetBusy(false);
    }
  };

  const runDiagnostic = async () => {
    setTesting(true);
    setTestError(null);
    setTestResult(null);
    try {
      const body: Record<string, unknown> = {
        purpose: role.diagnosticPurpose,
        model_ref: model,
        reasoning,
        timeout_seconds: Number(testTimeout) || 20,
      };
      if (testKey.trim()) body.api_key = testKey.trim();
      const data = await apiPost<Record<string, unknown>>("/api/models/diagnostics", body);
      setTestResult(data);
    } catch (err) {
      setTestError(err instanceof ApiError ? `${err.message}${err.code ? `（${err.code}）` : ""}` : "诊断请求失败");
    } finally {
      setTesting(false);
      setTestKey("");
    }
  };

  const errorPath = `selected.${role.key}`;
  const formErrors = errors.filter((e) => !e.path || e.path.startsWith(errorPath));
  const budgetFields: Array<[string, string]> = [
    ["context_window", "上下文窗口 (tokens)"],
    ["input_token_budget", "输入 token 预算"],
    ["effective_char_budget", "有效字符预算"],
    ["map_note_cap_chars", "单块要点上限 (字符)"],
    ["llm_max_chars_setting", "单次输入上限设置"],
    ["visible_output_tokens", "可见输出上限 (tokens)"],
    ["thinking_budget_tokens", "思考预算 (tokens)"],
    ["request_max_tokens", "请求 max_tokens"],
    ["request_timeout_seconds", "请求超时 (秒)"],
  ];

  return (
    <article className="card role-card" data-role-card={role.key} aria-labelledby={`role-title-${role.key}`}>
      <div className="role-head">
        <div>
          <h3 id={`role-title-${role.key}`}>{role.title}</h3>
          <p className="field-hint">{role.desc}</p>
        </div>
        <span className={cx("status-pill", resolved?.resolved ? "is-completed" : "is-queued")}>
          {resolved?.resolved ? "已解析" : current ? "未解析" : role.key === "calibration" ? "继承摘要" : "未选择"}
        </span>
      </div>

      <div className="role-form">
        <label className="field">
          <span>模型</span>
          <select
            id={`role-model-${role.key}`}
            value={model}
            onChange={(e) => {
              const nextRef = e.target.value;
              setModel(nextRef);
              const nextModel = allModels.find((m) => m.ref === nextRef)?.model;
              const nextLevels = nextModel?.reasoning?.available_levels;
              if (nextLevels && nextLevels.length && !nextLevels.includes(reasoning)) {
                setReasoning(nextModel?.reasoning?.default || nextLevels[0]);
              }
            }}
          >
            <option value="">（未选择）</option>
            {allModels.map((m) => <option key={m.ref} value={m.ref}>{m.label} — {m.ref}</option>)}
          </select>
        </label>
        <label className="field">
          <span>推理等级</span>
          <select id={`role-reasoning-${role.key}`} value={reasoning} onChange={(e) => setReasoning(e.target.value)}>
            {levels.map((lvl) => <option key={lvl} value={lvl}>{LEVEL_LABEL[lvl] || lvl}（{lvl}）</option>)}
          </select>
          <span className="field-hint">可选等级来自模型目录中的声明；切换模型会回退到其默认等级。</span>
        </label>
        <div className="role-form-actions">
          <button type="button" className="btn btn-primary" onClick={() => void saveSelection(false)} disabled={saving || !model || !dirty}>
            {saving ? <Spinner className="icon icon-sm" /> : <Icon name="i-check" className="icon icon-sm" />}保存选择
          </button>
          {role.key === "calibration" && current && (
            <button type="button" className="btn btn-ghost" onClick={() => void saveSelection(true)} disabled={saving}>
              改为继承摘要
            </button>
          )}
          {dirty && <span className="field-hint">有未保存的选择更改</span>}
        </div>
      </div>

      {formErrors.length > 0 && (
        <ul className="issue-list error" role="alert">
          {formErrors.map((issue) => (
            <li key={issueKey(issue)}>
              <code>{issue.path || issue.code}</code> {issue.message}
              {issue.hint ? <span className="field-hint"> — {issue.hint}</span> : null}
            </li>
          ))}
        </ul>
      )}

      {resolved && resolved.resolved ? (
        <>
          <div className="role-resolved">
            <div className="role-resolved-grid">
              <div><span className="kv-label">生效模型</span><strong>{resolved.model_ref}</strong></div>
              <div><span className="kv-label">协议</span><strong>{resolved.protocol || resolved.api || "—"}</strong></div>
              <div><span className="kv-label">选择来源</span><strong>{resolved.selection_source || "—"}</strong></div>
              <div>
                <span className="kv-label">凭据</span>
                {resolved.credential?.configured
                  ? <strong className="ok-text">已配置{resolved.credential.source ? ` · ${resolved.credential.source}` : ""}</strong>
                  : <strong className="bad-text">未配置{resolved.credential?.env_name ? `（需设置 ${resolved.credential.env_name}）` : ""}</strong>}
              </div>
              <div><span className="kv-label">上下文 / 输出上限</span><strong>{fmtNumber(resolved.capabilities?.context_window as number | undefined)} / {fmtNumber(resolved.capabilities?.max_output_tokens as number | undefined)} tokens</strong></div>
              <div><span className="kv-label">输入模态</span><strong>{Array.isArray(resolved.capabilities?.input_modalities) ? (resolved.capabilities!.input_modalities as string[]).join(" · ") : "未声明"}</strong></div>
            </div>
            <div className="role-wire">
              <span className="kv-label">推理 {resolved.reasoning?.level || resolved.reasoning_level || "off"} 的 wire 参数</span>
              <pre className="code-block">{JSON.stringify(resolved.reasoning?.wire ?? {}, null, 2)}</pre>
            </div>
            {resolved.warnings && resolved.warnings.length > 0 && (
              <ul className="issue-list warn">
                {resolved.warnings.map((w, i) => {
                  const text = typeof w === "string" ? w : JSON.stringify(w);
                  return <li key={i}>{text}</li>;
                })}
              </ul>
            )}
          </div>

          <div className="budget-block">
            <div className="budget-head">
              <h4>预算预览</h4>
              <div className="budget-controls">
                <label className="field field-compact">
                  <span className="sr-only">单次输入上限（字符，0 = 自动）</span>
                  <div className="input-unit">
                    <input type="number" min={0} step={500} value={budgetChars} onChange={(e) => setBudgetChars(e.target.value)} aria-label={`${role.title}单次输入上限`} />
                    <span>字符</span>
                  </div>
                </label>
                <button type="button" className="btn btn-sm btn-secondary" onClick={() => void refreshBudget()} disabled={budgetBusy}>
                  {budgetBusy ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}刷新预算
                </button>
              </div>
            </div>
            <dl className="budget-grid">
              {budgetFields.map(([key, label]) => (
                <div key={key}>
                  <dt>{label}</dt>
                  <dd>{budget && budget[key] !== null && budget[key] !== undefined ? fmtNumber(budget[key] as number) : "—"}</dd>
                </div>
              ))}
            </dl>
            <p className="field-hint">
              预算由模型声明的上下文窗口、max_output、思考预算与单次输入上限推导（含当前表单里尚未保存的模型/推理等级选择）；这里的「刷新预算」只更新预览，不会保存到目录。
            </p>
          </div>

          <div className="diagnostic-block">
            <div className="diagnostic-controls">
              <label className="field field-compact">
                <span>诊断超时 (秒)</span>
                <div className="input-unit" style={{ width: 110 }}>
                  <input type="number" min={1} max={120} value={testTimeout} onChange={(e) => setTestTimeout(e.target.value)} aria-label={`${role.title}诊断超时（秒）`} />
                </div>
              </label>
              <label className="field field-compact" style={{ flex: 1, minWidth: 180 }}>
                <span>临时 API Key（可选，仅本次测试，不保存）</span>
                <input type="password" autoComplete="off" placeholder="留空则使用已配置凭据" value={testKey} onChange={(e) => setTestKey(e.target.value)} aria-label={`${role.title}临时 API Key`} />
              </label>
              <button type="button" className="btn btn-secondary" onClick={() => void runDiagnostic()} disabled={testing || !model}>
                {testing ? <Spinner className="icon icon-sm" /> : <Icon name="i-zap" className="icon icon-sm" />}测试连接
              </button>
            </div>
            <p className="field-hint">会通过 ChatGateway 向所选模型发送一次最小请求；可能在服务商端产生少量费用。密钥不会回显或写入结果。</p>
            {testError && <div className="callout callout-danger" role="alert"><Icon name="i-alert" /><div><p>{testError}</p></div></div>}
            {testResult && (
              <div className={cx("callout", testResult.ok ? "callout-accent" : "callout-danger")} role="status" data-diagnostic-result={testResult.ok ? "ok" : "error"}>
                <Icon name={testResult.ok ? "i-check" : "i-alert"} />
                <div>
                  {testResult.ok ? (
                    <>
                      <strong>连接成功{typeof testResult.latency_ms === "number" ? ` · 延迟 ${testResult.latency_ms} ms` : ""}</strong>
                      <p>
                        {String(testResult.model_ref || model)} · 协议 {String(testResult.protocol || resolved.protocol || "—")}
                        {testResult.reasoning ? ` · 推理 ${String(testResult.reasoning)}` : ""}
                        {testResult.http_status ? ` · HTTP ${String(testResult.http_status)}` : ""}
                      </p>
                    </>
                  ) : (
                    <>
                      <strong>连接测试失败{testResult.error && typeof (testResult.error as Record<string, unknown>).code === "string" ? `（${String((testResult.error as Record<string, unknown>).code)}）` : ""}</strong>
                      <p>{testResult.error && typeof (testResult.error as Record<string, unknown>).message === "string" ? String((testResult.error as Record<string, unknown>).message) : "模型服务返回错误"}</p>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="callout callout-info">
          <Icon name="i-info" />
          <div>
            <strong>{role.key === "calibration" && !current ? "校准模型继承摘要模型" : "当前选择尚不可用"}</strong>
            <p>
              {resolved?.selection_errors?.length
                ? resolved.selection_errors.map((e) => (typeof e === "string" ? e : JSON.stringify(e))).join("；")
                : "请在上方选择一个模型并保存选择，或检查模型目录的校验结果。"}
            </p>
          </div>
        </div>
      )}
    </article>
  );
}

// --------------------------------------------------------------------------- provider editor
function FieldError({ issues, path }: { issues: ValidationIssue[]; path: string }) {
  const matched = issues.filter((i) => i.path === path && i.severity !== "info");
  if (!matched.length) return null;
  return (
    <>
      {matched.map((issue) => (
        <span key={issueKey(issue)} className="field-error" role="alert">
          {issue.message}{issue.hint ? `（${issue.hint}）` : ""}
        </span>
      ))}
    </>
  );
}

function ModelEditor({
  model,
  mIndex,
  pIndex,
  issues,
  onChange,
  onRemove,
}: {
  model: DraftModel;
  mIndex: number;
  pIndex: number;
  issues: ValidationIssue[];
  onChange: (patch: Partial<DraftModel>) => void;
  onRemove: () => void;
}) {
  const base = `providers[${pIndex}].models[${mIndex}]`;
  const modelIssues = issues.filter((i) => i.path === base || (i.path && i.path.startsWith(`${base}.`)));
  const setLevel = (level: string, patch: Partial<DraftLevel>) => {
    onChange({ levels: { ...model.levels, [level]: { ...model.levels[level], ...patch } } });
  };
  return (
    <div className={cx("model-editor", modelIssues.some((i) => i.severity === "error") && "has-error")} data-model-editor={model.id}>
      <div className="model-editor-head">
        <button type="button" className="model-toggle" aria-expanded={model.expanded} onClick={() => onChange({ expanded: !model.expanded })}>
          <Icon name={model.expanded ? "i-chevron-down" : "i-chevron-right"} className="icon icon-sm" />
          <strong>{model.id || "（未命名模型）"}</strong>
          <span className="field-hint">
            {model.context_window ? `上下文 ${fmtNumber(Number(model.context_window))}` : "上下文未声明"}
            {model.max_output_tokens ? ` · 输出 ${fmtNumber(Number(model.max_output_tokens))}` : ""}
            {" · "}等级 {LEVELS.filter((l) => model.levels[l].enabled).join("/") || "无"}
          </span>
        </button>
        <div className="model-head-actions">
          <Switch checked={model.enabled} onChange={(v) => onChange({ enabled: v })} label={`启用模型 ${model.id}`} />
          <button type="button" className="btn btn-sm btn-ghost danger-text" onClick={onRemove} aria-label={`删除模型 ${model.id}`}>
            <Icon name="i-trash" className="icon icon-sm" />删除
          </button>
        </div>
      </div>

      {modelIssues.length > 0 && (
        <ul className="issue-list error model-issues">
          {modelIssues.map((issue) => (
            <li key={issueKey(issue)}><code>{issue.path}</code> {issue.message}</li>
          ))}
        </ul>
      )}

      {model.expanded && (
        <div className="model-editor-body">
          <div className="form-grid two">
            <label className="field">
              <span>模型 ID</span>
              <input type="text" value={model.id} placeholder="例如 deepseek-ai/DeepSeek-V4-Flash" onChange={(e) => onChange({ id: e.target.value })} aria-label="模型 ID" />
              <FieldError issues={issues} path={`${base}.id`} />
            </label>
            <label className="field">
              <span>显示名称（可选）</span>
              <input type="text" value={model.name} placeholder="默认与模型 ID 相同" onChange={(e) => onChange({ name: e.target.value })} aria-label="模型显示名称" />
              <FieldError issues={issues} path={`${base}.name`} />
            </label>
            <label className="field">
              <span>上下文窗口（tokens）</span>
              <input type="number" min={256} max={10000000} step={1024} value={model.context_window} placeholder="例如 128000" onChange={(e) => onChange({ context_window: e.target.value })} aria-label="上下文窗口（tokens）" />
              <FieldError issues={issues} path={`${base}.context_window`} />
            </label>
            <label className="field">
              <span>最大输出（max_output_tokens）</span>
              <input type="number" min={1} step={256} value={model.max_output_tokens} placeholder="例如 8192" onChange={(e) => onChange({ max_output_tokens: e.target.value })} aria-label="最大输出 tokens" />
              <FieldError issues={issues} path={`${base}.max_output_tokens`} />
            </label>
          </div>

          <fieldset className="fieldset-inline">
            <legend>输入模态</legend>
            <label className="inline-check">
              <input type="checkbox" checked={model.modalities.includes("text")} onChange={(e) => {
                const next = new Set(model.modalities);
                if (e.target.checked) next.add("text"); else next.delete("text");
                onChange({ modalities: Array.from(next) });
              }} />
              <span>文本（text）</span>
            </label>
            <label className="inline-check">
              <input type="checkbox" checked={model.modalities.includes("image")} onChange={(e) => {
                const next = new Set(model.modalities);
                if (e.target.checked) next.add("image"); else next.delete("image");
                onChange({ modalities: Array.from(next) });
              }} />
              <span>图片（image）— OCR 需要</span>
            </label>
            <FieldError issues={issues} path={`${base}.input_modalities`} />
          </fieldset>

          <fieldset className="fieldset-inline compat-grid">
            <legend>模型级 compat</legend>
            <label className="field">
              <span>max_tokens_field</span>
              <select value={model.compat.max_tokens_field} onChange={(e) => onChange({ compat: { ...model.compat, max_tokens_field: e.target.value } })} aria-label="模型 max_tokens 字段名">
                <option value="">（默认）</option>
                <option value="max_tokens">max_tokens</option>
                <option value="max_completion_tokens">max_completion_tokens</option>
              </select>
            </label>
            <label className="inline-check">
              <input type="checkbox" checked={model.compat.supports_reasoning_effort} onChange={(e) => onChange({ compat: { ...model.compat, supports_reasoning_effort: e.target.checked } })} />
              <span>支持 reasoning_effort（OpenAI 协议）</span>
            </label>
            <label className="inline-check">
              <input type="checkbox" checked={model.compat.stream} onChange={(e) => onChange({ compat: { ...model.compat, stream: e.target.checked } })} />
              <span>stream</span>
            </label>
            <label className="field">
              <span>anthropic_version</span>
              <input type="text" value={model.compat.anthropic_version} placeholder="2023-06-01" onChange={(e) => onChange({ compat: { ...model.compat, anthropic_version: e.target.value } })} aria-label="anthropic_version" />
            </label>
            <FieldError issues={issues} path={`${base}.compat`} />
          </fieldset>

          <fieldset className="fieldset-inline">
            <legend>推理等级与 wire 参数</legend>
            <div className="reasoning-row">
              <label className="field field-compact">
                <span>默认等级</span>
                <select value={model.reasoningDefault} onChange={(e) => onChange({ reasoningDefault: e.target.value })} aria-label="默认推理等级">
                  {LEVELS.map((lvl) => <option key={lvl} value={lvl}>{LEVEL_LABEL[lvl]}（{lvl}）</option>)}
                </select>
              </label>
              <p className="field-hint">
                Anthropic：wire 用 <code>{"{\"thinking\":{\"type\":\"disabled\"}}"}</code> 或 <code>{"{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16384}}"}</code>；
                OpenAI：wire 用 <code>{"{\"reasoning_effort\":\"high\"}"}</code>（需开启 supports_reasoning_effort）。
              </p>
            </div>
            <div className="level-grid">
              {LEVELS.map((level) => {
                const d = model.levels[level];
                return (
                  <div key={level} className={cx("level-row", d.enabled && "is-enabled")}>
                    <label className="inline-check level-check">
                      <input type="checkbox" checked={d.enabled} onChange={(e) => setLevel(level, { enabled: e.target.checked })} aria-label={`启用推理等级 ${level}`} />
                      <span>{LEVEL_LABEL[level]}（{level}）</span>
                    </label>
                    {d.enabled ? (
                      <div className="level-fields">
                        <label className="field">
                          <span>wire（JSON 对象）</span>
                          <textarea
                            rows={2}
                            spellCheck={false}
                            value={d.wireText}
                            aria-label={`${level} 等级的 wire JSON`}
                            onChange={(e) => setLevel(level, { wireText: e.target.value })}
                          />
                          <FieldError issues={issues} path={`${base}.reasoning.levels.${level}.wire`} />
                        </label>
                        <label className="field field-compact level-budget">
                          <span>budget_tokens</span>
                          <input type="number" min={1024} step={1024} value={d.budget} placeholder="可选" onChange={(e) => setLevel(level, { budget: e.target.value })} aria-label={`${level} 等级 budget_tokens`} />
                          <FieldError issues={issues} path={`${base}.reasoning.levels.${level}.budget_tokens`} />
                        </label>
                      </div>
                    ) : null}
                  </div>
                );
              })}
            </div>
            <FieldError issues={issues} path={`${base}.reasoning.default`} />
          </fieldset>
        </div>
      )}
    </div>
  );
}

function ProviderEditor({
  provider,
  pIndex,
  issues,
  onChange,
  onRemove,
  onChanged,
}: {
  provider: DraftProvider;
  pIndex: number;
  issues: ValidationIssue[];
  onChange: (patch: Partial<DraftProvider>) => void;
  onRemove: () => void;
  onChanged: () => void;
}) {
  const toast = useToast();
  const base = `providers[${pIndex}]`;
  const [secretInput, setSecretInput] = useState("");
  const [credBusy, setCredBusy] = useState(false);
  const [credStatus, setCredStatus] = useState<CatalogProvider["credential"] | null>(null);
  const live = useMemo(() => {
    // find the matching live provider by id when the draft id still exists in the saved catalog
    return null as CatalogProvider | null;
  }, []);
  void live;
  const [credError, setCredError] = useState<string | null>(null);

  const saveSecret = async () => {
    const value = secretInput.trim();
    if (!value) { setCredError("请输入 API Key。"); return; }
    setCredBusy(true);
    setCredError(null);
    try {
      const data = await apiPut<Record<string, unknown>>(`/api/models/providers/${encodeURIComponent(provider.id.trim())}/secret`, { api_key: value });
      setSecretInput("");
      setCredStatus({ configured: Boolean(data.configured), source: (data.source as string) || null, env_name: (data.env_name as string) || null, dsh_ref: (data.dsh_ref as string) || null, secret_store_entry: Boolean(data.secret_store_entry) });
      toast.push(`「${provider.name || provider.id}」的 API Key 已保存（不会回显）`);
      onChanged();
    } catch (err) {
      setCredError(err instanceof ApiError ? err.message : "保存密钥失败");
    } finally {
      setCredBusy(false);
    }
  };

  const clearSecret = async () => {
    setCredBusy(true);
    setCredError(null);
    try {
      const data = await apiDelete<Record<string, unknown>>(`/api/models/providers/${encodeURIComponent(provider.id.trim())}/secret`);
      setCredStatus({ configured: Boolean(data.configured), source: (data.source as string) || null, env_name: (data.env_name as string) || null, dsh_ref: (data.dsh_ref as string) || null, secret_store_entry: Boolean(data.secret_store_entry) });
      toast.push(data.removed ? "已删除本机保存的密钥" : "本机密钥库中没有该服务的密钥");
      onChanged();
    } catch (err) {
      setCredError(err instanceof ApiError ? err.message : "删除密钥失败");
    } finally {
      setCredBusy(false);
    }
  };

  const refreshCredential = useCallback(async () => {
    if (!provider.id.trim()) return;
    try {
      const data = await apiGet<Record<string, unknown>>(`/api/models/providers/${encodeURIComponent(provider.id.trim())}/credential-status`);
      if (data.ok !== false) {
        setCredStatus({ configured: Boolean(data.configured), source: (data.source as string) || null, env_name: (data.env_name as string) || null, dsh_ref: (data.dsh_ref as string) || null, secret_store_entry: Boolean(data.secret_store_entry), error: (data.error as string) || null });
      }
    } catch {
      /* provider may be unsaved in the draft; credential status stays unknown */
    }
  }, [provider.id]);

  useEffect(() => { void refreshCredential(); }, [refreshCredential]);

  const providerIssues = issues.filter((i) => i.path === base || (i.path && i.path.startsWith(`${base}.`) && !i.path.startsWith(`${base}.models[`)));
  const credential = credStatus;
  const credentialSources = provider.credential_sources.split(",").map((s) => s.trim()).filter(Boolean);
  const secretStoreEnabled = credentialSources.includes("secret_store");

  return (
    <article className="card provider-editor" data-provider-editor={provider.id}>
      <div className="provider-editor-head">
        <div className="provider-id">
          <span className="provider-logo" aria-hidden="true">{(provider.name || provider.id || "P").slice(0, 2).toUpperCase()}</span>
          <div>
            <h3>{provider.name || provider.id || "（未命名服务）"} <span className="tag">{provider.api}</span></h3>
            <p className="provider-url">{provider.base_url || "尚未填写 Base URL"}</p>
          </div>
        </div>
        <div className="provider-head-actions">
          <span className={cx("status-inline", credential?.configured && "status-success")}>
            <span className="status-dot" aria-hidden="true" />
            {credential?.configured ? `凭据已配置${credential.source ? ` · ${credential.source}` : ""}` : "凭据未配置"}
          </span>
          <label className="inline-check compact">
            <input type="checkbox" checked={provider.enabled} onChange={(e) => onChange({ enabled: e.target.checked })} />
            <span>启用</span>
          </label>
        </div>
      </div>

      {providerIssues.length > 0 && (
        <ul className="issue-list error" role="alert">
          {providerIssues.map((issue) => <li key={issueKey(issue)}><code>{issue.path}</code> {issue.message}</li>)}
        </ul>
      )}

      <div className="form-grid two">
        <label className="field">
          <span>服务 ID（<code>provider_id</code>，用于 model_ref）</span>
          <input type="text" value={provider.id} placeholder="例如 siliconflow" onChange={(e) => onChange({ id: e.target.value })} aria-label="服务 ID" />
          <FieldError issues={issues} path={`${base}.id`} />
        </label>
        <label className="field">
          <span>显示名称</span>
          <input type="text" value={provider.name} placeholder="例如 SiliconFlow" onChange={(e) => onChange({ name: e.target.value })} aria-label="服务显示名称" />
          <FieldError issues={issues} path={`${base}.name`} />
        </label>
        <label className="field">
          <span>协议</span>
          <select value={provider.api} onChange={(e) => onChange({ api: e.target.value })} aria-label="协议">
            {PROTOCOLS.map((p) => <option key={p.value} value={p.value}>{p.label}</option>)}
          </select>
          <FieldError issues={issues} path={`${base}.api`} />
        </label>
        <label className="field">
          <span>Base URL</span>
          <input type="url" value={provider.base_url} placeholder="https://api.example.com/v1/chat/completions" onChange={(e) => onChange({ base_url: e.target.value })} aria-label="Base URL" />
          <FieldError issues={issues} path={`${base}.base_url`} />
        </label>
        <label className="field">
          <span>API Path（可选，覆盖 URL 路径）</span>
          <input type="text" value={provider.api_path} placeholder="例如 /v1/chat/completions 或 /v1/messages" onChange={(e) => onChange({ api_path: e.target.value })} aria-label="API Path" />
          <FieldError issues={issues} path={`${base}.api_path`} />
        </label>
        <label className="field">
          <span>API Key 环境变量名</span>
          <input type="text" value={provider.api_key_env} placeholder="例如 SILICONFLOW_API_KEY" onChange={(e) => onChange({ api_key_env: e.target.value })} aria-label="API Key 环境变量名" />
          <FieldError issues={issues} path={`${base}.api_key_env`} />
        </label>
        <label className="field">
          <span>凭据来源顺序（逗号分隔：env, secret_store, dsh_credentials）</span>
          <input type="text" value={provider.credential_sources} placeholder="留空使用默认：env → secret_store → dsh" onChange={(e) => onChange({ credential_sources: e.target.value })} aria-label="凭据来源顺序" />
        </label>
        <label className="field">
          <span>DSH 凭据引用（可选）</span>
          <input type="text" value={provider.dsh_ref} placeholder="例如 CNKI_API_KEY" onChange={(e) => onChange({ dsh_ref: e.target.value })} aria-label="DSH 凭据引用" />
        </label>
      </div>

      <fieldset className="fieldset-inline compat-grid">
        <legend>服务级 compat</legend>
        <label className="field">
          <span>max_tokens_field（默认）</span>
          <select value={provider.compat.max_tokens_field} onChange={(e) => onChange({ compat: { ...provider.compat, max_tokens_field: e.target.value } })} aria-label="服务默认 max_tokens 字段名">
            <option value="">（默认）</option>
            <option value="max_tokens">max_tokens</option>
            <option value="max_completion_tokens">max_completion_tokens</option>
          </select>
        </label>
        <label className="field">
          <span>system_role</span>
          <input type="text" value={provider.compat.system_role} placeholder="可选" onChange={(e) => onChange({ compat: { ...provider.compat, system_role: e.target.value } })} aria-label="system_role" />
        </label>
        <label className="inline-check">
          <input type="checkbox" checked={provider.compat.supports_reasoning_effort} onChange={(e) => onChange({ compat: { ...provider.compat, supports_reasoning_effort: e.target.checked } })} />
          <span>支持 reasoning_effort</span>
        </label>
        <FieldError issues={issues} path={`${base}.compat`} />
      </fieldset>

      <div className="credential-block">
        <div className="credential-info">
          <strong>凭据状态</strong>
          <span className="field-hint">
            {credential?.configured
              ? `已配置（来源：${credential.source || "未知"}${credential.env_name ? ` · 环境变量 ${credential.env_name}` : ""}${credential.dsh_ref ? ` · DSH 引用 ${credential.dsh_ref}` : ""}${credential.secret_store_entry ? " · 本机密钥库" : ""}）`
              : credential?.error || "未配置：可通过环境变量、本机密钥库（下方）或 DSH 引用提供；密钥值不会回显。"}
          </span>
        </div>
        <div className="credential-actions">
          <label className="field field-compact" style={{ flex: 1, minWidth: 180 }}>
            <span className="sr-only">API Key（只写）</span>
            <input
              type="password"
              autoComplete="off"
              placeholder="输入 API Key（只写，不回显）"
              value={secretInput}
              onChange={(e) => setSecretInput(e.target.value)}
              aria-label={`${provider.name || provider.id} API Key（只写）`}
              disabled={!provider.id.trim()}
            />
          </label>
          <button type="button" className="btn btn-sm btn-secondary" onClick={() => void saveSecret()} disabled={credBusy || !secretInput.trim() || !provider.id.trim() || !secretStoreEnabled}>
            {credBusy ? <Spinner className="icon icon-sm" /> : <Icon name="i-shield" className="icon icon-sm" />}保存到本机密钥库
          </button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => void clearSecret()} disabled={credBusy || !provider.id.trim() || !secretStoreEnabled}>
            删除已存密钥
          </button>
        </div>
        {credError && <p className="field-error" role="alert">{credError}</p>}
        {!secretStoreEnabled && (
          <p className="field-hint">
            本机密钥库未启用：该服务的「凭据来源顺序」不含 <code>secret_store</code>。请在上方凭据来源中加入 <code>secret_store</code> 并保存草稿后，再保存密钥；也可以使用环境变量或 DSH 引用。
          </p>
        )}
        <p className="field-hint">保存后密钥只存在本机（<code>configs/secrets/provider_keys.json</code>），界面只返回是否已配置、来源与环境变量名；目录 JSON 中禁止出现密钥字段。</p>
      </div>

      <div className="provider-models">
        <div className="provider-models-head">
          <strong>模型（{provider.models.length}）</strong>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => onChange({
              models: [
                ...provider.models,
                {
                  key: nextKey("m"),
                  id: "",
                  name: "",
                  enabled: true,
                  context_window: "",
                  max_output_tokens: "",
                  modalities: ["text"],
                  compat: emptyCompat(),
                  reasoningDefault: "off",
                  levels: emptyLevels(),
                  expanded: true,
                },
              ],
            })}
          >
            <Icon name="i-plus" className="icon icon-sm" />添加模型
          </button>
        </div>
        {provider.models.length === 0 && <p className="field-hint">这个服务还没有模型。添加模型后才能在角色选择中使用。</p>}
        {provider.models.map((model, mi) => (
          <ModelEditor
            key={model.key}
            model={model}
            mIndex={mi}
            pIndex={pIndex}
            issues={issues}
            onChange={(patch) => onChange({ models: provider.models.map((m) => (m.key === model.key ? { ...m, ...patch } : m)) })}
            onRemove={() => onChange({ models: provider.models.filter((m) => m.key !== model.key) })}
          />
        ))}
      </div>

      <div className="provider-editor-foot">
        <button type="button" className="btn btn-sm btn-ghost danger-text" onClick={onRemove}>
          <Icon name="i-trash" className="icon icon-sm" />删除这个服务（草稿）
        </button>
      </div>
    </article>
  );
}

// --------------------------------------------------------------------------- main panel
export function ModelsPanel({ bootstrap }: { bootstrap: BootstrapResponse | null }) {
  const toast = useToast();
  const [view, setView] = useState<CatalogView | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [providers, setProviders] = useState<DraftProvider[]>([]);
  const [dirty, setDirty] = useState(false);
  const [issues, setIssues] = useState<ValidationIssue[]>([]);
  const [saving, setSaving] = useState(false);
  const [validating, setValidating] = useState(false);
  const [saveMessage, setSaveMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const data = await apiGet<CatalogView>("/api/models/catalog");
      if (data.ok === false) throw new ApiError("模型目录加载失败", "catalog_error", 400);
      setView(data);
      setProviders(draftFromView(data));
      setDirty(false);
      setIssues([...(data.validation?.errors || []), ...(data.validation?.warnings || [])]);
    } catch (err) {
      setLoadError(err instanceof ApiError ? err.message : "模型目录加载失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const allModels = useMemo(() => {
    const list: Array<{ ref: string; label: string; model: CatalogModel }> = [];
    for (const p of (view?.providers || [])) {
      for (const m of (p.models || [])) {
        const ref = m.model_ref || `${p.id}/${m.id}`;
        list.push({ ref, label: `${p.name || p.id} · ${m.name || m.id}`, model: m });
      }
    }
    return list;
  }, [view]);

  const updateProvider = (key: string, patch: Partial<DraftProvider>) => {
    setProviders((prev) => prev.map((p) => (p.key === key ? { ...p, ...patch } : p)));
    setDirty(true);
    setSaveMessage(null);
  };

  const removeProvider = (key: string) => {
    setProviders((prev) => prev.filter((p) => p.key !== key));
    setDirty(true);
    setSaveMessage(null);
  };

  const addProvider = () => {
    setProviders((prev) => [
      ...prev,
      {
        key: nextKey("p"),
        id: "",
        name: "",
        enabled: true,
        api: "openai_chat",
        base_url: "",
        api_path: "",
        api_key_env: "",
        dsh_ref: "",
        credential_sources: "",
        compat: emptyCompat(),
        models: [],
      },
    ]);
    setDirty(true);
    setSaveMessage(null);
  };

  const validateDraft = async () => {
    if (!view) return;
    setValidating(true);
    setSaveMessage(null);
    try {
      const built = buildDocument(view.schema || "vivid-model-config/2", view.revision, view.defaults, view.selected || {}, providers);
      setIssues([...built.localErrors]);
      if (built.localErrors.length) {
        setSaveMessage({ kind: "error", text: "草稿中存在格式错误，请先修正后再校验。" });
        return;
      }
      const data = await apiPost<{ ok: boolean; validation?: ValidationResult; error?: { message?: string; details?: { issues?: ValidationIssue[] } }; preview?: { resolved?: Record<string, ResolvedRoleView | null> | null } }>("/api/models/catalog/validate", { catalog: built.document, strict: true });
      const result = data.validation;
      if (result) {
        setIssues([...(result.errors || []), ...(result.warnings || [])]);
        setSaveMessage(result.ok ? { kind: "ok", text: "校验通过：草稿可以保存（尚未写入磁盘）。" } : { kind: "error", text: `校验失败：${result.errors.length} 个错误需要修正。` });
      } else if (data.error) {
        const errIssues = data.error.details?.issues || [];
        setIssues(errIssues);
        setSaveMessage({ kind: "error", text: data.error.message || "校验请求失败" });
      }
    } catch (err) {
      const errIssues = err instanceof ApiError && Array.isArray(err.details?.issues) ? (err.details!.issues as ValidationIssue[]) : [];
      setIssues(errIssues);
      setSaveMessage({ kind: "error", text: err instanceof ApiError ? err.message : "校验请求失败" });
    } finally {
      setValidating(false);
    }
  };

  const saveDraft = async () => {
    if (!view) return;
    setSaving(true);
    setSaveMessage(null);
    try {
      const built = buildDocument(view.schema || "vivid-model-config/2", view.revision, view.defaults, view.selected || {}, providers);
      setIssues([...built.localErrors]);
      if (built.localErrors.length) {
        setSaveMessage({ kind: "error", text: "草稿中存在格式错误，请先修正后再保存。" });
        return;
      }
      const body: Record<string, unknown> = { catalog: built.document };
      if (typeof view.revision === "number") body.expected_revision = view.revision;
      const data = await apiPut<{ ok: boolean; revision?: number; validation?: ValidationResult; catalog?: CatalogView }>("/api/models/catalog", body);
      if (data.ok === false) throw new ApiError("保存失败", "save_failed", 400);
      if (data.catalog) {
        setView(data.catalog);
        setProviders(draftFromView(data.catalog));
      } else {
        await load();
      }
      setDirty(false);
      const v = data.validation;
      setIssues([...(v?.errors || []), ...(v?.warnings || [])]);
      setSaveMessage({ kind: "ok", text: `已保存（revision ${data.revision ?? "?"}）。新提交的任务将使用更新后的模型配置。` });
      toast.push("模型目录已保存");
    } catch (err) {
      const errIssues = err instanceof ApiError && Array.isArray(err.details?.issues) ? (err.details!.issues as ValidationIssue[]) : [];
      if (errIssues.length) setIssues(errIssues);
      setSaveMessage({ kind: "error", text: err instanceof ApiError ? `${err.message}${err.code ? `（${err.code}）` : ""}` : "保存失败" });
    } finally {
      setSaving(false);
    }
  };

  const discard = async () => {
    await load();
    setSaveMessage(null);
    toast.push("已放弃未保存的更改");
  };

  if (loading && !view) {
    return (
      <section className="settings-panel" data-settings-panel="models">
        <div className="panel-heading">
          <h2>模型与上下文</h2>
          <p>正在读取模型目录…</p>
        </div>
        <div className="card skeleton-card" aria-hidden="true"><span className="skeleton-line short" /><span className="skeleton-line" /><span className="skeleton-line mid" /></div>
      </section>
    );
  }
  if (loadError || !view) {
    return (
      <section className="settings-panel" data-settings-panel="models">
        <div className="panel-heading"><h2>模型与上下文</h2></div>
        <div className="callout callout-danger" role="alert">
          <Icon name="i-alert" />
          <div><strong>模型目录加载失败</strong><p>{loadError || "未知错误"}</p></div>
          <div className="callout-actions"><button type="button" className="btn btn-sm btn-secondary" onClick={() => void load()}>重试</button></div>
        </div>
      </section>
    );
  }

  const errorCount = issues.filter((i) => i.severity === "error").length;
  const warnCount = issues.filter((i) => i.severity === "warning").length;
  const validationOk = errorCount === 0;
  const modelRefCount = providers.reduce((n, p) => n + p.models.length, 0);

  return (
    <section className="settings-panel" data-settings-panel="models">
      <div className="panel-heading">
        <h2>模型与上下文</h2>
        <p>为不同角色选择服务、模型、推理等级与单次输入预算。修改保存后只影响新提交的任务；单次任务可在「新建任务 → AI 设置」中临时覆盖。</p>
      </div>

      <div className="catalog-status card" role="status">
        <div className="catalog-status-main">
          <span className={cx("status-pill", validationOk ? "is-completed" : "is-failed")}>
            <Icon name={validationOk ? "i-check" : "i-alert"} className="icon icon-xs" />
            {validationOk ? "目录校验通过" : `${errorCount} 个校验错误`}
          </span>
          <span className="field-hint">
            模式 <code>{view.mode || "—"}</code> · revision <code>{view.revision ?? "—"}</code> · 服务 {providers.length} 个 / 模型 {modelRefCount} 个
            {warnCount > 0 ? ` · ${warnCount} 条警告` : ""}
            {dirty ? " · 有未保存的更改" : ""}
          </span>
        </div>
        <div className="catalog-status-actions">
          <button type="button" className="btn btn-sm btn-secondary" onClick={() => void validateDraft()} disabled={validating || saving}>
            {validating ? <Spinner className="icon icon-sm" /> : <Icon name="i-shield" className="icon icon-sm" />}校验草稿
          </button>
          <button type="button" className="btn btn-sm btn-primary" onClick={() => void saveDraft()} disabled={saving || validating || !dirty}>
            {saving ? <Spinner className="icon icon-sm" /> : <Icon name="i-check" className="icon icon-sm" />}保存草稿
          </button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => void discard()} disabled={saving || !dirty}>放弃更改</button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => void load()} disabled={loading || saving} aria-label="重新载入模型目录">
            <Icon name="i-refresh" className="icon icon-sm" />重新载入
          </button>
        </div>
      </div>

      {view.mode === "legacy" && (
        <div className="callout callout-info">
          <Icon name="i-info" />
          <div>
            <strong>当前没有模型目录文件（legacy 模式）</strong>
            <p>以下角色解析来自旧配置的预览；保存草稿会创建 <code>configs/models/catalog.json</code> 并切换到目录模式。也可以继续使用旧版 Provider 偏好设置。</p>
          </div>
        </div>
      )}

      {saveMessage && (
        <div className={cx("callout", saveMessage.kind === "ok" ? "callout-accent" : "callout-danger")} role={saveMessage.kind === "ok" ? "status" : "alert"}>
          <Icon name={saveMessage.kind === "ok" ? "i-check" : "i-alert"} />
          <div><strong>{saveMessage.kind === "ok" ? "模型目录" : "需要修正"}</strong><p>{saveMessage.text}</p></div>
        </div>
      )}

      {issues.length > 0 && (
        <div className={cx("card issue-card", errorCount > 0 && "has-error")} role={errorCount > 0 ? "alert" : "status"} aria-label="校验问题列表">
          <h3 className="card-title">校验问题 <span className="count">{issues.length}</span></h3>
          <ul className="issue-list">
            {issues.map((issue) => (
              <li key={issueKey(issue)} className={`issue-${issue.severity}`}>
                <span className="tag">{issue.severity}</span> <code>{issue.path || "$"}</code> {issue.message}
                {issue.hint ? <span className="field-hint"> — {issue.hint}</span> : null}
              </li>
            ))}
          </ul>
        </div>
      )}

      <h3 className="section-title">角色选择与预算</h3>
      <div className="role-cards">
        {ROLES.map((role) => (
          <RoleCard key={role.key} role={role} view={view} allModels={allModels} onSaved={load} onError={(m) => toast.push(m, "error")} />
        ))}
      </div>

      <div className="section-head-row">
        <h3 className="section-title">服务与模型目录（草稿）</h3>
        <button type="button" className="btn btn-sm btn-secondary" onClick={addProvider}>
          <Icon name="i-plus" className="icon icon-sm" />添加服务
        </button>
      </div>
      <p className="field-hint" style={{ marginTop: -6 }}>
        编辑只修改页面上的草稿；点击上方「校验草稿」可先做严格校验（错误带字段路径），确认后点「保存草稿」原子写入并提升 revision。
        provider 的 <code>api</code> 即协议；模型的上下文窗口、最大输出、输入模态与各推理等级的 wire 参数都在下方逐项声明。
      </p>

      {providers.length === 0 ? (
        <EmptyState icon="i-zap" title="还没有配置任何模型服务">
          点击「添加服务」填写协议、Base URL、API Key 环境变量与模型；或切换到「AI 服务」使用旧版偏好配置。
          <div className="empty-actions" style={{ marginTop: 10 }}>
            <button type="button" className="btn btn-primary btn-sm" onClick={addProvider}><Icon name="i-plus" className="icon icon-sm" />添加服务</button>
          </div>
        </EmptyState>
      ) : (
        <div className="provider-editor-list">
          {providers.map((provider, pi) => (
            <ProviderEditor
              key={provider.key}
              provider={provider}
              pIndex={pi}
              issues={issues}
              onChange={(patch) => updateProvider(provider.key, patch)}
              onRemove={() => removeProvider(provider.key)}
              onChanged={() => void load()}
            />
          ))}
        </div>
      )}

      <div className="callout callout-info">
        <Icon name="i-info" />
        <div>
          <strong>密钥与安全</strong>
          <p>
            模型目录只保存环境变量名、凭据来源与 DSH 引用，<strong>禁止出现密钥字段</strong>；保存时校验会拒绝 secret-like 字段。
            密钥通过环境变量、本机密钥库（<code>configs/secrets/provider_keys.json</code>，只写）或 DSH 引用解析；界面只显示是否已配置、来源与环境变量名，从不回显密钥值。
          </p>
        </div>
      </div>
    </section>
  );
}

export default ModelsPanel;
