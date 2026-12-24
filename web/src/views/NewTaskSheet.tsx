import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiGet, apiPostForm } from "../api";
import type { BootstrapResponse, CatalogView, Job } from "../types";
import { Icon, Spinner, useDialogA11y, useToast } from "../components/ui";
import { cx } from "../utils";

const PLATFORM_FROM_URL: Array<{ test: RegExp; platform: string; label: string }> = [
  { test: /bilibili\.com|b23\.tv/i, platform: "bilibili", label: "B站" },
  { test: /douyin\.com|iesdouyin\.com/i, platform: "douyin", label: "抖音" },
  { test: /youtube\.com|youtu\.be/i, platform: "youtube", label: "YouTube" },
];

function classifyUrl(value: string): { valid: boolean; platform: string; label: string } {
  if (!/^https?:\/\/[^\s]+$/i.test(value) || !/^https?:\/\/[^/\s]+\.[^/\s]+/i.test(value)) {
    return { valid: false, platform: "generic", label: "不是有效链接" };
  }
  for (const rule of PLATFORM_FROM_URL) {
    if (rule.test.test(value)) return { valid: true, platform: rule.platform, label: rule.label };
  }
  return { valid: true, platform: "generic", label: "通用链接" };
}

interface ParsedSource {
  value: string;
  valid: boolean;
  platform: string;
  label: string;
}

function parseSources(raw: string): ParsedSource[] {
  const seen = new Set<string>();
  const items: ParsedSource[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const value = line.trim();
    if (!value || seen.has(value)) continue;
    seen.add(value);
    items.push({ value, ...classifyUrl(value) });
  }
  return items;
}

const PRESETS = [
  { value: "both", title: "标准速读", tag: "推荐", desc: "逐字稿、摘要、校准稿与全部工件" },
  { value: "transcript", title: "只要逐字稿", tag: "", desc: "跳过摘要与校准，速度更快、消耗更少" },
  { value: "summary", title: "精读摘要", tag: "", desc: "只输出摘要与要点，适合先快速筛选内容" },
] as const;

const REASONING_LABELS: Record<string, string> = { off: "关", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" };

// Client-side mirror of the server upload whitelist (app/web.py).  The backend
// stays authoritative; this only gives immediate, explicit Chinese feedback
// when a file is picked or dropped (audit F-UI-05).
export const ALLOWED_UPLOAD_EXTENSIONS = [
  "mp4", "mkv", "mov", "webm", "avi", "flv", "m4v",
  "mp3", "wav", "m4a", "flac", "aac", "ogg",
] as const;
export const MAX_UPLOAD_BYTES = 256 * 1024 * 1024;
const UPLOAD_FORMAT_HINT = "mp4、mkv、mov、webm、mp3、wav、m4a 等";

export function uploadFileExtension(name: string): string {
  const base = String(name || "").split(/[\\/]/).pop() || "";
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : "";
}

/** Returns a user-facing Chinese error for an unacceptable upload, or null when accepted. */
export function validateUploadFile(candidate: { name: string; size: number }): string | null {
  const ext = uploadFileExtension(candidate.name);
  if (!ext || !(ALLOWED_UPLOAD_EXTENSIONS as readonly string[]).includes(ext)) {
    const shown = ext ? `.${ext}` : "（无扩展名）";
    return `不支持的文件类型 ${shown}：「${candidate.name}」。仅支持常见视频/音频格式（${UPLOAD_FORMAT_HINT}），例如 .mp4、.mkv、.mp3、.wav。`;
  }
  if (!Number.isFinite(candidate.size) || candidate.size <= 0) {
    return `文件「${candidate.name}」是空的（0 字节），无法提交。请选择有效的视频或音频文件。`;
  }
  if (candidate.size > MAX_UPLOAD_BYTES) {
    return `文件「${candidate.name}」过大（${(candidate.size / (1024 * 1024)).toFixed(1)} MB），单个文件上限为 ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB。`;
  }
  return null;
}

interface NewTaskSheetProps {
  open: boolean;
  onClose: () => void;
  bootstrap: BootstrapResponse | null;
  onCreated: (jobs: Job[]) => void;
}

export function NewTaskSheet({ open, onClose, bootstrap, onCreated }: NewTaskSheetProps) {
  const sheetRef = useRef<HTMLElement>(null);
  const firstFieldRef = useRef<HTMLTextAreaElement>(null);
  const toast = useToast();

  const [sourceTab, setSourceTab] = useState<"urls" | "local">("urls");
  const [urlText, setUrlText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preset, setPreset] = useState<string>("both");
  const [projectName, setProjectName] = useState("");
  const [keepFiles, setKeepFiles] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [whisperModel, setWhisperModel] = useState("");
  const [acquisitionMode, setAcquisitionMode] = useState("");
  const [transcriptionBackend, setTranscriptionBackend] = useState("");
  const [visionBackend, setVisionBackend] = useState("");
  const [language, setLanguage] = useState("");
  const [overrideAi, setOverrideAi] = useState(false);
  const [catalog, setCatalog] = useState<CatalogView | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [modelRef, setModelRef] = useState("");
  const [reasoning, setReasoning] = useState("");
  const [maxChars, setMaxChars] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [urlTouched, setUrlTouched] = useState(false);

  const defaults = bootstrap?.defaults;
  const options = bootstrap?.options;

  useDialogA11y(open, onClose, sheetRef as React.RefObject<HTMLElement>);

  // Reset transient state each time the sheet opens; seed from live defaults.
  useEffect(() => {
    if (!open) return;
    setSourceTab("urls");
    setUrlText("");
    setFile(null);
    setPreset("both");
    setProjectName("");
    setKeepFiles(defaults?.keep_files ?? true);
    setAdvancedOpen(false);
    setWhisperModel(defaults?.whisper_model || "");
    setAcquisitionMode(defaults?.acquisition_mode || "auto");
    setTranscriptionBackend(defaults?.transcription_backend || "auto");
    setVisionBackend(defaults?.vision_backend || "auto");
    setLanguage(defaults?.language || "zh");
    setOverrideAi(false);
    setModelRef(catalog?.selected?.summary?.model || "");
    setReasoning(catalog?.selected?.summary?.reasoning || "");
    setMaxChars(defaults?.llm_max_chars ? String(defaults.llm_max_chars) : "");
    setFormError(null);
    setFileError(null);
    setUrlTouched(false);
    const timer = window.setTimeout(() => firstFieldRef.current?.focus(), 40);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Load the model catalog lazily when the user chooses to override AI settings for this task.
  useEffect(() => {
    if (!open || !overrideAi || catalog) return;
    let cancelled = false;
    (async () => {
      try {
        const data = await apiGet<CatalogView>("/api/models/catalog");
        if (cancelled) return;
        setCatalog(data);
        setCatalogError(null);
        const selected = data.selected?.summary;
        if (selected?.model) setModelRef(selected.model);
        if (selected?.reasoning) setReasoning(selected.reasoning);
      } catch (err) {
        if (!cancelled) setCatalogError(err instanceof ApiError ? err.message : "模型目录加载失败");
      }
    })();
    return () => { cancelled = true; };
  }, [open, overrideAi, catalog]);

  const parsed = useMemo(() => parseSources(urlText), [urlText]);
  const validUrls = useMemo(() => parsed.filter((p) => p.valid), [parsed]);
  const invalidUrls = useMemo(() => parsed.filter((p) => !p.valid), [parsed]);

  const overrideModels = useMemo(() => {
    const list: Array<{ ref: string; label: string }> = [];
    if (!catalog) return list;
    for (const provider of catalog.providers || []) {
      for (const model of provider.models || []) {
        const ref = model.model_ref || `${provider.id}/${model.id}`;
        list.push({ ref, label: `${provider.name || provider.id} · ${model.name || model.id}` });
      }
    }
    return list;
  }, [catalog]);

  const selectedModel = useMemo(() => {
    if (!catalog) return null;
    for (const provider of catalog.providers || []) {
      for (const model of provider.models || []) {
        if ((model.model_ref || `${provider.id}/${model.id}`) === modelRef) return model;
      }
    }
    return null;
  }, [catalog, modelRef]);

  const reasoningLevels = useMemo(() => {
    const fromModel = selectedModel?.reasoning?.available_levels;
    if (fromModel && fromModel.length) return fromModel;
    return catalog?.providers ? ["off"] : (options?.model_reasoning_levels || ["off"]);
  }, [selectedModel, catalog, options]);

  // Keep the reasoning value valid when the chosen model changes.
  useEffect(() => {
    if (!overrideAi) return;
    if (reasoning && reasoningLevels.length && !reasoningLevels.includes(reasoning)) {
      setReasoning(selectedModel?.reasoning?.default && reasoningLevels.includes(selectedModel.reasoning.default) ? selectedModel.reasoning.default : reasoningLevels[0]);
    }
  }, [overrideAi, reasoning, reasoningLevels, selectedModel]);

  const defaultModelLabel = useMemo(() => {
    const msg = (bootstrap?.models_summary as { selected?: Record<string, string | null> } | undefined)?.selected;
    return msg?.summary || defaults?.summary_model || "—";
  }, [bootstrap, defaults]);

  const hasInput = sourceTab === "urls" ? validUrls.length > 0 : Boolean(file);
  const showUrlError = urlTouched && sourceTab === "urls" && validUrls.length === 0;

  // Single validation gate for both ways of providing a local file (picker and drag & drop).
  const acceptUpload = (candidate: File | null): boolean => {
    if (!candidate) {
      setFile(null);
      setFileError(null);
      return true;
    }
    const error = validateUploadFile(candidate);
    if (error) {
      setFile(null);
      setFileError(error);
      return false;
    }
    setFileError(null);
    setFile(candidate);
    return true;
  };

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setFormError(null);
    setUrlTouched(true);
    if (!hasInput) {
      setFormError(sourceTab === "urls" ? "请至少填写一个有效的视频链接。" : fileError || "请先选择一个本地视频或音频文件。");
      if (sourceTab === "urls") firstFieldRef.current?.focus();
      return;
    }
    if (sourceTab === "local" && file) {
      const fileProblem = validateUploadFile(file);
      if (fileProblem) {
        setFormError(fileProblem);
        setFile(null);
        setFileError(fileProblem);
        return;
      }
    }
    if (overrideAi && !modelRef) {
      setFormError("已勾选「本次覆盖」，请选择摘要模型，或取消勾选以使用全局默认。");
      return;
    }
    const form = new FormData();
    if (sourceTab === "urls") {
      form.append("source", validUrls.map((item) => item.value).join("\n"));
    } else if (file) {
      form.append("media_file", file, file.name);
      form.append("platform", "local");
    }
    form.append("output_format", preset);
    if (projectName.trim()) form.append("project_name", projectName.trim());
    if (defaults?.data_dir) form.append("data_dir", defaults.data_dir);
    form.append("keep_files", keepFiles ? "true" : "false");
    if (whisperModel) form.append("whisper_model", whisperModel);
    if (acquisitionMode) form.append("acquisition_mode", acquisitionMode);
    if (transcriptionBackend) form.append("transcription_backend", transcriptionBackend);
    if (visionBackend) form.append("vision_backend", visionBackend);
    if (language.trim()) form.append("language", language.trim());
    if (overrideAi) {
      form.append("summary_model_ref", modelRef);
      if (reasoning) form.append("summary_reasoning", reasoning);
      if (maxChars.trim() !== "" && Number.isFinite(Number(maxChars))) form.append("llm_max_chars", String(Math.max(0, Math.round(Number(maxChars)))));
    }

    setSubmitting(true);
    try {
      const data = await apiPostForm<{ ok: boolean; job: Job; jobs: Job[]; batch?: { count: number } }>("/api/jobs", form);
      const jobs = data.jobs && data.jobs.length ? data.jobs : data.job ? [data.job] : [];
      toast.push(jobs.length > 1 ? `已提交 ${jobs.length} 个任务，正在后台处理` : "任务已提交，正在后台处理");
      onCreated(jobs);
      onClose();
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : "提交失败，请稍后重试");
    } finally {
      setSubmitting(false);
    }
  };

  if (!open) return null;

  return (
    <>
      <div className="backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="sheet" id="new-task-sheet" role="dialog" aria-modal="true" aria-labelledby="sheet-title" ref={sheetRef}>
        <form id="new-task-form" onSubmit={submit} noValidate>
          <header className="sheet-head">
            <div>
              <h2 id="sheet-title">新建任务</h2>
              <p>粘贴视频链接或选择本地文件，Vivid 会在后台完成转写、摘要与校准。</p>
            </div>
            <button type="button" className="icon-btn" id="sheet-close" aria-label="关闭新建任务面板" onClick={onClose}>
              <Icon name="i-x" />
            </button>
          </header>

          <div className="sheet-body">
            <section className="form-section" aria-labelledby="fs-source">
              <div className="form-section-head">
                <h3 id="fs-source">1 · 来源</h3>
                <div className="source-tabs segmented" role="tablist" aria-label="来源类型">
                  <button
                    type="button"
                    role="tab"
                    id="srctab-urls"
                    aria-selected={sourceTab === "urls"}
                    aria-controls="source-panel-urls"
                    className={cx(sourceTab === "urls" && "is-active")}
                    tabIndex={sourceTab === "urls" ? 0 : -1}
                    onClick={() => setSourceTab("urls")}
                  >视频链接</button>
                  <button
                    type="button"
                    role="tab"
                    id="srctab-local"
                    aria-selected={sourceTab === "local"}
                    aria-controls="source-panel-local"
                    className={cx(sourceTab === "local" && "is-active")}
                    tabIndex={sourceTab === "local" ? 0 : -1}
                    onClick={() => setSourceTab("local")}
                  >本地文件</button>
                </div>
              </div>

              {sourceTab === "urls" && (
                <div id="source-panel-urls" role="tabpanel" aria-labelledby="srctab-urls">
                  <label className="field">
                    <span className="sr-only">视频链接（每行一个，支持批量）</span>
                    <textarea
                      ref={firstFieldRef}
                      id="source-urls"
                      rows={4}
                      placeholder={"粘贴视频链接，每行一个\n例如 https://www.bilibili.com/video/BV1…\n也支持抖音、YouTube 与 yt-dlp 支持的站点"}
                      aria-describedby="source-urls-hint"
                      aria-invalid={showUrlError || invalidUrls.length > 0}
                      className={cx((showUrlError || invalidUrls.length > 0) && "is-invalid")}
                      value={urlText}
                      onChange={(e) => setUrlText(e.target.value)}
                      onBlur={() => setUrlTouched(true)}
                    />
                  </label>
                  <div className="field-foot">
                    <span className="field-hint" id="source-urls-hint">
                      {showUrlError
                        ? "请至少填写一个有效的视频链接（以 http:// 或 https:// 开头）。"
                        : invalidUrls.length > 0
                          ? `有 ${invalidUrls.length} 行不是有效链接，提交时会被忽略。`
                          : "每行一个链接，支持批量提交；同一套设置会应用到本次所有链接。"}
                    </span>
                  </div>
                  {parsed.length > 0 && (
                    <ul className="source-preview" id="source-preview" aria-label="已识别的来源" aria-live="polite">
                      {parsed.slice(0, 20).map((item, i) => (
                        <li key={item.value} className={cx("source-item", !item.valid && "is-invalid")}>
                          <span className="source-index">{i + 1}</span>
                          <span className="source-value">{item.value}</span>
                          {item.valid
                            ? <span className={`platform-chip platform-${item.platform}`}>{item.label}</span>
                            : <span className="source-note">{item.label}</span>}
                        </li>
                      ))}
                      {parsed.length > 20 && (
                        <li className="source-item"><span className="source-value">还有 {parsed.length - 20} 条未显示…</span></li>
                      )}
                    </ul>
                  )}
                </div>
              )}

              {sourceTab === "local" && (
                <div id="source-panel-local" role="tabpanel" aria-labelledby="srctab-local">
                  <label
                    className={cx("dropzone", fileError && "has-error")}
                    id="local-dropzone"
                    htmlFor="media-file"
                    aria-invalid={fileError ? true : undefined}
                    aria-describedby={fileError ? "file-error" : "dropzone-hint"}
                    onDragOver={(e) => { e.preventDefault(); e.currentTarget.classList.add("is-dragover"); }}
                    onDragLeave={(e) => { e.currentTarget.classList.remove("is-dragover"); }}
                    onDrop={(e) => {
                      e.preventDefault();
                      e.currentTarget.classList.remove("is-dragover");
                      const dropped = e.dataTransfer.files && e.dataTransfer.files[0];
                      acceptUpload(dropped || null);
                    }}
                  >
                    <input
                      type="file"
                      id="media-file"
                      accept="video/*,audio/*,.mp4,.m4v,.mkv,.mov,.webm,.avi,.flv,.mp3,.wav,.m4a,.aac,.flac,.ogg"
                      className="sr-only"
                      onChange={(e) => {
                        const picked = e.target.files && e.target.files[0] ? e.target.files[0] : null;
                        const accepted = acceptUpload(picked);
                        if (!accepted) e.target.value = "";
                      }}
                    />
                    <span className="dropzone-icon" aria-hidden="true"><Icon name="i-upload" /></span>
                    <span className="dropzone-title" id="dropzone-title">
                      {file ? <><span className="text-link">{file.name}</span> · {(file.size / (1024 * 1024)).toFixed(1)} MB</> : <>拖拽视频或音频到这里，或<span className="text-link">点击选择文件</span></>}
                    </span>
                    <span className="dropzone-hint" id="dropzone-hint">支持 mp4 / mkv / mov / webm / mp3 / wav / m4a 等常见音视频格式，文件需大于 0 字节；上传后保存在本机数据目录</span>
                  </label>
                  {fileError && (
                    <p className="field-error file-error" id="file-error" role="alert" data-file-error="true">
                      <Icon name="i-alert" className="icon icon-xs" />{fileError}
                    </p>
                  )}
                </div>
              )}
            </section>

            <section className="form-section" aria-labelledby="fs-preset">
              <div className="form-section-head">
                <h3 id="fs-preset">2 · 处理方案</h3>
              </div>
              <div className="preset-grid" role="radiogroup" aria-labelledby="fs-preset">
                {PRESETS.map((item) => (
                  <label key={item.value} className="preset-card">
                    <input
                      type="radio"
                      name="preset"
                      value={item.value}
                      checked={preset === item.value}
                      onChange={() => setPreset(item.value)}
                    />
                    <span className="preset-top">
                      <strong>{item.title}</strong>
                      {item.tag && <span className="tag tag-accent">{item.tag}</span>}
                    </span>
                    <span className="preset-desc">{item.desc}</span>
                  </label>
                ))}
              </div>
            </section>

            <section className="form-section" aria-labelledby="fs-output">
              <div className="form-section-head"><h3 id="fs-output">3 · 输出</h3></div>
              <div className="form-grid two">
                <label className="field">
                  <span>项目名 <em>（可选；批量时自动追加序号）</em></span>
                  <input id="project-name" type="text" placeholder="例如：城市慢行系统调研" maxLength={80} value={projectName} onChange={(e) => setProjectName(e.target.value)} />
                </label>
                <label className="field">
                  <span>输出目录</span>
                  <input id="output-dir" type="text" value={defaults?.data_dir || ""} readOnly />
                </label>
              </div>
              <label className="inline-check">
                <input type="checkbox" id="keep-files" checked={keepFiles} onChange={(e) => setKeepFiles(e.target.checked)} />
                <span>保留中间文件（音频、原始下载）</span>
              </label>
            </section>

            <section className="form-section" aria-labelledby="fs-ai">
              <div className="form-section-head">
                <h3 id="fs-ai">4 · AI 设置</h3>
              </div>
              <div className="ai-default-card">
                <div className="ai-default-icon" aria-hidden="true"><Icon name="i-sparkle" /></div>
                <div className="ai-default-text">
                  <strong>使用全局默认</strong>
                  <span>
                    {defaultModelLabel}
                    {defaults?.llm_max_chars ? ` · 单次输入上限 ${Number(defaults.llm_max_chars).toLocaleString("en-US")} 字符` : " · 单次输入上限自动"}
                  </span>
                </div>
                <label className="inline-check compact">
                  <input type="checkbox" id="ai-custom-toggle" checked={overrideAi} onChange={(e) => setOverrideAi(e.target.checked)} />
                  <span>本次覆盖</span>
                </label>
              </div>
              {overrideAi && (
                <div className="ai-custom-fields" id="ai-custom-fields">
                  {catalogError && <p className="field-hint" style={{ color: "var(--color-danger-fg)" }}>模型目录加载失败：{catalogError}</p>}
                  {!catalog && !catalogError && <p className="field-hint">正在读取模型目录…</p>}
                  {catalog && (
                    <>
                      <div className="form-grid two">
                        <label className="field">
                          <span>摘要模型</span>
                          <select id="task-model" value={modelRef} onChange={(e) => setModelRef(e.target.value)}>
                            {overrideModels.map((m) => <option key={m.ref} value={m.ref}>{m.label}</option>)}
                          </select>
                        </label>
                        <label className="field">
                          <span>单次输入上限</span>
                          <div className="input-unit">
                            <input type="number" id="task-context" min={0} step={500} value={maxChars} onChange={(e) => setMaxChars(e.target.value)} aria-label="单次输入上限（字符）" />
                            <span>字符</span>
                          </div>
                        </label>
                      </div>
                      <div className="field-row">
                        <span className="field-label" id="task-reasoning-label">推理等级</span>
                        <div className="segmented" role="group" aria-labelledby="task-reasoning-label">
                          {reasoningLevels.map((level) => (
                            <button
                              key={level}
                              type="button"
                              className={cx(reasoning === level && "is-active")}
                              aria-pressed={reasoning === level}
                              onClick={() => setReasoning(level)}
                            >
                              {REASONING_LABELS[level] || level}
                            </button>
                          ))}
                        </div>
                        <span className="field-hint">等级越高越细致，耗时与费用也越高。可选等级由模型目录声明。</span>
                      </div>
                    </>
                  )}
                </div>
              )}
            </section>

            <details className="form-accordion" open={advancedOpen} onToggle={(e) => setAdvancedOpen((e.target as HTMLDetailsElement).open)}>
              <summary>
                <span><strong>高级选项</strong><small>转写模型、采集策略、OCR 后端与语言</small></span>
                <Icon name="i-chevron-down" className="icon icon-sm accordion-chevron" />
              </summary>
              <div className="form-accordion-body">
                <div className="form-grid two">
                  <label className="field">
                    <span>转写模型</span>
                    <select id="adv-transcribe-model" value={whisperModel} onChange={(e) => setWhisperModel(e.target.value)}>
                      {(options?.whisper_models || []).map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </label>
                  <label className="field">
                    <span>采集策略</span>
                    <select id="adv-acquisition" value={acquisitionMode} onChange={(e) => setAcquisitionMode(e.target.value)}>
                      {(options?.acquisition_modes || ["auto"]).map((m) => <option key={m} value={m}>{m === "auto" ? "自动（智能选择）" : m}</option>)}
                    </select>
                  </label>
                  <label className="field">
                    <span>转写后端</span>
                    <select id="adv-transcription-backend" value={transcriptionBackend} onChange={(e) => setTranscriptionBackend(e.target.value)}>
                      {(options?.transcription_backends || ["auto"]).map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </label>
                  <label className="field">
                    <span>OCR 后端</span>
                    <select id="adv-ocr-backend" value={visionBackend} onChange={(e) => setVisionBackend(e.target.value)}>
                      {(options?.vision_backends || ["auto"]).map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </label>
                  <label className="field">
                    <span>识别语言</span>
                    <input id="adv-language" type="text" value={language} maxLength={16} onChange={(e) => setLanguage(e.target.value)} />
                  </label>
                </div>
              </div>
            </details>

            {formError && (
              <div className="callout callout-danger" role="alert">
                <Icon name="i-alert" />
                <div><strong>无法提交任务</strong><p>{formError}</p></div>
              </div>
            )}
          </div>

          <footer className="sheet-foot">
            <p className="sheet-foot-hint">
              <Icon name="i-shield" className="icon icon-xs" />
              任务在本机后台运行，可随时离开本页；进度会自动保存。
            </p>
            <div className="sheet-foot-actions">
              <button type="button" className="btn btn-ghost" id="sheet-cancel" onClick={onClose}>取消</button>
              <button type="submit" className="btn btn-primary" id="sheet-submit" disabled={submitting || (sourceTab === "urls" ? validUrls.length === 0 : !file)}>
                {submitting ? <Spinner className="icon icon-sm" /> : <Icon name="i-plus" className="icon icon-sm" />}
                <span id="submit-count-label">{sourceTab === "urls" && validUrls.length > 0 ? `提交 ${validUrls.length} 个任务` : "提交任务"}</span>
              </button>
            </div>
          </footer>
        </form>
      </aside>
    </>
  );
}
