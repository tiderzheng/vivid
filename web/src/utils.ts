import type { DegradationInfo, Job, JobStatus } from "./types";

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

export const STATUS_LABEL: Record<JobStatus, string> = {
  queued: "排队中",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export const PLATFORM_LABEL: Record<string, { chip: string; full: string }> = {
  bilibili: { chip: "B站", full: "Bilibili" },
  douyin: { chip: "抖音", full: "抖音" },
  youtube: { chip: "YouTube", full: "YouTube" },
  local: { chip: "本地", full: "本地文件" },
  generic: { chip: "通用", full: "通用链接" },
};

export const STAGE_LABEL: Record<string, string> = {
  queued: "排队",
  prepare: "准备",
  preparing: "准备",
  detect_platform: "识别平台",
  subtitle: "字幕",
  download: "下载",
  source_ready: "来源就绪",
  media_ready: "媒体就绪",
  transcription: "转写",
  transcription_completed: "转写完成",
  ocr: "字幕识别",
  ocr_fallback: "字幕识别回退",
  ocr_failed: "字幕识别失败",
  acquire_completed: "文本获取完成",
  title: "生成标题",
  summarize: "摘要",
  summary_provider: "摘要模型",
  summary_provider_completed: "摘要模型完成",
  summarize_completed: "摘要完成",
  calibrate: "校准",
  calibration_cn_provider: "中文校准",
  calibration_cn_completed: "中文校准完成",
  calibration_en_provider: "英文校准",
  calibration_en_completed: "英文校准完成",
  calibration_provider_completed: "校准模型完成",
  calibrate_completed: "校准完成",
  calibration_failed: "校准失败",
  render: "排版",
  artifacts: "输出工件",
  completed: "完成",
  failed: "失败",
  cancelled: "已取消",
  processing: "处理中",
};

export function stageLabel(stage: string | null | undefined): string {
  if (!stage) return "—";
  return STAGE_LABEL[stage] || stage;
}

export function fmtClockFromMs(ms: number | null | undefined): string {
  const total = Math.max(0, Math.floor(Number(ms || 0) / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function fmtDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return "—";
  const value = Number(seconds);
  if (value < 60) return `${value.toFixed(value < 10 ? 1 : 0)} 秒`;
  const m = Math.floor(value / 60);
  const s = Math.round(value % 60);
  return `${m} 分 ${s} 秒`;
}

function parseDate(value: string | null | undefined): Date | null {
  if (!value) return null;
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function fmtDateTime(value: string | null | undefined): string {
  const d = parseDate(value);
  if (!d) return "—";
  const pad = (n: number) => String(n).padStart(2, "0");
  const today = new Date();
  const sameDay = d.getFullYear() === today.getFullYear() && d.getMonth() === today.getMonth() && d.getDate() === today.getDate();
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (sameDay) return `今天 ${hm}`;
  return `${d.getMonth() + 1}/${d.getDate()} ${hm}`;
}

export function fmtFullDateTime(value: string | null | undefined): string {
  const d = parseDate(value);
  if (!d) return "—";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function fmtTimeShort(value: string | null | undefined): string {
  const d = parseDate(value);
  if (!d) return "—";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "—";
  const n = Number(bytes);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function fmtNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString("en-US");
}

export function jobTitle(job: Job): string {
  return job.title || job.project_name || job.result?.source?.title || job.source || job.job_id;
}

export function jobPlatform(job: Job): string {
  return job.platform || job.result?.source?.platform || (job.request?.forced_platform as string) || "generic";
}

export function jobIsDegraded(job: Job): boolean {
  if (job.status !== "completed") return false;
  const summary = job.result?.summary;
  if (!summary) return false;
  const d = summary.degradation;
  if (d && typeof d.degraded === "boolean") return d.degraded;
  return String(summary.provider || "").trim() === "rule-based fallback";
}

export function degradationOf(payload: { degradation?: DegradationInfo; provider?: string } | null | undefined): DegradationInfo | null {
  if (!payload) return null;
  if (payload.degradation) return payload.degradation;
  const fallback = String(payload.provider || "").trim() === "rule-based fallback";
  return {
    degraded: fallback,
    provider_fallback: fallback,
    strategy: fallback ? "rule_based_fallback" : "unknown",
    truncated: null,
    coverage: { complete: null },
    reasons: [{ code: "legacy_payload", message: "结果早于结构化降级元数据；截断状态未知" }],
    legacy: true,
  };
}

export function degradationSummary(d: DegradationInfo): string {
  const parts: string[] = [];
  const cov = d.coverage || {};
  if (cov.chunks_total !== null && cov.chunks_total !== undefined && cov.chunks_used !== null && cov.chunks_used !== undefined) {
    parts.push(`已处理 ${cov.chunks_used} / ${cov.chunks_total} 个内容块`);
  }
  if (cov.complete === false) parts.push("仅覆盖部分内容");
  if (d.provider_fallback) parts.push("模型不可用，使用本地规则回退生成");
  if (d.truncated === true) parts.push("输入被截断");
  if (!parts.length) parts.push("降级生成");
  return parts.join("，");
}

export function errorText(job: Job): string {
  if (job.error) return job.error;
  if (job.error_summary?.headline) return job.error_summary.headline;
  return job.message || "任务处理失败";
}

export function clampText(text: string, max: number): string {
  if (text.length <= max) return text;
  return `${text.slice(0, max)}…`;
}

export function safeErrorCode(value: unknown): string {
  return typeof value === "string" ? value : "";
}
