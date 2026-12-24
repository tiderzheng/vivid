// Shared API shapes (kept structurally typed; backend payloads are validated at runtime).

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface JobEvent {
  timestamp: string;
  stage: string;
  message: string;
  data?: Record<string, unknown> | null;
}

export interface DegradationInfo {
  degraded?: boolean;
  provider_fallback?: boolean;
  strategy?: string;
  truncated?: boolean | null;
  coverage?: {
    complete?: boolean | null;
    chunks_total?: number | null;
    chunks_used?: number | null;
    input_chars?: number | null;
    covered_chars?: number | null;
  };
  reasons?: Array<{ code?: string; message?: string; informational?: boolean }>;
  legacy?: boolean;
}

export interface SummaryPayload {
  title?: string;
  overview?: string;
  core_points?: string[];
  controversies?: string[];
  action_suggestions?: string[];
  playful_comment?: string;
  one_line?: string;
  detailed?: string;
  key_points?: string[];
  provider?: string;
  degradation?: DegradationInfo;
}

export interface CalibrationPayload {
  cn_text?: string;
  en_text?: string;
  provider?: string;
  degradation?: DegradationInfo;
}

export interface TranscriptSegment {
  index: number;
  start_ms: number;
  end_ms: number;
  text: string;
  source?: string;
  chunk_index?: number | null;
  confidence?: number | null;
}

export interface TranscriptTimeline {
  unit?: string;
  status?: string;
  source?: string;
  segment_count?: number;
  covered_ms?: number | null;
  media_duration_ms?: number | null;
  reason?: string | null;
  legacy?: boolean;
}

export interface TranscriptPayload {
  schema_version?: number;
  text?: string;
  acquisition_method?: string;
  media_path?: string | null;
  audio_path?: string | null;
  timeline?: TranscriptTimeline;
  segments?: TranscriptSegment[];
}

export interface JobResult {
  source?: { raw_source?: string; platform?: string; title?: string };
  transcript?: TranscriptPayload;
  summary?: SummaryPayload | null;
  calibration?: CalibrationPayload | null;
  artifacts?: Record<string, string | null>;
  files?: Record<string, string | null>;
  rendered?: string;
  diagnostics?: Array<Record<string, unknown>>;
  failure_chain?: Array<Record<string, unknown>>;
  error_summary?: { has_issues?: boolean; headline?: string; items?: string[] };
  [key: string]: unknown;
}

export interface Job {
  job_id: string;
  status: JobStatus;
  stage: string;
  progress: number;
  message: string;
  created_at: string;
  updated_at: string;
  source: string;
  request: Record<string, unknown>;
  project_name?: string | null;
  platform?: string | null;
  title?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  duration_seconds?: number | null;
  error?: string | null;
  result?: JobResult | null;
  events?: JobEvent[] | null;
  workdir?: string | null;
  data_paths?: string[];
  queue_position?: number | null;
  can_cancel?: boolean;
  can_retry?: boolean;
  can_continue?: boolean;
  available_resume_stages?: string[];
  suggested_resume_stage?: string | null;
  failure_chain?: Array<Record<string, unknown>>;
  error_summary?: { has_issues?: boolean; headline?: string; items?: string[] };
  error_code?: string | null;
}

export interface Pagination {
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  has_prev: boolean;
  has_next: boolean;
  query: string;
}

export interface JobStats {
  queued: number;
  running: number;
  completed: number;
  failed: number;
  cancelled: number;
  attention?: number;
}

export interface JobListResponse {
  ok: boolean;
  jobs: Job[];
  stats: JobStats;
  pagination: Pagination;
  filter?: string;
  sort?: string;
}

export interface ProviderItem {
  id: string;
  name: string;
  base_url: string;
  model: string;
  enabled: boolean;
  source?: string;
  has_api_key?: boolean;
}

export interface BootstrapDefaults {
  data_dir: string;
  output_format: string;
  whisper_model: string;
  language: string;
  acquisition_mode: string;
  transcription_backend: string;
  transcription_preset_id?: string | null;
  vision_backend: string;
  vision_api_config_id?: string | null;
  vision_prompt_id?: string | null;
  vision_api_base?: string | null;
  vision_api_path?: string | null;
  vision_model?: string | null;
  transcribe_timeout: number;
  ocr_timeout: number;
  vision_timeout: number;
  vision_prompt?: string;
  vision_system_prompt?: string;
  vision_sample_ms: number;
  vision_min_duration_ms: number;
  summary_provider_id?: string;
  summary_provider_name?: string;
  summary_api_base?: string;
  summary_model?: string;
  keep_files: boolean;
  llm_max_chars: number;
  [key: string]: unknown;
}

export interface BootstrapOptions {
  whisper_models: string[];
  whisper_model_info: Record<string, { size?: string; speed?: string; accuracy?: string; best_for?: string }>;
  platforms: string[];
  output_formats: string[];
  acquisition_modes: string[];
  transcription_backends: string[];
  vision_backends: string[];
  vision_api_configs: { items: Array<{ id: string; name: string; [k: string]: unknown }> };
  vision_prompts: Array<{ id: string; name: string; content?: string }>;
  transcription_presets: { items: Array<{ id: string; name: string; model?: string; [k: string]: unknown }> };
  summary_providers: { selected_id?: string | null; items: ProviderItem[] };
  model_reasoning_levels: string[];
  models_summary?: unknown;
  [key: string]: unknown;
}

export interface BootstrapResponse {
  ok: boolean;
  defaults: BootstrapDefaults;
  options: BootstrapOptions;
  stats: JobStats;
  models_summary?: { selected?: Record<string, string | null> | null; validation_ok?: boolean };
}

export interface ArtifactItem {
  name: string;
  kind: "file" | "dir";
  path: string;
  relative_path: string;
  media_type: string | null;
  exists: boolean;
  bytes: number | null;
  text: boolean;
}

// ---------------------------------------------------------------- model catalog (vivid-model-config/2)

export type ModelRole = "summary" | "calibration" | "vision";

export interface ValidationIssue {
  code: string;
  severity: "error" | "warning" | "info" | string;
  path?: string;
  message: string;
  hint?: string | null;
}

export interface ValidationResult {
  ok: boolean;
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
}

export interface ReasoningLevelView {
  wire?: Record<string, unknown>;
  budget_tokens?: number | null;
  description?: string | null;
}

export interface ReasoningView {
  default?: string;
  available_levels?: string[];
  levels?: Record<string, ReasoningLevelView>;
}

export interface CatalogModel {
  id: string;
  name?: string;
  model_ref?: string;
  enabled?: boolean;
  profile?: string;
  defaulted_fields?: string[];
  context_window?: number | null;
  max_output_tokens?: number | null;
  input_modalities?: string[] | null;
  reasoning?: ReasoningView | null;
  compat?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface CredentialStatus {
  configured?: boolean;
  source?: string | null;
  env_name?: string | null;
  dsh_ref?: string | null;
  secret_store_entry?: boolean;
  error?: string | null;
}

export interface CatalogProvider {
  id: string;
  name?: string;
  enabled?: boolean;
  api?: string;
  base_url?: string;
  api_path?: string | null;
  api_key_env?: string | null;
  credential_sources?: string[];
  dsh_ref?: string | null;
  headers?: Record<string, string> | null;
  compat?: Record<string, unknown> | null;
  models?: CatalogModel[];
  credential?: CredentialStatus;
  [key: string]: unknown;
}

export interface SelectionView {
  model: string;
  model_ref?: string;
  reasoning?: string;
  fallbacks?: Array<{ model: string; reasoning?: string }>;
  provider_id?: string;
  model_id?: string;
}

export interface BudgetView {
  mode?: string;
  role?: string;
  model_ref?: string;
  protocol?: string;
  reasoning_level?: string;
  context_window?: number | null;
  visible_output_tokens?: number | null;
  thinking_budget_tokens?: number | null;
  request_max_tokens?: number | null;
  safety_margin_tokens?: number | null;
  prompt_overhead_tokens?: number | null;
  image_tokens?: number | null;
  input_token_budget?: number | null;
  llm_max_chars_setting?: number | null;
  effective_char_budget?: number | null;
  map_note_cap_chars?: number | null;
  request_timeout_seconds?: number | null;
  [key: string]: unknown;
}

export interface ResolvedRoleView {
  role: string;
  resolved: boolean;
  mode?: string;
  selection_source?: string;
  model_ref?: string | null;
  reasoning_level?: string;
  reasoning?: { level?: string; wire?: Record<string, unknown>; thinking_budget_tokens?: number | null };
  protocol?: string;
  api?: string;
  provider_id?: string;
  model_id?: string;
  selection_errors?: Array<Record<string, unknown> | string>;
  warnings?: Array<Record<string, unknown> | string>;
  fallbacks?: unknown[];
  candidate?: {
    model_ref?: string;
    provider_name?: string;
    model_name?: string;
    api?: string;
    base_url?: string;
    api_path?: string | null;
    credential?: CredentialStatus;
    capabilities?: Record<string, unknown>;
    reasoning?: ReasoningView;
    compat?: Record<string, unknown>;
    [key: string]: unknown;
  } | null;
  credential?: CredentialStatus | null;
  budget?: BudgetView | null;
  capabilities?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface CatalogView {
  ok: boolean;
  schema?: string;
  path?: string;
  exists?: boolean;
  mode?: "catalog" | "legacy" | "error" | string;
  revision?: number;
  defaults?: Record<string, unknown>;
  providers: CatalogProvider[];
  selected?: Record<string, SelectionView | null>;
  resolved?: Record<string, ResolvedRoleView>;
  validation?: ValidationResult;
  legacy_summary_preview?: unknown;
  legacy_vision_preview?: unknown;
  [key: string]: unknown;
}

export interface ApiModelError {
  ok: false;
  error: {
    code: string;
    message: string;
    details?: {
      issues?: ValidationIssue[];
      [key: string]: unknown;
    } & Record<string, unknown>;
  };
}
