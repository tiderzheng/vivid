import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiDelete, apiGet, apiPost, apiPostForm, downloadPost } from "../api";
import type {
  ArtifactItem,
  CalibrationPayload,
  Job,
  JobEvent,
  JobListResponse,
  JobStats,
  SummaryPayload,
  TranscriptPayload,
  TranscriptSegment,
} from "../types";
import {
  CopyButton,
  EmptyState,
  Icon,
  LoadingBlock,
  PlatformChip,
  StatusPill,
  Spinner,
  useToast,
} from "../components/ui";
import {
  cx,
  degradationOf,
  degradationSummary,
  errorText,
  fmtBytes,
  fmtClockFromMs,
  fmtDateTime,
  fmtDuration,
  fmtFullDateTime,
  fmtNumber,
  fmtTimeShort,
  jobIsDegraded,
  jobPlatform,
  jobTitle,
  stageLabel,
} from "../utils";

const FILTERS: Array<{ key: string; label: string }> = [
  { key: "all", label: "全部" },
  { key: "active", label: "进行中" },
  { key: "done", label: "已完成" },
  { key: "attention", label: "需处理" },
];

const TABS = [
  { key: "overview", label: "概览" },
  { key: "transcript", label: "逐字稿" },
  { key: "calibration", label: "校准" },
  { key: "artifacts", label: "工件" },
  { key: "events", label: "运行日志" },
] as const;

type TabKey = (typeof TABS)[number]["key"];

function normalizeTab(value: string | null | undefined): TabKey {
  return (TABS.some((t) => t.key === value) ? value : "overview") as TabKey;
}

// --------------------------------------------------------------------------- list
interface ListQuery {
  search: string;
  filter: string;
  sort: string;
  page: number;
  pageSize: number;
}

function useJobList(query: ListQuery) {
  const [state, setState] = useState<{
    items: Job[];
    stats: JobStats;
    pagination: JobListResponse["pagination"] | null;
    loading: boolean;
    error: string | null;
  }>({ items: [], stats: { queued: 0, running: 0, completed: 0, failed: 0, cancelled: 0, attention: 0 }, pagination: null, loading: true, error: null });
  const requestSeq = useRef(0);

  const load = useCallback(async () => {
    const seq = ++requestSeq.current;
    const params = new URLSearchParams({
      q: query.search,
      filter: query.filter,
      sort: query.sort,
      page: String(query.page),
      page_size: String(query.pageSize),
    });
    try {
      const data = await apiGet<JobListResponse>(`/api/ui/jobs?${params.toString()}`);
      if (seq !== requestSeq.current) return;
      setState({
        items: data.jobs,
        stats: data.stats,
        pagination: data.pagination,
        loading: false,
        error: null,
      });
    } catch (err) {
      if (seq !== requestSeq.current) return;
      const message = err instanceof ApiError ? err.message : "任务列表加载失败";
      setState((prev) => ({ ...prev, loading: false, error: message }));
    }
  }, [query.search, query.filter, query.sort, query.page, query.pageSize]);

  useEffect(() => {
    setState((prev) => ({ ...prev, loading: true }));
    void load();
  }, [load]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void load();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [load]);

  return { ...state, reload: load };
}

function TaskCard({
  job,
  selected,
  checked,
  onSelect,
  onToggleCheck,
}: {
  job: Job;
  selected: boolean;
  checked: boolean;
  onSelect: () => void;
  onToggleCheck: (next: boolean) => void;
}) {
  const platform = jobPlatform(job);
  const degraded = jobIsDegraded(job);
  const title = jobTitle(job);
  const summary = job.result?.summary;
  const runModel = String(job.request?.summary_model_ref || job.request?.summary_model || summary?.provider || "");
  const metaParts: string[] = [];
  if (job.duration_seconds !== null && job.duration_seconds !== undefined) metaParts.push(`用时 ${fmtDuration(job.duration_seconds)}`);
  if (job.status === "completed" && summary) {
    const points = summary.core_points || summary.key_points || [];
    metaParts.push(`${points.length} 个核心观点`);
    if (summary.provider) metaParts.push(summary.provider);
  } else if (job.status === "failed") {
    metaParts.push(`失败于「${stageLabel(job.error ? "failed" : job.stage)}」`);
  } else if (job.status === "running") {
    metaParts.push(`阶段：${stageLabel(job.stage)}`);
  } else if (job.status === "queued") {
    metaParts.push(job.queue_position ? `队列第 ${job.queue_position} 位` : "等待执行");
  }
  if (runModel && job.status !== "completed") metaParts.push(runModel);

  let extra: React.ReactNode = null;
  if (job.status === "running") {
    const pct = Math.max(0, Math.min(100, Number(job.progress) || 0));
    extra = (
      <>
        <span className="progress-track is-info" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label={`任务进度 ${pct}%`}>
          <span style={{ width: `${pct}%` }} />
        </span>
        <span className="task-stage"><Spinner className="icon icon-xs" />{job.message || `${stageLabel(job.stage)} · ${pct}%`}</span>
      </>
    );
  } else if (job.status === "queued") {
    extra = <span className="task-stage"><Icon name="i-clock" className="icon icon-xs" />{job.message || "排队中"}</span>;
  } else if (job.status === "failed") {
    extra = <span className="task-stage task-stage-error"><Icon name="i-alert" className="icon icon-xs" />{errorText(job)}</span>;
  } else if (degraded) {
    const d = degradationOf(summary);
    extra = <span className="task-stage task-stage-warn"><Icon name="i-alert" className="icon icon-xs" />摘要降级：{d ? degradationSummary(d) : "部分内容"}</span>;
  } else if (job.status === "cancelled") {
    extra = <span className="task-stage">已取消 · 无结果</span>;
  }

  return (
    <div className={cx("task-row", selected && "is-selected")} role="listitem">
      <label className="task-select" title={`选择任务：${title}`}>
        <input
          type="checkbox"
          checked={checked}
          aria-label={`选择任务：${title}`}
          onChange={(e) => onToggleCheck(e.target.checked)}
        />
      </label>
      <button
        type="button"
        className={cx("task-card", selected && "is-selected")}
        data-job-id={job.job_id}
        aria-current={selected ? "true" : undefined}
        onClick={onSelect}
      >
        <span className="task-card-top">
          <PlatformChip platform={platform} />
          <span className="task-time">{fmtDateTime(job.created_at)}</span>
          <StatusPill job={job} />
        </span>
        <span className="task-title">{title}</span>
        <span className="task-meta">{metaParts.join(" · ") || job.source}</span>
        {extra}
      </button>
    </div>
  );
}

interface TasksViewProps {
  selectedJobId: string | null;
  tab: string;
  onSelectJob: (jobId: string | null, tab?: string, keepList?: boolean) => void;
  onTabChange: (tab: string) => void;
  onBackToList: () => void;
  onOpenNewTask: () => void;
  searchInput: string;
  onSearchInput: (value: string) => void;
  searchRef?: React.RefObject<HTMLInputElement>;
}

export function TasksView({ selectedJobId, tab, onSelectJob, onTabChange, onBackToList, onOpenNewTask, searchInput, onSearchInput }: TasksViewProps) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState("created");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [exporting, setExporting] = useState(false);
  const toast = useToast();

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSearch(searchInput.trim());
      setPage(1);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  // Avoid a stale page after the list shrinks (e.g. a filtered job changed status).
  const query = useMemo<ListQuery>(() => ({ search, filter, sort, page, pageSize }), [search, filter, sort, page, pageSize]);
  const list = useJobList(query);

  useEffect(() => {
    if (!list.pagination) return;
    if (page > list.pagination.total_pages) setPage(list.pagination.total_pages);
  }, [list.pagination, page]);

  // First load without a deep-linked job: select the first visible task.
  const autoSelectedRef = useRef(false);
  useEffect(() => {
    if (autoSelectedRef.current || selectedJobId || list.loading || !list.pagination) return;
    if (list.items.length > 0) {
      autoSelectedRef.current = true;
      onSelectJob(list.items[0].job_id, "overview", true);
    }
  }, [list.loading, list.items, list.pagination, selectedJobId, onSelectJob]);

  const toggleCheck = (jobId: string, next: boolean) => {
    setSelectedIds((prev) => {
      const copy = new Set(prev);
      if (next) copy.add(jobId);
      else copy.delete(jobId);
      return copy;
    });
  };

  const allPageSelected = list.items.length > 0 && list.items.every((j) => selectedIds.has(j.job_id));
  const toggleAllPage = (next: boolean) => {
    setSelectedIds((prev) => {
      const copy = new Set(prev);
      for (const job of list.items) {
        if (next) copy.add(job.job_id);
        else copy.delete(job.job_id);
      }
      return copy;
    });
  };

  const exportSelected = async () => {
    const ids = Array.from(selectedIds);
    if (!ids.length) return;
    setExporting(true);
    try {
      await downloadPost("/api/jobs/export", { job_ids: ids }, "vivid-jobs-export.zip");
      toast.push(`已导出 ${ids.length} 个任务（ZIP 下载已开始）`);
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "导出失败", "error");
    } finally {
      setExporting(false);
    }
  };

  const stats = list.stats || { queued: 0, running: 0, completed: 0, failed: 0, cancelled: 0, attention: 0 };
  const activeCount = (stats.queued || 0) + (stats.running || 0);
  const totalAll = (stats.queued || 0) + (stats.running || 0) + (stats.completed || 0) + (stats.failed || 0) + (stats.cancelled || 0);
  const countFor = (key: string): number => {
    if (key === "all") return search || filter !== "all" ? (list.pagination?.total ?? 0) : totalAll;
    if (key === "active") return stats.queued + stats.running;
    if (key === "done") return stats.completed;
    if (key === "attention") return stats.attention ?? 0;
    return 0;
  };
  const pagination = list.pagination;
  const activeFilter = FILTERS.find((f) => f.key === filter) || FILTERS[0];
  const activeCountLabel = activeFilter.key === "all" ? countFor("all") : countFor(activeFilter.key);

  return (
    <section id="view-tasks" className="view" aria-labelledby="tasks-heading">
      <div className="view-head">
        <div>
          <h1 id="tasks-heading">任务</h1>
          <p className="view-sub">把长视频变成可读、可检索、可追溯的笔记。</p>
        </div>
        <div className="live-hint" aria-live="off">
          <span className={cx("pulse-dot", activeCount === 0 && "dot-idle")} aria-hidden="true" />
          <span>{activeCount > 0 ? `后台任务运行中 · ${activeCount} 个进行中` : "没有正在运行的任务"}</span>
        </div>
      </div>

      <div className="filter-row" role="group" aria-label="按状态筛选任务">
        {FILTERS.map((f) => {
          const active = filter === f.key;
          return (
            <button
              key={f.key}
              type="button"
              className={cx("filter-chip", active && "is-active")}
              data-filter={f.key}
              aria-pressed={active}
              onClick={() => {
                setFilter(f.key);
                setPage(1);
                setSelectedIds(new Set());
              }}
            >
              {f.label} <span className="filter-count">{countFor(f.key)}</span>
            </button>
          );
        })}
        <span className="filter-spacer" />
        <label className="sort-control" htmlFor="task-sort">
          <span>排序</span>
          <select id="task-sort" value={sort} onChange={(e) => { setSort(e.target.value); setPage(1); }}>
            <option value="created">最近创建</option>
            <option value="updated">最近更新</option>
          </select>
        </label>
      </div>

      <div className="workspace-grid">
        <section className="task-column" aria-label="任务列表">
          <div className="list-toolbar">
            <span id="list-summary" className="list-summary" aria-live="polite">
              {list.loading && !pagination ? "正在加载任务…" : search ? `找到 ${pagination?.total ?? 0} 个任务` : `共 ${pagination?.total ?? 0} 个任务`}
            </span>
            <label className="inline-check compact list-select-all">
              <input
                type="checkbox"
                checked={allPageSelected}
                disabled={list.items.length === 0}
                onChange={(e) => toggleAllPage(e.target.checked)}
              />
              <span>全选本页</span>
            </label>
          </div>

          {selectedIds.size > 0 && (
            <div className="batch-bar" role="region" aria-label="批量操作">
              <span>已选 {selectedIds.size} 项</span>
              <div className="batch-actions">
                <button type="button" className="btn btn-sm btn-secondary" onClick={() => void exportSelected()} disabled={exporting}>
                  {exporting ? <Spinner className="icon icon-sm" /> : <Icon name="i-download" className="icon icon-sm" />}
                  导出所选（ZIP）
                </button>
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => setSelectedIds(new Set())}>清空选择</button>
              </div>
            </div>
          )}

          {list.error && (
            <div className="callout callout-danger" role="alert">
              <Icon name="i-alert" />
              <div>
                <strong>任务列表加载失败</strong>
                <p>{list.error}</p>
              </div>
              <div className="callout-actions">
                <button type="button" className="btn btn-sm btn-secondary" onClick={() => void list.reload()}>重试</button>
              </div>
            </div>
          )}

          <div id="task-list" className="task-list" role="list">
            {list.loading && !pagination && (
              <>
                <div className="card skeleton-card" aria-hidden="true"><span className="skeleton-line short" /><span className="skeleton-line mid" /></div>
                <div className="card skeleton-card" aria-hidden="true"><span className="skeleton-line short" /><span className="skeleton-line mid" /></div>
              </>
            )}
            {!list.loading && pagination && list.items.length === 0 && (
              <div className="empty-state" role="listitem">
                <div className="empty-icon"><Icon name="i-search" /></div>
                <h3>{search || filter !== "all" ? "没有匹配的任务" : "还没有任务"}</h3>
                <p>{search || filter !== "all" ? "试试其他关键词，或清空筛选条件后再看看。" : "粘贴一个视频链接或选择本地文件，Vivid 会在后台完成转写、摘要与校准。"}</p>
                <div className="empty-actions">
                  {search || filter !== "all" ? (
                    <button type="button" className="btn btn-secondary btn-sm" onClick={() => { onSearchInput(""); setSearch(""); setFilter("all"); setPage(1); }}>清空筛选与搜索</button>
                  ) : (
                    <button type="button" className="btn btn-primary btn-sm" onClick={onOpenNewTask}><Icon name="i-plus" className="icon icon-sm" />新建任务</button>
                  )}
                </div>
              </div>
            )}
            {list.items.map((job) => (
              <TaskCard
                key={job.job_id}
                job={job}
                selected={job.job_id === selectedJobId}
                checked={selectedIds.has(job.job_id)}
                onSelect={() => onSelectJob(job.job_id, "overview")}
                onToggleCheck={(next) => toggleCheck(job.job_id, next)}
              />
            ))}
          </div>

          {pagination && pagination.total > 0 && (
            <div className="pagination-row">
              <span className="list-summary">第 {pagination.page} / {pagination.total_pages} 页 · 共 {pagination.total} 个任务</span>
              <div className="pagination-actions">
                <label className="page-size">
                  <span className="sr-only">每页条数</span>
                  <select
                    aria-label="每页条数"
                    value={pageSize}
                    onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1); }}
                  >
                    <option value={10}>每页 10 条</option>
                    <option value={20}>每页 20 条</option>
                    <option value={50}>每页 50 条</option>
                    <option value={100}>每页 100 条</option>
                  </select>
                </label>
                <button type="button" className="btn btn-sm btn-secondary" disabled={!pagination.has_prev} onClick={() => setPage((p) => Math.max(1, p - 1))}>上一页</button>
                <button type="button" className="btn btn-sm btn-secondary" disabled={!pagination.has_next} onClick={() => setPage((p) => p + 1)}>下一页</button>
              </div>
            </div>
          )}
        </section>

        <section className="detail-column" id="detail-column" aria-label="任务详情">
          <div id="detail-pane" className="detail-pane">
            {selectedJobId ? (
              <JobDetail
                key={selectedJobId}
                jobId={selectedJobId}
                tab={normalizeTab(tab)}
                onTab={onTabChange}
                onJobChanged={() => void list.reload()}
                onSelectJob={onSelectJob}
                onBackToList={onBackToList}
                onOpenNewTask={onOpenNewTask}
                onFilterReset={() => { onSearchInput(""); setSearch(""); setFilter("all"); setPage(1); }}
                activeCountLabel={activeCountLabel}
              />
            ) : (
              <EmptyState icon="i-tasks" title={list.loading ? "正在加载任务…" : "选择一个任务查看详情"}>
                {list.loading ? "正在读取本机任务历史。" : "左侧列表中的任务会在这里展开摘要、逐字稿、校准稿、工件与运行日志。"}
              </EmptyState>
            )}
          </div>
        </section>
      </div>
    </section>
  );
}

// --------------------------------------------------------------------------- detail
interface JobDetailProps {
  jobId: string;
  tab: TabKey;
  onTab: (tab: string) => void;
  onJobChanged: () => void;
  onSelectJob: (jobId: string | null, tab?: string, keepList?: boolean) => void;
  onBackToList: () => void;
  onOpenNewTask: () => void;
  onFilterReset: () => void;
  activeCountLabel: number;
}

function JobDetail({ jobId, tab, onTab, onJobChanged, onSelectJob, onBackToList, onOpenNewTask, onFilterReset }: JobDetailProps) {
  const [job, setJob] = useState<Job | null>(null);
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [resumeStage, setResumeStage] = useState<string>("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleteFiles, setDeleteFiles] = useState(false);
  const toast = useToast();
  const jobRef = useRef<Job | null>(null);
  jobRef.current = job;
  const titleRef = useRef<HTMLHeadingElement>(null);

  const applyJob = useCallback((next: Job) => {
    setJob(next);
    if (next.status === "failed" || next.status === "completed" || next.status === "cancelled") {
      const stages = next.available_resume_stages || [];
      setResumeStage((prev) => (prev && stages.includes(prev) ? prev : next.suggested_resume_stage || stages[0] || ""));
    }
  }, []);

  const fetchJob = useCallback(async () => {
    try {
      const data = await apiGet<{ ok: boolean; job: Job }>(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (data && data.job) applyJob(data.job);
      setNotFound(false);
      setLoadError(null);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        setNotFound(true);
        setJob(null);
      } else {
        setLoadError(err instanceof ApiError ? err.message : "任务详情加载失败");
      }
    } finally {
      setLoading(false);
    }
  }, [jobId, applyJob]);

  useEffect(() => {
    setLoading(true);
    setJob(null);
    setNotFound(false);
    setLoadError(null);
    void fetchJob();
  }, [fetchJob]);

  // SSE progress channel (server closes the stream once the job is terminal).
  const status = job?.status;
  useEffect(() => {
    if (notFound || loading) return;
    if (status && (status === "completed" || status === "failed" || status === "cancelled")) return;
    if (typeof EventSource === "undefined") return;
    const source = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    const onJob = (event: MessageEvent) => {
      try {
        const payload = JSON.parse(event.data) as { ok?: boolean; job?: Job };
        if (payload && payload.job) {
          applyJob(payload.job);
          if (payload.job.status !== "queued" && payload.job.status !== "running") {
            source.close();
            onJobChanged();
          }
        }
      } catch {
        /* ignore malformed frames; next poll recovers */
      }
    };
    source.addEventListener("job", onJob as EventListener);
    source.addEventListener("deleted", () => { source.close(); setNotFound(true); setJob(null); });
    source.onerror = () => { /* browser reconnects automatically; polling below is the fallback */ };
    return () => source.close();
  }, [jobId, notFound, loading, status, applyJob, onJobChanged]);

  // Light polling fallback while the job is active (also covers servers without SSE).
  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    const timer = window.setInterval(() => { void fetchJob(); }, 2500);
    return () => window.clearInterval(timer);
  }, [job, fetchJob]);

  // When SSE delivered a terminal update, the list should refresh too.
  useEffect(() => {
    if (job && (job.status === "completed" || job.status === "failed" || job.status === "cancelled")) {
      /* list polls on its own every 2.5s */
    }
  }, [job]);

  const runAction = async (name: string, action: () => Promise<Job | null>) => {
    setBusy(name);
    try {
      const next = await action();
      if (next && next.job_id) {
        if (next.job_id !== jobId) {
          onSelectJob(next.job_id, "overview");
        } else {
          applyJob(next);
        }
      }
      onJobChanged();
      return next;
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "操作失败", "error");
      return null;
    } finally {
      setBusy(null);
    }
  };

  if (notFound) {
    return (
      <EmptyState icon="i-alert" title="这个任务不存在或已被清理">
        它可能已被删除。返回任务列表查看其他任务，或使用「新建任务」重新提交。
        <div className="empty-actions" style={{ marginTop: 10 }}>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => { onFilterReset(); onSelectJob(null); }}>返回任务列表</button>
        </div>
      </EmptyState>
    );
  }
  if (loading && !job) return <LoadingBlock label="正在加载任务详情…" />;
  if (loadError && !job) {
    return (
      <div className="callout callout-danger" role="alert">
        <Icon name="i-alert" />
        <div><strong>任务详情加载失败</strong><p>{loadError}</p></div>
        <div className="callout-actions"><button type="button" className="btn btn-sm btn-secondary" onClick={() => void fetchJob()}>重试</button></div>
      </div>
    );
  }
  if (!job) return null;

  const result = job.result || null;
  const summary = result?.summary || null;
  const calibration = result?.calibration || null;
  const transcript = result?.transcript || null;
  const degraded = jobIsDegraded(job);
  const platform = jobPlatform(job);
  const title = jobTitle(job);
  const availableStages = job.available_resume_stages || [];
  const canResume = Boolean(job.can_continue) && availableStages.length > 0;
  const isActive = job.status === "queued" || job.status === "running";
  const canCancel = Boolean(job.can_cancel) || isActive;

  const cancel = () => runAction("cancel", async () => {
    const data = await apiPost<{ ok: boolean; job: Job }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`);
    toast.push("任务已取消");
    return data.job;
  });

  const retry = () => runAction("retry", async () => {
    const data = await apiPost<{ ok: boolean; job: Job }>(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {});
    toast.push("已重新提交任务");
    return data.job;
  });

  const continueJob = () => runAction("continue", async () => {
    if (!canResume) return null;
    const form = new FormData();
    if (resumeStage) form.append("resume_stage", resumeStage);
    const data = await apiPostForm<{ ok: boolean; job: Job }>(`/api/jobs/${encodeURIComponent(jobId)}/continue`, form);
    toast.push(resumeStage ? `已从「${stageLabel(resumeStage)}」阶段续跑` : "已续跑任务");
    return data.job;
  });

  const deleteJob = () => runAction("delete", async () => {
    await apiDelete<{ ok: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}?delete_files=${deleteFiles ? "true" : "false"}`);
    toast.push(deleteFiles ? "已删除任务、输出文件与临时副本" : "已删除任务历史（输出已保留，临时副本已清理）");
    setConfirmDelete(false);
    onSelectJob(null);
    return null;
  });

  const openFolder = async () => {
    if (!job.workdir) return;
    try {
      const data = await apiPost<{ ok: boolean; path: string }>(`/api/open-folder?path=${encodeURIComponent(job.workdir)}`, {});
      if (!data.ok) throw new ApiError("无法打开输出目录", "open_folder_failed", 0);
    } catch (err) {
      toast.push(err instanceof ApiError ? err.message : "无法打开输出目录", "error");
    }
  };

  return (
    <article className="detail" aria-busy={busy !== null}>
      <header className="detail-head">
        <div className="detail-topline">
          <button type="button" className="detail-back" onClick={onBackToList}>
            <Icon name="i-arrow-left" className="icon icon-xs" />任务列表
          </button>
          <PlatformChip platform={platform} />
          <StatusPill job={job} />
          {degraded && <span className="degraded-chip"><Icon name="i-alert" className="icon icon-xs" />降级生成</span>}
        </div>
        <h2 className="detail-title" tabIndex={-1} ref={titleRef}>{title}</h2>
        <p className="detail-meta">
          <span className="meta-item"><Icon name="i-clock" className="icon icon-xs" />{fmtDateTime(job.created_at)} 提交</span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item">{fmtDuration(job.duration_seconds)}</span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item">阶段：{stageLabel(job.stage)} · {Math.round(Number(job.progress) || 0)}%</span>
          <span className="meta-sep" aria-hidden="true">·</span>
          <span className="meta-item" title={job.source}>{job.source.length > 48 ? `…${job.source.slice(-46)}` : job.source}</span>
        </p>

        <div className="detail-actions">
          {canCancel && (
            <button type="button" className="btn btn-secondary" onClick={() => void cancel()} disabled={busy !== null}>
              {busy === "cancel" ? <Spinner className="icon icon-sm" /> : <Icon name="i-x" className="icon icon-sm" />}取消任务
            </button>
          )}
          {job.status === "failed" && (
            <>
              <button type="button" className="btn btn-primary" onClick={() => void retry()} disabled={busy !== null}>
                {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
              </button>
              {canResume && (
                <button type="button" className="btn btn-secondary" onClick={() => void continueJob()} disabled={busy !== null}>
                  {busy === "continue" ? <Spinner className="icon icon-sm" /> : <Icon name="i-play" className="icon icon-sm" />}从「{stageLabel(resumeStage)}」续跑
                </button>
              )}
            </>
          )}
          {job.status === "cancelled" && (
            <button type="button" className="btn btn-primary" onClick={() => void retry()} disabled={busy !== null}>
              {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
            </button>
          )}
          {job.status === "completed" && (
            <>
              {degraded && (
                <button type="button" className="btn btn-primary" onClick={() => void retry()} disabled={busy !== null}>
                  {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
                </button>
              )}
              <a className={cx("btn", degraded ? "btn-secondary" : "btn-primary")} href={`/api/ui/jobs/${encodeURIComponent(job.job_id)}/artifacts/quickread_markdown/download`}>
                <Icon name="i-download" className="icon icon-sm" />导出 Markdown
              </a>
              {summary && (
                <CopyButton
                  className={cx("btn", degraded ? "btn-ghost" : "btn-secondary")}
                  label="复制摘要"
                  toastLabel="摘要已复制到剪贴板"
                  text={[title, "", summary.overview || "", "", ...(summary.core_points || []).map((p) => `· ${p}`)].join("\n")}
                />
              )}
              {!degraded && (
                <button type="button" className="btn btn-ghost" onClick={() => void retry()} disabled={busy !== null} title="按相同参数重新运行这个任务">
                  {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
                </button>
              )}
            </>
          )}
          {job.workdir && job.status === "completed" && (
            <button type="button" className="btn btn-ghost" onClick={() => void openFolder()} title="打开输出目录">
              <Icon name="i-folder" className="icon icon-sm" />打开输出目录
            </button>
          )}
          <button type="button" className="btn btn-ghost danger-text" onClick={() => { setConfirmDelete((v) => !v); }} aria-expanded={confirmDelete}>
            <Icon name="i-trash" className="icon icon-sm" />删除
          </button>
        </div>

        {confirmDelete && (
          <div className="callout callout-danger" role="alertdialog" aria-label="确认删除任务">
            <Icon name="i-alert" />
            <div>
              <strong>删除这个任务？</strong>
              <p>
                将从历史记录中移除「{title}」。
                {deleteFiles
                  ? "同时删除输出目录中的工件文件（workdir）、上传输入副本与运行临时文件，此操作不可恢复。"
                  : "输出目录中的工件文件会保留；上传输入副本与运行临时文件（worker 目录）会一并清理。"}
              </p>
              <label className="inline-check" style={{ marginTop: 6 }}>
                <input type="checkbox" checked={deleteFiles} onChange={(e) => setDeleteFiles(e.target.checked)} />
                <span>同时删除最终输出文件（workdir / 工件）</span>
              </label>
            </div>
            <div className="callout-actions">
              <button type="button" className="btn btn-sm btn-danger-ghost" onClick={() => void deleteJob()} disabled={busy !== null}>
                {busy === "delete" ? <Spinner className="icon icon-sm" /> : null}确认删除
              </button>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setConfirmDelete(false)}>取消</button>
            </div>
          </div>
        )}
      </header>

      <StatusBanners
        job={job}
        degraded={degraded}
        summary={summary}
        canResume={canResume}
        resumeStage={resumeStage}
        setResumeStage={setResumeStage}
        availableStages={availableStages}
        onContinue={() => void continueJob()}
        onRetry={() => void retry()}
        busy={busy}
        onJumpTab={onTab}
      />

      <DetailTabs
        job={job}
        tab={tab}
        onTab={onTab}
        summary={summary}
        calibration={calibration}
        transcript={transcript}
        degraded={degraded}
        onContinue={() => void continueJob()}
        canResume={canResume}
        resumeStage={resumeStage}
        setResumeStage={setResumeStage}
        availableStages={availableStages}
      />
    </article>
  );
}

function StatusBanners({
  job,
  degraded,
  summary,
  canResume,
  resumeStage,
  setResumeStage,
  availableStages,
  onContinue,
  onRetry,
  busy,
  onJumpTab,
}: {
  job: Job;
  degraded: boolean;
  summary: SummaryPayload | null | undefined;
  canResume: boolean;
  resumeStage: string;
  setResumeStage: (v: string) => void;
  availableStages: string[];
  onContinue: () => void;
  onRetry: () => void;
  busy: string | null;
  onJumpTab: (tab: string) => void;
}) {
  if (job.status === "running" || job.status === "queued") {
    const pct = Math.max(0, Math.min(100, Number(job.progress) || 0));
    const steps = [
      { key: "acquire", label: "获取文本", from: 20, to: 40 },
      { key: "transcription", label: "转写", from: 40, to: 65 },
      { key: "summarize", label: "摘要", from: 70, to: 82 },
      { key: "calibrate", label: "校准", from: 82, to: 94 },
      { key: "artifacts", label: "输出", from: 94, to: 99 },
    ];
    const running = job.status === "running";
    const activeIndex = running ? Math.max(0, steps.findIndex((s) => pct < s.to)) : -1;
    return (
      <section className="progress-hero" aria-label="任务进度">
        <div className="progress-top">
          <span className="stage-live"><span className="pulse-dot" aria-hidden="true" />{running ? `${stageLabel(job.stage)}${job.message ? " · " + job.message : ""}` : job.message || "排队中"}</span>
          <span className="progress-pct">{pct}%</span>
        </div>
        <span className="progress-track lg is-info" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label="任务进度">
          <span style={{ width: `${pct}%` }} />
        </span>
        <ol className="stepper" aria-label="处理阶段">
          {steps.map((step, i) => {
            const cls = !running ? "" : i < activeIndex ? "is-done" : i === activeIndex ? "is-active" : "";
            return (
              <li key={step.key} className={cls}>
                <span className="step-bar" />
                <span className="step-name">{step.label}</span>
              </li>
            );
          })}
        </ol>
        <p className="progress-note">
          <Icon name="i-info" className="icon icon-xs" />
          {running ? "进度通过服务器事件实时更新；可以离开或切换任务，回来时会显示最新进度。" : "任务已入队，轮到它时会自动开始。你可以离开页面或先查看其他任务。"}
        </p>
      </section>
    );
  }

  if (job.status === "failed") {
    const failedStage = String(job.error_code || "").includes("timeout")
      ? job.stage
      : job.stage && job.stage !== "failed"
        ? job.stage
        : "处理";
    return (
      <div className="callout callout-danger" role="alert">
        <Icon name="i-alert" />
        <div>
          <strong>任务失败{job.error_code ? `（${job.error_code}）` : ""}</strong>
          <p>{errorText(job)}</p>
          {job.error_summary?.items && job.error_summary.items.length > 0 && (
            <ul className="plain-list" style={{ marginTop: 6 }}>
              {job.error_summary.items.slice(0, 4).map((item, i) => <li key={i}>{item}</li>)}
            </ul>
          )}
          <p className="field-hint" style={{ marginTop: 6 }}>
            {canResume
              ? `已保留检查点：可从「${stageLabel(resumeStage)}」阶段续跑，不会重跑已完成的转写。`
              : "这个任务没有可用的检查点，请使用「重试任务」从头开始。"}
          </p>
        </div>
        <div className="callout-actions">
          {canResume ? (
            <>
              <label className="sr-only" htmlFor="resume-stage-banner">续跑阶段</label>
              <select
                id="resume-stage-banner"
                className="inline-select"
                aria-label="续跑阶段"
                value={resumeStage}
                onChange={(e) => setResumeStage(e.target.value)}
              >
                {availableStages.map((stage) => <option key={stage} value={stage}>{stageLabel(stage)}</option>)}
              </select>
              <button type="button" className="btn btn-secondary" onClick={onContinue} disabled={busy !== null}>
                {busy === "continue" ? <Spinner className="icon icon-sm" /> : <Icon name="i-play" className="icon icon-sm" />}从检查点续跑
              </button>
            </>
          ) : (
            <button type="button" className="btn btn-secondary" onClick={onRetry} disabled={busy !== null}>
              {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
            </button>
          )}
          <button type="button" className="btn btn-ghost" onClick={() => onJumpTab("events")}>查看日志</button>
        </div>
      </div>
    );
  }

  if (degraded) {
    const d = degradationOf(summary);
    if (!d) return null;
    const reasons = d.reasons || [];
    return (
      <div className="callout callout-warning" role="status">
        <Icon name="i-alert" />
        <div>
          <strong>{d.provider_fallback ? "本次摘要由规则回退生成" : "摘要基于部分内容生成"}</strong>
          <p>{degradationSummary(d)}。{d.provider_fallback ? "模型服务不可用或调用失败，系统使用本地规则从全文生成了可读摘要；质量可能低于模型摘要。" : "未覆盖的内容没有进入摘要；转写全文与时间轴仍然完整。"}</p>
          <p className="field-hint" style={{ marginTop: 5 }}>
            原因码：{reasons.map((r, i) => <code key={i} style={{ marginRight: 4 }}>{r.code}</code>)}
            {d.strategy && <> · 策略 <code>{d.strategy}</code></>}
            {d.legacy && <> · 旧结果缺少结构化元数据（legacy）</>}
          </p>
        </div>
        <div className="callout-actions">
          <button type="button" className="btn btn-secondary" onClick={onRetry} disabled={busy !== null}>
            {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
          </button>
          <button type="button" className="btn btn-ghost" onClick={() => onJumpTab("events")}>查看日志</button>
        </div>
      </div>
    );
  }

  if (job.status === "cancelled") {
    return (
      <div className="callout callout-info" role="status">
        <Icon name="i-info" />
        <div>
          <strong>任务已取消</strong>
          <p>本机处理已停止，后续阶段不会再写入。已经发出的外部模型请求可能已在服务端完成计费，无法撤回。</p>
        </div>
        <div className="callout-actions">
          <button type="button" className="btn btn-secondary" onClick={onRetry} disabled={busy !== null}>
            {busy === "retry" ? <Spinner className="icon icon-sm" /> : <Icon name="i-refresh" className="icon icon-sm" />}重试任务
          </button>
        </div>
      </div>
    );
  }
  return null;
}

function DetailTabs({
  job,
  tab,
  onTab,
  summary,
  calibration,
  transcript,
  degraded,
  onContinue,
  canResume,
  resumeStage,
  setResumeStage,
  availableStages,
}: {
  job: Job;
  tab: TabKey;
  onTab: (tab: string) => void;
  summary: SummaryPayload | null | undefined;
  calibration: CalibrationPayload | null | undefined;
  transcript: TranscriptPayload | null | undefined;
  degraded: boolean;
  onContinue: () => void;
  canResume: boolean;
  resumeStage: string;
  setResumeStage: (v: string) => void;
  availableStages: string[];
}) {
  const available = TABS.filter((t) => {
    if (t.key === "calibration" || t.key === "artifacts") return job.status === "completed";
    return true;
  });
  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = available.findIndex((t) => t.key === tab);
    let next = -1;
    if (event.key === "ArrowRight") next = (idx + 1) % available.length;
    else if (event.key === "ArrowLeft") next = (idx - 1 + available.length) % available.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = available.length - 1;
    if (next < 0) return;
    event.preventDefault();
    onTab(available[next].key);
    const button = document.getElementById(`tab-${available[next].key}`);
    button?.focus();
  };
  const activeTab = available.some((t) => t.key === tab) ? tab : "overview";
  return (
    <>
      <div className="tabs" role="tablist" aria-label="任务结果视图" onKeyDown={onKeyDown}>
        {available.map((t) => {
          const active = t.key === activeTab;
          return (
            <button
              key={t.key}
              type="button"
              className={cx("tab", active && "is-active")}
              role="tab"
              id={`tab-${t.key}`}
              aria-controls={`panel-${t.key}`}
              aria-selected={active}
              tabIndex={active ? 0 : -1}
              data-tab={t.key}
              onClick={() => onTab(t.key)}
            >
              {t.label}
            </button>
          );
        })}
      </div>
      {activeTab === "overview" && (
        <OverviewPanel
          job={job}
          summary={summary}
          degraded={degraded}
          onContinue={onContinue}
          canResume={canResume}
          resumeStage={resumeStage}
          setResumeStage={setResumeStage}
          availableStages={availableStages}
          onJumpTab={onTab}
        />
      )}
      {activeTab === "transcript" && <TranscriptPanel transcript={transcript} />}
      {activeTab === "calibration" && <CalibrationPanel calibration={calibration} />}
      {activeTab === "artifacts" && <ArtifactsPanel job={job} />}
      {activeTab === "events" && <EventsPanel job={job} />}
    </>
  );
}

function OverviewPanel({
  job,
  summary,
  degraded,
  onContinue,
  canResume,
  resumeStage,
  setResumeStage,
  availableStages,
  onJumpTab,
}: {
  job: Job;
  summary: SummaryPayload | null | undefined;
  degraded: boolean;
  onContinue: () => void;
  canResume: boolean;
  resumeStage: string;
  setResumeStage: (v: string) => void;
  availableStages: string[];
  onJumpTab: (tab: string) => void;
}) {
  const [rerunning, setRerunning] = useState(false);
  if (!summary) {
    if (job.status === "running" || job.status === "queued") {
      const running = job.status === "running";
      return (
        <section className="tab-panel" role="tabpanel" id="panel-overview" aria-labelledby="tab-overview">
          <LoadingBlock label={running ? "摘要正在生成…" : "任务正在排队…"} />
          <EmptyState icon="i-sparkle" title={running ? "摘要正在生成" : "任务还在排队"}>
            {running ? "模型正在提取要点并组织摘要。完成后这里会自动显示，无需刷新页面。" : "轮到它执行后会自动开始转写与摘要；也可以先提交其他任务。"}
            {job.result?.transcript ? (
              <div className="empty-actions" style={{ marginTop: 10 }}>
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => onJumpTab("transcript")}>先看逐字稿</button>
              </div>
            ) : null}
          </EmptyState>
        </section>
      );
    }
    if (job.status === "failed") {
      return (
        <section className="tab-panel" role="tabpanel" id="panel-overview" aria-labelledby="tab-overview">
          <EmptyState icon="i-alert" title="这次任务还没有摘要">
            {canResume ? "任务在摘要之前失败或摘要阶段失败，可以从检查点续跑，已经完成的转写不会重跑。" : "任务没有可用的检查点，请重试任务从头开始。"}
            <div className="empty-actions" style={{ marginTop: 10 }}>
              {canResume && (
                <>
                  <select className="inline-select" aria-label="续跑阶段" value={resumeStage} onChange={(e) => setResumeStage(e.target.value)}>
                    {availableStages.map((stage) => <option key={stage} value={stage}>{stageLabel(stage)}</option>)}
                  </select>
                  <button type="button" className="btn btn-primary btn-sm" onClick={onContinue}>从检查点续跑</button>
                </>
              )}
              {job.result?.transcript && (
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => onJumpTab("transcript")}>查看已完成的逐字稿</button>
              )}
            </div>
          </EmptyState>
        </section>
      );
    }
    return (
      <section className="tab-panel" role="tabpanel" id="panel-overview" aria-labelledby="tab-overview">
        <EmptyState icon="i-x" title="任务已取消，没有生成摘要">
          已完成的转写与工件不会保留在结果中；重新提交后会从头开始处理。
          <div className="empty-actions" style={{ marginTop: 10 }}>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => onJumpTab("events")}>查看运行日志</button>
          </div>
        </EmptyState>
      </section>
    );
  }

  const s = summary;
  const d = degraded ? degradationOf(s) : null;
  const corePoints: string[] = s.core_points || s.key_points || [];
  const controversies: string[] = s.controversies || [];
  const actions: string[] = s.action_suggestions || [];
  const request = (job.request || {}) as Record<string, unknown>;
  const reqStr = (key: string): string => {
    const v = request[key];
    return v === null || v === undefined || v === "" ? "—" : String(v);
  };
  const modelRef = reqStr("summary_model_ref");
  const reasoning = reqStr("summary_reasoning");
  const maxChars = reqStr("llm_max_chars");

  return (
    <section className="tab-panel" role="tabpanel" id="panel-overview" aria-labelledby="tab-overview">
      <div className="summary-lede">
        <div className="eyebrow">
          <Icon name="i-sparkle" className="icon icon-sm" />
          <span>AI 摘要</span>
          <span className="eyebrow-dot">·</span>
          <span>{s.provider || "未知服务"}</span>
          {modelRef !== "—" && <span className="reason-chip">{modelRef}</span>}
          {reasoning !== "—" && <span className="reason-chip">推理 {reasoning}</span>}
          {d && <span className="degraded-chip"><Icon name="i-alert" className="icon icon-xs" />降级生成</span>}
        </div>
        <p className="lede-text">{s.overview || s.one_line || "（摘要没有提供概览文本）"}</p>
      </div>

      <div className="summary-grid">
        <section className="card" aria-labelledby="kp-title">
          <h3 className="card-title" id="kp-title">核心观点 <span className="count">{corePoints.length}</span></h3>
          {corePoints.length ? (
            <ol className="key-points">{corePoints.map((p, i) => <li key={i}>{p}</li>)}</ol>
          ) : <p className="field-hint">这次摘要没有返回核心观点。</p>}
        </section>
        <div className="summary-side">
          <section className="card" aria-labelledby="ct-title">
            <h3 className="card-title" id="ct-title">争议与不同看法 <span className="count">{controversies.length}</span></h3>
            {controversies.length ? (
              <ul className="plain-list">{controversies.map((p, i) => <li key={i}>{p}</li>)}</ul>
            ) : <p className="field-hint">没有识别出明显的争议点。</p>}
          </section>
          <section className="card" aria-labelledby="as-title">
            <h3 className="card-title" id="as-title">可行动的建议 <span className="count">{actions.length}</span></h3>
            {actions.length ? (
              <ul className="check-list">{actions.map((p, i) => <li key={i}>{p}</li>)}</ul>
            ) : <p className="field-hint">这次摘要没有返回行动建议。</p>}
          </section>
        </div>
      </div>

      {s.playful_comment && (
        <figure className="pull-quote">
          <span className="quote-mark" aria-hidden="true">“</span>
          <div>
            <blockquote>{s.playful_comment}</blockquote>
            <span className="quote-caption">俏皮点评 · AI 生成</span>
          </div>
        </figure>
      )}

      <dl className="meta-grid">
        <div><dt>转写模型</dt><dd>{reqStr("whisper_model")}</dd></div>
        <div><dt>摘要模型</dt><dd>{modelRef !== "—" ? modelRef : reqStr("summary_model")}</dd></div>
        <div><dt>推理等级</dt><dd>{reasoning}</dd></div>
        <div><dt>单次输入上限</dt><dd>{maxChars === "—" ? "—" : `${fmtNumber(Number(maxChars))} 字符`}</dd></div>
        <div><dt>完成时间</dt><dd>{fmtFullDateTime(job.finished_at)}</dd></div>
        <div><dt>输出目录</dt><dd title={job.workdir || undefined}>{job.workdir || "—"}</dd></div>
      </dl>
    </section>
  );
}

function TranscriptPanel({ transcript }: { transcript: TranscriptPayload | null | undefined }) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  if (!transcript) {
    return (
      <section className="tab-panel" role="tabpanel" id="panel-transcript" aria-labelledby="tab-transcript">
        <EmptyState icon="i-file" title="还没有可用的逐字稿">
          逐字稿完成后会在这里按时间轴分段显示；若任务仍在运行，请稍候或查看运行日志。
        </EmptyState>
      </section>
    );
  }
  const timeline = transcript.timeline;
  const segments: TranscriptSegment[] = transcript.segments || [];
  const text = transcript.text || "";
  const status = timeline?.status || (segments.length ? "available" : "unavailable");
  const noTimeline = status === "unavailable" || segments.length === 0;
  const q = query.trim().toLowerCase();
  const filtered = q
    ? segments.filter((seg) => seg.text.toLowerCase().includes(q) || `${seg.index}` === q)
    : segments;
  const activeSeg = segments[Math.min(active, Math.max(0, segments.length - 1))];

  return (
    <section className="tab-panel" role="tabpanel" id="panel-transcript" aria-labelledby="tab-transcript">
      {noTimeline ? (
        <div className="callout callout-info">
          <Icon name="i-info" />
          <div>
            <strong>{status === "partial" ? "这个来源只有部分时间戳" : "这个来源没有提供时间戳"}</strong>
            <p>
              {timeline?.reason ? `原因：${timeline.reason}。` : ""}
              逐字稿全文仍然完整保留；Vivid 不会为无时间戳的来源伪造时间轴。
            </p>
          </div>
        </div>
      ) : (
        <div className="panel-toolbar">
          <label className="search-inline" htmlFor="transcript-search">
            <Icon name="i-search" className="icon icon-sm" />
            <input
              id="transcript-search"
              type="search"
              placeholder="搜索逐字稿内容"
              autoComplete="off"
              spellCheck={false}
              aria-label="搜索逐字稿内容"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          {activeSeg && (
            <span className="now-playing" aria-live="polite">
              已定位到 {fmtClockFromMs(activeSeg.start_ms)}
            </span>
          )}
          <span className="transcript-meta" id="transcript-count">
            {q ? `匹配 ${filtered.length} / ${segments.length} 段` : `${segments.length} 个分段`}
            {timeline?.source ? ` · ${timeline.source}` : ""}
          </span>
        </div>
      )}

      {!noTimeline && (
        <>
          <div className="segment-list" role="list" aria-label="逐字稿分段">
            {filtered.map((seg) => {
              const isActive = seg.index === active;
              return (
                <button
                  key={seg.index}
                  type="button"
                  className={cx("segment-row", isActive && "is-active")}
                  role="listitem"
                  data-segment={seg.index}
                  aria-pressed={isActive}
                  onClick={() => setActive(seg.index)}
                >
                  <span className="segment-time">{fmtClockFromMs(seg.start_ms)}</span>
                  <span className="segment-text">{seg.text}</span>
                  <span className="segment-play" aria-hidden="true"><Icon name="i-play" /></span>
                </button>
              );
            })}
          </div>
          {q && filtered.length === 0 && (
            <p className="empty-state" style={{ padding: "18px 12px" }}>没有匹配的分段。</p>
          )}
          <p className="transcript-footnote">
            <Icon name="i-info" className="icon icon-xs" />
            时间轴来自 {timeline?.source || "转写分段"}，单位为毫秒（{timeline?.status || "available"}）。
            {typeof timeline?.covered_ms === "number" ? ` 覆盖 ${fmtClockFromMs(timeline.covered_ms)}` : ""}
            {timeline?.legacy ? " · 旧结果（legacy）" : ""}
          </p>
        </>
      )}

      {noTimeline && text && <div className="plain-text">{text}</div>}
      {!noTimeline && text && (
        <details className="form-accordion">
          <summary>
            <span><strong>无分段全文</strong><small>转写原文（{text.length} 字符）</small></span>
            <Icon name="i-chevron-down" className="icon icon-sm accordion-chevron" />
          </summary>
          <div className="form-accordion-body">
            <div className="plain-text">{text}</div>
          </div>
        </details>
      )}
      {!text && !segments.length && <p className="field-hint">结果中既没有全文也没有分段。</p>}
    </section>
  );
}

function CalibrationPanel({ calibration }: { calibration: CalibrationPayload | null | undefined }) {
  if (!calibration) {
    return (
      <section className="tab-panel" role="tabpanel" id="panel-calibration" aria-labelledby="tab-calibration">
        <EmptyState icon="i-file" title="这次任务没有校准稿">
          校准稿需要任务成功完成后生成；可在「新建任务」的「处理方案」中选择「标准速读」以包含校准。
        </EmptyState>
      </section>
    );
  }
  const d = degradationOf(calibration);
  const showDegraded = d && (d.degraded || d.legacy);
  return (
    <section className="tab-panel" role="tabpanel" id="panel-calibration" aria-labelledby="tab-calibration">
      {showDegraded && d && (
        <div className="callout callout-warning" role="status">
          <Icon name="i-alert" />
          <div>
            <strong>校准稿为{d.provider_fallback ? "规则回退" : d.legacy ? "旧版结果" : "降级生成"}</strong>
            <p>{degradationSummary(d)}{d.legacy ? "（缺少结构化降级元数据，截断状态未知）" : ""}</p>
          </div>
        </div>
      )}
      {(calibration.cn_text || calibration.en_text) ? (
        <div className="calibration-grid">
          <article className="card calibration-card">
            <div className="calibration-head">
              <h3>中文校准稿</h3>
              <CopyButton className="btn btn-ghost btn-sm" text={calibration.cn_text || ""} toastLabel="中文校准稿已复制" />
            </div>
            <div className="doc-text">{calibration.cn_text || "（未生成中文校准稿）"}</div>
          </article>
          <article className="card calibration-card">
            <div className="calibration-head">
              <h3>English draft</h3>
              <CopyButton className="btn btn-ghost btn-sm" text={calibration.en_text || ""} toastLabel="English draft copied" />
            </div>
            <div className="doc-text" lang="en">{calibration.en_text || "（未生成英文校准稿）"}</div>
          </article>
        </div>
      ) : (
        <EmptyState icon="i-file" title="校准稿为空">结果中没有中文或英文校准文本。</EmptyState>
      )}
      <p className="transcript-footnote">
        <Icon name="i-info" className="icon icon-xs" />
        校准模型：{calibration.provider || "未知服务"}。校准稿仅做表达整理，不改变原视频事实。
      </p>
    </section>
  );
}

function artifactKind(name: string, media: string | null, kind: string): string {
  if (kind === "dir") return "dir";
  const suffix = (name.split(".").pop() || "").toLowerCase();
  if (media === "image/png" || media === "image/jpeg" || suffix === "png" || suffix === "jpg") return "img";
  if (suffix === "md" || suffix === "markdown") return "md";
  if (suffix === "json" || suffix === "jsonl") return "json";
  if (suffix === "txt") return "txt";
  if (suffix === "srt" || suffix === "vtt") return "srt";
  return "other";
}

const KIND_ICON: Record<string, string> = { md: "MD", json: "{ }", txt: "TXT", srt: "SRT", dir: "DIR", img: "IMG", other: "FILE" };

function ArtifactsPanel({ job }: { job: Job }) {
  const [items, setItems] = useState<ArtifactItem[] | null>(null);
  const [workdir, setWorkdir] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ name: string; content: string; truncated: boolean; bytes: number; error?: string } | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const toast = useToast();

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiGet<{ ok: boolean; workdir: string | null; artifacts: ArtifactItem[] }>(`/api/ui/jobs/${encodeURIComponent(job.job_id)}/artifacts`);
      setItems(data.artifacts || []);
      setWorkdir(data.workdir);
      setSelected((prev) => (prev && data.artifacts.some((a) => a.name === prev) ? prev : null));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "工件列表加载失败");
    } finally {
      setLoading(false);
    }
  }, [job.job_id]);

  useEffect(() => { void load(); }, [load, job.status, job.updated_at]);

  const pick = async (item: ArtifactItem) => {
    setSelected(item.name);
    if (!item.exists || item.kind === "dir" || !item.text) {
      setPreview(null);
      return;
    }
    setPreviewLoading(true);
    try {
      const data = await apiGet<{ ok: boolean; content: string; truncated: boolean; bytes: number; name: string }>(
        `/api/ui/jobs/${encodeURIComponent(job.job_id)}/artifacts/${encodeURIComponent(item.name)}/preview?max_bytes=200000`,
      );
      setPreview({ name: item.name, content: data.content, truncated: data.truncated, bytes: data.bytes });
    } catch (err) {
      setPreview({ name: item.name, content: "", truncated: false, bytes: item.bytes || 0, error: err instanceof ApiError ? err.message : "预览加载失败" });
    } finally {
      setPreviewLoading(false);
    }
  };

  if (loading && !items) return <LoadingBlock label="正在读取工件列表…" />;
  if (error) {
    return (
      <section className="tab-panel" role="tabpanel" id="panel-artifacts" aria-labelledby="tab-artifacts">
        <div className="callout callout-danger" role="alert">
          <Icon name="i-alert" /><div><strong>工件列表加载失败</strong><p>{error}</p></div>
          <div className="callout-actions"><button type="button" className="btn btn-sm btn-secondary" onClick={() => void load()}>重试</button></div>
        </div>
      </section>
    );
  }
  if (!items || items.length === 0) {
    return (
      <section className="tab-panel" role="tabpanel" id="panel-artifacts" aria-labelledby="tab-artifacts">
        <EmptyState icon="i-folder" title="还没有可查看的工件">
          任务成功完成后，逐字稿、摘要、校准稿、向量源文件与缩略图会列在这里。
        </EmptyState>
      </section>
    );
  }
  const current = items.find((i) => i.name === selected) || null;
  return (
    <section className="tab-panel" role="tabpanel" id="panel-artifacts" aria-labelledby="tab-artifacts">
      <div className="artifacts-layout">
        <div className="artifact-list" role="list" aria-label="工件列表">
          {items.map((item) => {
            const kind = artifactKind(item.name, item.media_type, item.kind);
            const active = selected === item.name;
            return (
              <button
                key={item.name}
                type="button"
                className={cx("artifact-row", active && "is-selected")}
                role="listitem"
                data-artifact={item.name}
                aria-pressed={active}
                onClick={() => void pick(item)}
              >
                <span className={`artifact-ico kind-${kind}`} aria-hidden="true">{KIND_ICON[kind]}</span>
                <span className="artifact-main">
                  <span className="artifact-name">{item.name}</span>
                  <span className="artifact-desc">{item.relative_path}</span>
                </span>
                <span className="artifact-size">{item.kind === "dir" ? "目录" : fmtBytes(item.bytes)}</span>
              </button>
            );
          })}
        </div>
        <div className="artifact-preview card">
          {!current ? (
            <div className="preview-empty">
              <Icon name="i-file" />
              <strong>选择一个工件查看预览</strong>
              <span>文本工件（Markdown / JSON / 逐字稿）可在此直接阅读；图片与目录请下载或打开输出目录。</span>
            </div>
          ) : previewLoading ? (
            <div className="preview-empty"><Spinner /><span>正在读取 {current.name}…</span></div>
          ) : preview && preview.name === current.name && !preview.error ? (
            <>
              <div className="preview-head">
                <span className="preview-title"><Icon name="i-file" className="icon icon-sm" /><span>{current.name}</span></span>
                <span className="preview-meta">{fmtBytes(preview.bytes)} · UTF-8{preview.truncated ? " · 已截断预览" : ""}</span>
              </div>
              <pre className="artifact-pre" tabIndex={0} aria-label={`${current.name} 内容预览`}>{preview.content}</pre>
            </>
          ) : preview && preview.name === current.name && preview.error ? (
            <div className="preview-empty">
              <Icon name="i-alert" />
              <strong>预览失败</strong>
              <span>{preview.error}</span>
            </div>
          ) : current.kind === "dir" ? (
            <div className="preview-empty">
              <Icon name="i-folder" />
              <strong>目录型工件</strong>
              <span>{current.relative_path} 是目录。请通过「打开输出目录」在文件管理器中查看全部文件。</span>
            </div>
          ) : !current.text ? (
            <div className="preview-empty">
              <Icon name="i-file" />
              <strong>此文件不在页面内预览</strong>
              <span>{current.name}（{current.media_type || "二进制文件"}，{fmtBytes(current.bytes)}）。请使用下方按钮下载。</span>
            </div>
          ) : (
            <div className="preview-empty">
              <Icon name="i-file" />
              <strong>{current.name}</strong>
              <span>点击左侧文件名加载文本预览。</span>
            </div>
          )}
          {current && (
            <div className="preview-actions">
              {current.kind !== "dir" && (
                <a className="btn btn-sm btn-secondary" href={`/api/ui/jobs/${encodeURIComponent(job.job_id)}/artifacts/${encodeURIComponent(current.name)}/download`}>
                  <Icon name="i-download" className="icon icon-sm" />下载 {current.name}
                </a>
              )}
              {workdir && (
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={async () => {
                    try {
                      await apiPost(`/api/open-folder?path=${encodeURIComponent(workdir)}`, {});
                    } catch (err) {
                      toast.push(err instanceof ApiError ? err.message : "无法打开输出目录", "error");
                    }
                  }}
                >
                  <Icon name="i-folder" className="icon icon-sm" />打开输出目录
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      <p className="transcript-footnote">
        <Icon name="i-info" className="icon icon-xs" />
        工件读取限定在该任务的输出目录内；页面只内联预览 UTF-8 文本，二进制文件通过下载或输出目录访问。
      </p>
    </section>
  );
}

function EventsPanel({ job }: { job: Job }) {
  const events: JobEvent[] = job.events || [];
  const isLive = job.status === "running";
  if (!events.length) {
    return (
      <section className="tab-panel" role="tabpanel" id="panel-events" aria-labelledby="tab-events">
        <EmptyState icon="i-clock" title="还没有运行事件">任务开始执行后，阶段、耗时与诊断信息会按时间顺序记录在这里。</EmptyState>
      </section>
    );
  }
  return (
    <section className="tab-panel" role="tabpanel" id="panel-events" aria-labelledby="tab-events">
      <div className="panel-toolbar">
        {isLive ? (
          <span className="now-playing"><span className="pulse-dot" aria-hidden="true" />实时更新中</span>
        ) : (
          <span className="list-summary">共 {events.length} 条运行事件 · 按时间顺序</span>
        )}
        <span className="transcript-meta">
          {job.status === "running" ? "连接实时事件流" : "仅显示本机任务事件，不含密钥与请求头"}
        </span>
      </div>
      <ol className="event-list">
        {events.map((ev, i) => {
          let cls = "";
          if (ev.stage === "failed" || ev.stage.endsWith("_failed")) cls = " is-error";
          else if (ev.stage === "completed") cls = " is-success";
          else if (isLive && i === events.length - 1) cls = " is-live";
          return (
            <li key={i} className={cx("event-item", cls)}>
              <span className="event-time">{fmtTimeShort(ev.timestamp)}</span>
              <span className="event-rail"><span className="event-dot" aria-hidden="true" /></span>
              <div className="event-body">
                <div className="event-head">
                  <span className="event-stage">{ev.stage}</span>
                  <span className="event-msg">{ev.message}</span>
                </div>
                {ev.data && Object.keys(ev.data).length > 0 && (
                  <details>
                    <summary>查看事件数据</summary>
                    <pre>{JSON.stringify(ev.data, null, 2)}</pre>
                  </details>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
