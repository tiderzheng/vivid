import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiGet } from "./api";
import type { BootstrapResponse, Job } from "./types";
import { Icon, IconSprite, ToastProvider, useHotkeys, useToast } from "./components/ui";
import { cx } from "./utils";
import { TasksView } from "./views/TasksView";
import { SettingsView } from "./views/SettingsView";
import { NewTaskSheet } from "./views/NewTaskSheet";

interface Route {
  view: "tasks" | "settings";
  jobId: string | null;
  tab: string;
  section: string;
}

function parseLocation(location: Location): Route {
  const path = location.pathname.replace(/\/+$/, "") || "/";
  const params = new URLSearchParams(location.search);
  if (path === "/settings" || path.startsWith("/settings/")) {
    const section = path.startsWith("/settings/") ? path.slice("/settings/".length) : "providers";
    return { view: "settings", jobId: null, tab: "overview", section: section || "providers" };
  }
  if (path.startsWith("/tasks/")) {
    const jobId = decodeURIComponent(path.slice("/tasks/".length).split("/")[0] || "");
    return { view: "tasks", jobId: jobId || null, tab: params.get("tab") || "overview", section: "providers" };
  }
  return { view: "tasks", jobId: null, tab: params.get("tab") || "overview", section: "providers" };
}

type Theme = "dark" | "light";
const THEME_STORAGE_KEY = "vivid-theme";
const prefersLightQuery = "(prefers-color-scheme: light)";

/** The user's explicit choice (persisted), or null when the system preference should decide. */
function readStoredTheme(): Theme | null {
  try {
    const value = localStorage.getItem(THEME_STORAGE_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

function readSystemTheme(): Theme {
  try {
    return typeof window.matchMedia === "function" && window.matchMedia(prefersLightQuery).matches ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function AppInner() {
  const toast = useToast();
  const [route, setRoute] = useState<Route>(() => parseLocation(window.location));
  const [bootstrap, setBootstrap] = useState<BootstrapResponse | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  // First visit follows the OS colour scheme (prefers-color-scheme); an explicit
  // toggle persists to localStorage and always wins over the system afterwards.
  const explicitThemeRef = useRef<boolean>(readStoredTheme() !== null);
  const [theme, setTheme] = useState<Theme>(() => readStoredTheme() ?? readSystemTheme());
  const [newTaskOpen, setNewTaskOpen] = useState(false);
  const [searchInput, setSearchInput] = useState("");
  const [mobileView, setMobileView] = useState<"dashboard" | "detail">(() => (parseLocation(window.location).jobId ? "detail" : "dashboard"));
  const searchRef = useRef<HTMLInputElement>(null);
  const lastNavRef = useRef<"push" | "pop">("push");

  const navigate = useCallback((path: string, opts?: { replace?: boolean }) => {
    const target = path;
    if (window.location.pathname + window.location.search !== target) {
      if (opts?.replace) window.history.replaceState({}, "", target);
      else window.history.pushState({}, "", target);
    }
    lastNavRef.current = "push";
    setRoute(parseLocation(window.location));
  }, []);

  useEffect(() => {
    const onPop = () => {
      lastNavRef.current = "pop";
      const next = parseLocation(window.location);
      setRoute(next);
      setMobileView(next.jobId ? "detail" : "dashboard");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    document.body.dataset.view = mobileView;
  }, [mobileView]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    if (!explicitThemeRef.current) return;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      /* ignore storage failures */
    }
  }, [theme]);

  // While the user has not made an explicit choice, keep following live OS changes.
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const media = window.matchMedia(prefersLightQuery);
    const onChange = (event: MediaQueryListEvent) => {
      if (explicitThemeRef.current) return;
      setTheme(event.matches ? "light" : "dark");
    };
    if (typeof media.addEventListener === "function") {
      media.addEventListener("change", onChange);
      return () => media.removeEventListener("change", onChange);
    }
    // Safari < 14 fallback
    media.addListener?.(onChange);
    return () => media.removeListener?.(onChange);
  }, []);

  const toggleTheme = useCallback(() => {
    explicitThemeRef.current = true;
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  }, []);

  const loadBootstrap = useCallback(async (silent = false) => {
    try {
      const data = await apiGet<BootstrapResponse>("/api/ui/bootstrap");
      setBootstrap(data);
      setBootError(null);
    } catch (err) {
      if (!silent) setBootError(err instanceof ApiError ? err.message : "无法读取 Vivid 启动数据");
    }
  }, []);

  useEffect(() => { void loadBootstrap(); }, [loadBootstrap]);
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void loadBootstrap(true);
    }, 10000);
    return () => window.clearInterval(timer);
  }, [loadBootstrap]);

  const openNewTask = useCallback(() => setNewTaskOpen(true), []);
  const closeNewTask = useCallback(() => setNewTaskOpen(false), []);

  useHotkeys({
    enabled: !newTaskOpen,
    onSearch: () => {
      const focusSearch = () => { searchRef.current?.focus(); searchRef.current?.select(); };
      if (parseLocation(window.location).view !== "tasks") {
        navigate("/tasks");
        window.setTimeout(focusSearch, 30);
      } else {
        focusSearch();
      }
    },
    onNew: openNewTask,
  });

  const selectJob = useCallback((jobId: string | null, tab?: string, keepList?: boolean) => {
    if (!jobId) {
      navigate("/tasks");
      setMobileView("dashboard");
      return;
    }
    const target = `/tasks/${encodeURIComponent(jobId)}${tab ? `?tab=${encodeURIComponent(tab)}` : ""}`;
    navigate(target);
    // Auto-selecting the first task on load must not flip a phone from the list to the reader.
    setMobileView(keepList ? "dashboard" : "detail");
  }, [navigate]);

  const changeTab = useCallback((tab: string) => {
    const current = parseLocation(window.location);
    const jobId = route.jobId;
    if (!jobId) return;
    const target = `/tasks/${encodeURIComponent(jobId)}?tab=${encodeURIComponent(tab)}`;
    if (current.tab !== tab) {
      window.history.replaceState({}, "", target);
      setRoute((prev) => ({ ...prev, tab }));
    }
  }, [route.jobId]);

  const onCreated = useCallback((jobs: Job[]) => {
    if (jobs.length > 0) {
      navigate(`/tasks/${encodeURIComponent(jobs[0].job_id)}?tab=overview`);
      setMobileView("dashboard");
    }
    void loadBootstrap(true);
  }, [navigate, loadBootstrap]);

  const stats = bootstrap?.stats;
  const totalJobs = stats ? (stats.queued || 0) + (stats.running || 0) + (stats.completed || 0) + (stats.failed || 0) + (stats.cancelled || 0) : 0;

  const crumb = useMemo(() => (route.view === "settings" ? "设置" : "任务"), [route.view]);

  return (
    <>
      <IconSprite />
      <a className="skip-link" href="#main-content">跳到主要内容</a>
      <div className="app-shell">
        <aside className="rail" aria-label="主导航">
          <a
            className="brand"
            href="/tasks"
            id="brand-home"
            aria-label="Vivid 瞬知 首页"
            onClick={(e) => { e.preventDefault(); navigate("/tasks"); setMobileView("dashboard"); }}
          >
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 32 32" className="brand-glyph">
                <rect x="2" y="2" width="28" height="28" rx="9" fill="currentColor" opacity=".14" />
                <path d="M11 9.5v13l11-6.5z" fill="currentColor" />
                <path d="M23.5 7.5 25 5M26 12l2.5-.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </span>
            <span className="brand-word"><strong>Vivid</strong><small>瞬知 · 视频理解工作台</small></span>
          </a>

          <nav className="rail-nav" aria-label="功能导航">
            <button type="button" className="rail-item" data-action="open-new-task" data-dialog-opener="new-task" title="新建任务（快捷键 N）" onClick={openNewTask}>
              <Icon name="i-plus" />
              <span className="rail-label">新建任务</span>
              <kbd className="rail-kbd">N</kbd>
            </button>
            <button
              type="button"
              className={cx("rail-item", route.view === "tasks" && "is-active")}
              data-nav="tasks"
              aria-current={route.view === "tasks" ? "page" : undefined}
              title="任务"
              onClick={() => { navigate("/tasks"); setMobileView("dashboard"); }}
            >
              <Icon name="i-tasks" />
              <span className="rail-label">任务</span>
              <span className="rail-badge" id="nav-task-count" aria-hidden="true">{totalJobs}</span>
            </button>
            <button
              type="button"
              className={cx("rail-item", route.view === "settings" && "is-active")}
              data-nav="settings"
              aria-current={route.view === "settings" ? "page" : undefined}
              title="设置"
              onClick={() => navigate(`/settings/${route.section || "providers"}`)}
            >
              <Icon name="i-settings" />
              <span className="rail-label">设置</span>
            </button>
          </nav>

          <div className="rail-foot">
            <div className="rail-note">
              <Icon name="i-shield" className="icon icon-sm" />
              <span>本机模式 · 数据保存在这台设备</span>
            </div>
            <a className="rail-item rail-legacy-link" href="/legacy" title="打开旧版界面（保留全部旧功能）">
              <Icon name="i-external" />
              <span className="rail-label">旧版界面</span>
            </a>
            <button
              type="button"
              className="rail-item theme-toggle"
              id="theme-toggle"
              title={theme === "dark" ? "切换到浅色主题" : "切换到深色主题"}
              aria-label={theme === "dark" ? "切换到浅色主题" : "切换到深色主题"}
              onClick={toggleTheme}
            >
              <Icon name={theme === "dark" ? "i-sun" : "i-moon"} />
              <span className="rail-label" id="theme-label">{theme === "dark" ? "浅色主题" : "深色主题"}</span>
            </button>
          </div>
        </aside>

        <div className="workspace">
          <header className="topbar">
            <div className="topbar-left">
              <span className="mobile-brand" aria-hidden="true">Vivid<span>瞬知</span></span>
              <nav className="crumbs" aria-label="面包屑">
                <span>工作台</span>
                <Icon name="i-chevron-right" className="icon icon-xs" />
                <strong id="crumb-current" aria-current="page">{crumb}</strong>
              </nav>
            </div>
            <div className="topbar-right">
              <label className="search" htmlFor="global-search">
                <Icon name="i-search" className="icon icon-sm" />
                <input
                  ref={searchRef}
                  id="global-search"
                  type="search"
                  placeholder="搜索标题、来源或任务 ID"
                  autoComplete="off"
                  spellCheck={false}
                  value={searchInput}
                  onChange={(e) => {
                    const value = e.target.value;
                    setSearchInput(value);
                    if (route.view !== "tasks") navigate("/tasks");
                  }}
                />
                <kbd className="search-kbd" aria-hidden="true">/</kbd>
              </label>
              <button type="button" className="btn btn-primary topbar-new" data-action="open-new-task" data-dialog-opener="new-task" onClick={openNewTask}>
                <Icon name="i-plus" className="icon icon-sm" />
                <span>新建任务</span>
              </button>
            </div>
          </header>

          <main id="main-content" className="main" tabIndex={-1}>
            {bootError && !bootstrap && route.view === "tasks" && (
              <div className="callout callout-danger" role="alert" style={{ marginBottom: 14 }}>
                <Icon name="i-alert" />
                <div><strong>无法读取 Vivid 启动数据</strong><p>{bootError}</p></div>
                <div className="callout-actions"><button type="button" className="btn btn-sm btn-secondary" onClick={() => void loadBootstrap()}>重试</button></div>
              </div>
            )}
            {route.view === "tasks" ? (
              <TasksView
                selectedJobId={route.jobId}
                tab={route.tab}
                onSelectJob={selectJob}
                onTabChange={changeTab}
                onBackToList={() => setMobileView("dashboard")}
                onOpenNewTask={openNewTask}
                searchInput={searchInput}
                onSearchInput={setSearchInput}
              />
            ) : (
              <SettingsView
                section={route.section}
                onSection={(section) => navigate(`/settings/${section}`)}
                bootstrap={bootstrap}
                onBootstrapReload={async () => { await loadBootstrap(true); }}
              />
            )}
          </main>
        </div>
      </div>

      <NewTaskSheet open={newTaskOpen} onClose={closeNewTask} bootstrap={bootstrap} onCreated={onCreated} />
      {/* keep toast import referenced for future use without lint noise */}
      <span hidden aria-hidden="true" data-toast-ready={typeof toast.push === "function" ? "1" : "0"} />
    </>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <AppInner />
    </ToastProvider>
  );
}
