import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { cx, PLATFORM_LABEL, STATUS_LABEL, jobPlatform } from "../utils";
import type { Job } from "../types";

const SYMBOLS = [
  "i-plus", "i-search", "i-tasks", "i-settings", "i-moon", "i-sun", "i-x", "i-arrow-left",
  "i-chevron-right", "i-chevron-down", "i-upload", "i-link", "i-play", "i-download", "i-folder",
  "i-refresh", "i-check", "i-alert", "i-info", "i-clock", "i-file", "i-copy", "i-trash",
  "i-external", "i-sparkle", "i-more", "i-shield", "i-zap",
];

export function IconSprite() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" className="svg-sprite" aria-hidden="true" focusable="false">
      <symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" /></symbol>
      <symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7" /><path d="M21 21l-4.3-4.3" /></symbol>
      <symbol id="i-tasks" viewBox="0 0 24 24"><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01" /></symbol>
      <symbol id="i-settings" viewBox="0 0 24 24"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6" /></symbol>
      <symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" /></symbol>
      <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.5" /><path d="M12 1.5v2.5M12 20v2.5M4.22 4.22l1.77 1.77M18.01 18.01l1.77 1.77M1.5 12h2.5M20 12h2.5M4.22 19.78l1.77-1.77M18.01 5.99l1.77-1.77" /></symbol>
      <symbol id="i-x" viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12" /></symbol>
      <symbol id="i-arrow-left" viewBox="0 0 24 24"><path d="M19 12H5M12 19l-7-7 7-7" /></symbol>
      <symbol id="i-chevron-right" viewBox="0 0 24 24"><path d="M9 18l6-6-6-6" /></symbol>
      <symbol id="i-chevron-down" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6" /></symbol>
      <symbol id="i-upload" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12" /></symbol>
      <symbol id="i-link" viewBox="0 0 24 24"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" /><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" /></symbol>
      <symbol id="i-play" viewBox="0 0 24 24"><polygon points="6 3 20 12 6 21 6 3" /></symbol>
      <symbol id="i-download" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3" /></symbol>
      <symbol id="i-folder" viewBox="0 0 24 24"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" /></symbol>
      <symbol id="i-refresh" viewBox="0 0 24 24"><path d="M23 4v6h-6M1 20v-6h6M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" /></symbol>
      <symbol id="i-check" viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5" /></symbol>
      <symbol id="i-alert" viewBox="0 0 24 24"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><path d="M12 9v4M12 17h.01" /></symbol>
      <symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" /><path d="M12 16v-4M12 8h.01" /></symbol>
      <symbol id="i-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3.5 2" /></symbol>
      <symbol id="i-file" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></symbol>
      <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></symbol>
      <symbol id="i-trash" viewBox="0 0 24 24"><path d="M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" /></symbol>
      <symbol id="i-external" viewBox="0 0 24 24"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6M15 3h6v6M10 14 21 3" /></symbol>
      <symbol id="i-sparkle" viewBox="0 0 24 24"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z" /><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z" /></symbol>
      <symbol id="i-more" viewBox="0 0 24 24"><circle cx="5" cy="12" r="1.2" /><circle cx="12" cy="12" r="1.2" /><circle cx="19" cy="12" r="1.2" /></symbol>
      <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" /><path d="M9 12l2 2 4-4" /></symbol>
      <symbol id="i-zap" viewBox="0 0 24 24"><path d="M13 2 3 14h7l-1 8 11-13h-7z" /></symbol>
    </svg>
  );
}

export function Icon({ name, className = "icon" }: { name: string; className?: string }) {
  return (
    <svg className={className} aria-hidden="true">
      <use href={`#${name}`} />
    </svg>
  );
}

export function StatusPill({ job }: { job: Pick<Job, "status"> }) {
  const label = STATUS_LABEL[job.status] || job.status;
  return (
    <span className={`status-pill is-${job.status}`}>
      {job.status === "running" && <Icon name="i-refresh" className="icon icon-xs spin" />}
      {job.status === "completed" && <Icon name="i-check" className="icon icon-xs" />}
      {job.status === "failed" && <Icon name="i-alert" className="icon icon-xs" />}
      {job.status === "queued" && <Icon name="i-clock" className="icon icon-xs" />}
      {job.status === "cancelled" && <Icon name="i-x" className="icon icon-xs" />}
      {label}
    </span>
  );
}

export function PlatformChip({ platform }: { platform: string }) {
  const meta = PLATFORM_LABEL[platform] || PLATFORM_LABEL.generic;
  return <span className={`platform-chip platform-${platform}`}>{meta.chip}</span>;
}

export function Spinner({ className = "icon icon-sm" }: { className?: string }) {
  return <Icon name="i-refresh" className={cx(className, "spin")} />;
}

export function EmptyState({
  icon = "i-tasks",
  title,
  children,
  actions,
}: {
  icon?: string;
  title: string;
  children?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Icon name={icon} /></div>
      <h3>{title}</h3>
      {children ? <p>{children}</p> : null}
      {actions ? <div className="empty-actions">{actions}</div> : null}
    </div>
  );
}

export function LoadingBlock({ label = "正在加载…" }: { label?: string }) {
  return (
    <div className="card skeleton-card" role="status" aria-live="polite">
      <span className="sr-only">{label}</span>
      <span className="skeleton-line short" />
      <span className="skeleton-line" />
      <span className="skeleton-line mid" />
      <span className="skeleton-line" />
    </div>
  );
}

// ---------------------------------------------------------------- toasts
interface ToastItem { id: number; text: string; kind: "success" | "error" | "info" }
interface ToastApi { push: (text: string, kind?: ToastItem["kind"]) => void }
const ToastContext = createContext<ToastApi>({ push: () => {} });
export function useToast(): ToastApi { return useContext(ToastContext); }

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const counter = useRef(0);
  const push = useCallback((text: string, kind: ToastItem["kind"] = "success") => {
    const id = ++counter.current;
    setItems((prev) => [...prev.slice(-3), { id, text, kind }]);
    window.setTimeout(() => setItems((prev) => prev.filter((t) => t.id !== id)), 4200);
  }, []);
  const api = useMemo(() => ({ push }), [push]);
  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className="toast-region" role="status" aria-live="polite" aria-atomic="true">
        {items.map((t) => (
          <div key={t.id} className="toast" data-kind={t.kind === "success" ? "success" : "info"}>
            {t.text}
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

// ---------------------------------------------------------------- small form controls
export function Switch({
  checked,
  onChange,
  label,
  disabled,
  id,
}: {
  checked: boolean;
  onChange?: (next: boolean) => void;
  label: string;
  disabled?: boolean;
  id?: string;
}) {
  return (
    <label className="switch" title={label}>
      <input
        id={id}
        type="checkbox"
        checked={checked}
        disabled={disabled}
        aria-label={label}
        onChange={(e) => onChange && onChange(e.target.checked)}
      />
      <span className="switch-track" aria-hidden="true" />
    </label>
  );
}

export function Segmented({
  options,
  value,
  onChange,
  label,
  disabled,
}: {
  options: Array<{ value: string; label: string; disabled?: boolean; title?: string }>;
  value: string;
  onChange: (value: string) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <div className={cx("segmented", disabled && "is-disabled")} role="group" aria-label={label}>
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            className={cx(active && "is-active")}
            aria-pressed={active}
            disabled={disabled || opt.disabled}
            title={opt.title}
            onClick={() => onChange(opt.value)}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export function CopyButton({ text, label = "复制", className = "btn btn-ghost btn-sm", toastLabel = "已复制到剪贴板" }: { text: string; label?: string; className?: string; toastLabel?: string }) {
  const toast = useToast();
  const [copied, setCopied] = useState(false);
  const onCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
      toast.push(toastLabel);
    } catch {
      toast.push("复制失败：浏览器未允许访问剪贴板", "error");
    }
  };
  return (
    <button type="button" className={className} onClick={onCopy}>
      <Icon name={copied ? "i-check" : "i-copy"} className="icon icon-sm" />
      {label}
    </button>
  );
}

/**
 * Tabbable elements inside a dialog.  Deliberately *not* `[href]` on any
 * namespace: that also matches SVG `<use href="#icon">` sprite references,
 * which are not focusable and used to end the trap list after the submit
 * button (audit F-UI-01: Tab then escaped to <body>).
 */
export const DIALOG_FOCUSABLE_SELECTOR = [
  "a[href]",
  "area[href]",
  "button:not([disabled])",
  'input:not([disabled]):not([type="hidden"])',
  "select:not([disabled])",
  "textarea:not([disabled])",
  "summary",
  '[contenteditable="true"]',
  '[tabindex]:not([tabindex="-1"])',
].join(", ");

/** True only for real, HTML-namespace, visible, enabled, keyboard-focusable controls. */
export function isTabbableElement(el: Element): el is HTMLElement {
  if (!(el instanceof HTMLElement)) return false; // SVGElement (<use>, <svg>, <a> in SVG) never qualifies
  if (el.namespaceURI !== "http://www.w3.org/1999/xhtml") return false;
  if (el.tabIndex < 0) return false;
  if (el.hasAttribute("disabled") || el.getAttribute("aria-hidden") === "true") return false;
  if (el.closest("svg")) return false;
  if (el.closest('[hidden], [aria-hidden="true"], [inert]')) return false;
  // Controls inside a collapsed <details> are not keyboard reachable (the summary itself is).
  const closedDetails = el.closest("details:not([open])");
  if (closedDetails && !(el.tagName === "SUMMARY" && el.parentElement === closedDetails)) return false;
  const style = window.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden") return false;
  return el.getClientRects().length > 0;
}

export function listDialogFocusables(root: HTMLElement): HTMLElement[] {
  return Array.from(root.querySelectorAll(DIALOG_FOCUSABLE_SELECTOR)).filter(isTabbableElement);
}

export function useDialogA11y(open: boolean, onClose: () => void, containerRef: React.RefObject<HTMLElement>) {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    if (!open) return;
    // Remember the control that opened the dialog so focus can be handed back
    // on close/Escape (WAI-ARIA Dialog pattern; audit F-UI-01).
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const root = containerRef.current;
      if (!root) return;
      const focusable = listDialogFocusables(root);
      if (!focusable.length) {
        event.preventDefault();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement instanceof Node ? document.activeElement : null;
      const inside = active !== null && root.contains(active);
      if (event.shiftKey) {
        if (!inside || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!inside || active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    // Capture phase: the trap must win over any other document-level Tab handler.
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      // Defer until after React has removed the dialog from the DOM, otherwise
      // the browser resets focus to <body> when the focused node disappears.
      window.setTimeout(() => {
        let target: HTMLElement | null = opener && opener.isConnected && opener !== document.body ? opener : null;
        if (!target) {
          // Opened via the "N" hotkey with nothing focused: fall back to the visible
          // "新建任务" trigger the user would expect to return to.
          const candidates = Array.from(document.querySelectorAll<HTMLElement>('[data-dialog-opener="new-task"]'));
          target = candidates.find((el) => el.getClientRects().length > 0 && window.getComputedStyle(el).display !== "none") || null;
        }
        if (target && target.isConnected) target.focus({ preventScroll: true });
      }, 0);
    };
  }, [open, containerRef]);
}

export function useHotkeys(handlers: { onSearch?: () => void; onNew?: () => void; enabled: boolean }) {
  const ref = useRef(handlers);
  ref.current = handlers;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!ref.current.enabled) return;
      const target = event.target as HTMLElement | null;
      const typing =
        !!target &&
        (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable);
      if (typing || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === "/" && ref.current.onSearch) {
        event.preventDefault();
        ref.current.onSearch();
      } else if (event.key.toLowerCase() === "n" && ref.current.onNew) {
        event.preventDefault();
        ref.current.onNew();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);
}

export { jobPlatform };
