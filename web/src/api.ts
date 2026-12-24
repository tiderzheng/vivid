// Thin typed fetch wrapper around the real Vivid HTTP API.
// No mock/demo data lives in the production bundle: every view reads these endpoints.

export class ApiError extends Error {
  code: string;
  status: number;
  details?: Record<string, unknown>;
  payload?: unknown;

  constructor(message: string, code: string, status: number, details?: Record<string, unknown>, payload?: unknown) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
    this.payload = payload;
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let payload: unknown = null;
  let text = "";
  try {
    text = await response.text();
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = null;
  }
  const p = payload as Record<string, unknown> | null;
  const err = p && typeof p.error === "object" && p.error ? (p.error as Record<string, unknown>) : null;
  const detail = p && typeof p.detail === "string" ? p.detail : null;
  const message =
    (err && typeof err.message === "string" && err.message) ||
    detail ||
    (typeof p?.message === "string" ? (p.message as string) : "") ||
    (text && !payload ? text.slice(0, 200) : "") ||
    `请求失败（HTTP ${response.status}）`;
  const code = (err && typeof err.code === "string" && err.code) || `http_${response.status}`;
  const details = err && typeof err.details === "object" && err.details ? (err.details as Record<string, unknown>) : undefined;
  return new ApiError(message, code, response.status, details, payload);
}

async function request<T>(method: string, url: string, body?: unknown, isForm = false): Promise<T> {
  const init: RequestInit = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    if (isForm) {
      init.body = body as FormData;
    } else {
      init.headers = { ...(init.headers as Record<string, string>), "Content-Type": "application/json" };
      init.body = JSON.stringify(body);
    }
  }
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError("无法连接到本机 Vivid 服务，请确认服务仍在运行。", "network_error", 0);
  }
  if (!response.ok) throw await parseError(response);
  const payload = (await response.json()) as Record<string, unknown>;
  // HTTP 200 responses may legitimately carry ok:false (validation results,
  // provider diagnostics, QR poll states); callers inspect `ok` themselves.
  return payload as T;
}

export const apiGet = <T,>(url: string): Promise<T> => request<T>("GET", url);
export const apiPost = <T,>(url: string, body: unknown = {}): Promise<T> => request<T>("POST", url, body);
export const apiPostForm = <T,>(url: string, form: FormData): Promise<T> => request<T>("POST", url, form, true);
export const apiPut = <T,>(url: string, body: unknown): Promise<T> => request<T>("PUT", url, body);
export const apiDelete = <T,>(url: string): Promise<T> => request<T>("DELETE", url);

export async function downloadPost(url: string, body: unknown, fallbackName: string): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("无法连接到本机 Vivid 服务，请确认服务仍在运行。", "network_error", 0);
  }
  if (!response.ok) throw await parseError(response);
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") || "";
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
  const name = match ? decodeURIComponent(match[1]) : fallbackName;
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 30_000);
}
