# Vivid 新版 Web UI（React + TypeScript + Vite SPA）

本文档面向使用或维护 Vivid Web 界面的人：如何启动/构建、新旧界面路径、页面能力、与真实 API 的对应关系、测试、打包与已知限制。

- 前端源码：`web/`
- 生产构建产物：`app/web_ui_dist/`（随仓库交付，由 FastAPI 托管）
- 前端托管与辅助路由：`app/web_ui_static.py`、`app/web_ui/__init__.py`；路由注册在 `app/web.py`
- 设计令牌：`web/src/tokens.css`；界面源码：`web/src/`
- 模型配置：`vivid-model-config/2`，示例见 `configs/models/catalog.example.json`

---

## 1. 启动与路径

```powershell
# Windows（脚本内部使用 .venv 的 uvicorn）
.\scripts\run_web_ui.ps1
# 或
.venv\Scripts\python.exe -m uvicorn app.web:app --host 127.0.0.1 --port 8765
```

```bash
# Linux / macOS
./scripts/run_web_ui.sh
```

| 路径 | 内容 |
|---|---|
| `/` | **新版 SPA**（默认入口）。直接访问 `/tasks`、`/tasks/<job_id>?tab=overview\|transcript\|calibration\|artifacts\|events`、`/settings/providers\|models\|transcribe\|accounts\|storage` 都会返回同一 `index.html`，由前端路由接管 |
| `/assets/*` | 新版 SPA 的构建资源（`StaticFiles`，来源 `app/web_ui_dist/assets/`） |
| `/legacy` | **旧版单页界面**（`app/web.py::_render_index()`，保留全部旧功能与高级表单；旧测试与旧脚本使用它来验证旧 UI 标记） |
| `/api/*`、`/files` | 与旧版相同的后端 API（详见 §3） |

运行**不需要 Node.js**：`app/web_ui_dist/` 已包含构建好的 HTML/JS/CSS，只依赖已安装的 FastAPI/uvicorn。若 `app/web_ui_dist/` 缺失，`/` 会回退到旧版页面（`spa_index_response()` 返回 503 的说明页仅在直接调用该函数或无回退路径时出现；`app/web.py` 的 `/` 在缺少构建时直接返回旧版 `_render_index()`）。

任务、历史与设置是**旧版与新版共用的同一份后端状态**（`data/web_ui/jobs.json`、`configs/` 等）；在旧版里创建的任务在新版中同样可见，反之亦然。

### 1.1 访问边界：Host 允许列表（DNS rebinding 防护）

`app/web.py::WriteOriginGuardMiddleware` 在 ASGI 层先校验每个 HTTP 请求（**读与写都校验**：SPA 页面、静态资源、`/api/*`、`/files`、`/legacy`、文档等）的 `Host` 头主机名，再做同源写校验：

- 默认只允许回环主机名：`127.0.0.1`、`localhost`、`::1`（任意端口，大小写不敏感，`localhost.` 之类的尾点写法也接受）；默认策略下浏览器访问 `http://127.0.0.1:8765` / `http://localhost:8765` 不受影响。
- 需通过其它名字访问（如 `uvicorn --host 192.0.2.50`、局域网主机名、反向代理域名）时显式配置 `VIVID_WEB_ALLOWED_HOSTS`（逗号分隔）：`example.test`、`example.test:8765`（端口忽略）、`*.lan.test`（仅匹配子域，不匹配 `lan.test` 自身）；也接受带 scheme 的写法（只取主机名）。`VIVID_WEB_HOST` / `VIVID_WEB_UI_HOST`（监听主机别名）里的主机名同样计入。通配绑定地址 `0.0.0.0` / `::` **不会**放开任意 Host，只表示字面量 `0.0.0.0` / `::` 可作 Host；要开放请逐一列出名字。
- 非允许 Host → `403`，JSON `{"ok": false, "detail": "the Host header is not allowed: …", "error": {"code": "host_not_allowed", …}}`；`Host` 缺失、重复、或格式非法（`evil@127.0.0.1`、`127.0.0.1:8765:99`、`127.0.0.1:8765.evil.example` 等）→ `400` `host_header_invalid`。`Host: 127.0.0.1.evil.example`、`localhost.evil.example`、`127.0.0.2`、`testserver` 等一律拒绝。
- 这样 DNS rebinding（攻击者域名先解析到攻击者服务器、TTL 过期后改解析到 `127.0.0.1`，浏览器就会带上 `Host: evil.example:8765` 且 `Origin: http://evil.example:8765`）在 Host 校验处即被拒绝，不会再被同源写校验当作「同源」。
- 同源写校验保持不变：`Host` 与 `Origin` 主机名/端口/协议必须一致；跨源 `Origin`/`Referer`/`Sec-Fetch-Site: cross-site`、`Origin: null`、任何 `text/plain` 写 → `403 cross_origin_write_forbidden` / `text_plain_write_forbidden`；无来源头的本机非浏览器客户端（curl、CLI、MCP、测试用 `TestClient`）在 Host 合法的前提下照常工作。
- 开发服务器：`Vite`（`http://127.0.0.1:5173` / `http://localhost:5173`）的 Origin 在 **Host 为回环主机名时**仍被接受（见 `web/vite.config.ts` 代理 `/api` → `127.0.0.1:8765`）；若 Vite 背后是配置过的非回环 Host，则走正常的同源规则。回环 Host + `Origin: http://127.0.0.1:5173` 的写请求保持可用；`Host: evil.example` 即使带 5173 的 Origin 也返回 `403 host_not_allowed`。
- 自动化测试：Starlette `TestClient` 固定发送 `Host: testserver`，因此 `tests/conftest.py` 在测试进程内 `os.environ.setdefault("VIVID_WEB_ALLOWED_HOSTS", "testserver")`；真实 uvicorn 进程（含各 `LiveServer` / 浏览器测试）访问 `127.0.0.1:<随机端口>` 走回环分支。产品默认不受影响（`test_host_allowlist_…` 在删除该环境变量后确认 `Host: testserver` 被拒）。
- 回归：`tests/test_security_hardening.py::test_host_allowlist_blocks_dns_rebinding_and_keeps_loopback_dev_and_configured_hosts` 用原始 HTTP/1.1（`http.client` 自定义 `Host` 头 + 原始 socket 的重复/缺失 Host）对真实 uvicorn 验证：回环三种写法读/写成功（表单、JSON selection、job 提交）；`Host=Origin=evil.example:<port>` 的 GET（bootstrap/jobs/catalog/files/SPA/legacy）与 POST 表单/JSON/multipart、PUT catalog、PUT/DELETE secret、open-folder 全部 403 且 catalog 版本、selection、任务数、uploads、preferences、目标目录均无变化；伪造主机名形态与格式非法值分别 403/400；`VIVID_WEB_ALLOWED_HOSTS` 配置的主机（含 `*.suffix` 通配）可用且只能与自身同源写，配置主机之间互不视为同源；`VIVID_WEB_HOST` 别名生效而 `0.0.0.0`/`::` 不放开任意 Host；Vite 5173 Origin 在回环 Host 下保持可用。

---

## 2. 构建前端

需要 Node.js 18+（本仓库用 Node 22.20 / npm 10.9 验证）。锁文件：`web/package-lock.json`（npm）。

```powershell
# 仓库根目录
.\scripts\build_web_ui.ps1 -Install   # npm ci（缺 node_modules 时）+ npm run build
.\scripts\build_web_ui.ps1            # 已有 node_modules 时只 build
.\scripts\build_web_ui.ps1 -CheckOnly # 只检查构建产物是否存在
```

```bash
./scripts/build_web_ui.sh --install
```

或直接：

```powershell
npm --prefix web ci
npm --prefix web run build     # = tsc --noEmit && vite build → ../app/web_ui_dist
```

开发模式（热更新，Vite 5173 代理 `/api`、`/files` 到 `http://127.0.0.1:8765`）：

```powershell
.venv\Scripts\python.exe -m uvicorn app.web:app --host 127.0.0.1 --port 8765   # 终端 1
npm --prefix web run dev                                                         # 终端 2
```

`web/` 结构：

```text
web/
  package.json / package-lock.json / tsconfig.json / vite.config.ts / index.html
  src/
    main.tsx            入口（引入 tokens.css / styles.css / ui-extra.css）
    App.tsx             shell、路由（history API）、主题、快捷键、bootstrap 轮询
    api.ts              统一 fetch 封装（ApiError 携带 code/status/details）
    types.ts            后端数据结构（Job / JobEvent / CatalogView ...）
    utils.ts            状态/阶段中文标签、时间与字节格式化、降级汇总
    tokens.css          设计令牌（暗色默认 + 浅色覆盖）
    styles.css          组件与响应式样式
    ui-extra.css        SPA 新增组件样式（角色卡片、模型编辑器、批量条等）
    components/ui.tsx   图标 sprite、状态胶囊、空态/骨架、Toast、Switch、Segmented、对话框焦点陷阱、快捷键
    views/TasksView.tsx       任务列表、筛选/搜索/分页/批量导出、详情与五标签
    views/NewTaskSheet.tsx    新建任务抽屉（多行 URL 解析、上传、预设、AI 覆盖、高级选项）
    views/SettingsView.tsx    设置 shell、AI 服务（旧 Provider 偏好 + 目录概览）、转写与 OCR、账号与来源（B 站登录）、存储与输出
    views/ModelsPanel.tsx     角色选择 / 推理等级与 wire / 预算预览 / 诊断测试 / 服务与模型目录编辑器 / 凭据（只写密钥）
```

样式全部引用 `tokens.css` 的 CSS 变量（颜色、间距、字体、圆角、阴影）；无外部字体或 CDN 资源（构建产物内不出现外部 `src`/`href`，无 `fonts.googleapis.com` 等依赖）。

---

## 3. 页面能力与真实 API 对照

页面所有数据都来自下列真实 HTTP API，**没有任何演示数据**；离线测试使用进程内 fake pipeline runner 生成真实工件与任务记录。

| 页面能力 | API | 说明 |
|---|---|---|
| 启动数据（默认模型、转写模型、选项、统计、模型目录摘要） | `GET /api/ui/bootstrap` | 新增（`app/web.py`）。复用旧 `/api/bootstrap` 的 defaults/options，但**移除所有密钥字段**（`summary_api_key`、`vision_api_key`、`bili_cookie`、`sessdata`、`siliconflow_api_key`、`dashscope_api_key`），只保留布尔/掩码信息 |
| 任务列表、搜索、状态筛选、排序、分页、统计 | `GET /api/ui/jobs?q=&filter=all\|active\|done\|attention\|queued\|running\|completed\|failed\|cancelled&sort=created\|updated&page=&page_size=` | 新增（`app/web.py`）。复用 `WebJobManager.query_jobs`（新增可选 `status_filter`/`sort`）；`attention` = 失败任务 + 已降级完成的任务；`stats` 追加 `attention`。400=非法 filter/sort，422=分页越界 |
| 新建任务（多 URL、本地文件上传、选项） | `POST /api/jobs`（multipart/form-data） | 既有接口。字段：`source`（多行 URL，按行去重拆分）、`media_file`（上传；仅接受 `app/constants.py::MEDIA_EXTS` 的媒体扩展名：mp4/mkv/mov/webm/avi/flv/m4v/mp3/wav/m4a/flac/aac/ogg，要求文件 >0 字节；其它扩展名、0 字节文件、HTML/SVG/XML/JS/CSS 等主动内容（含伪装成媒体扩展名的 HTML/SVG 内容嗅探）一律 400 并给出明确中文错误，不创建任务、不残留临时上传；上限由 `VIVID_WEB_UPLOAD_MAX_BYTES` 控制，默认 256 MiB，超限 413 并清理半成品；前端文件选择与拖拽走同一校验 `validateUploadFile`，错误显示在 `#file-error`（`role=alert`）且禁用提交）、`output_format`（`transcript`/`summary`/`both`）、`project_name`、`data_dir`、`keep_files`、`whisper_model`、`acquisition_mode`、`transcription_backend`、`vision_backend`、`language`、`summary_model_ref`、`summary_reasoning`、`llm_max_chars` 等。返回 `{job, jobs, batch:{count}}` |
| 任务详情 + 实时进度/事件 | `GET /api/jobs/{id}`；`GET /api/jobs/{id}/events`（SSE，`event: job` 快照；终态后服务器关闭流） | 既有接口。任务处于 queued/running 时 SPA 订阅 SSE，并同时每 2.5s 轮询 `/api/jobs/{id}` 作为回退；列表每 2.5s 轮询 `/api/ui/jobs` |
| 取消任务 | `POST /api/jobs/{id}/cancel` | 既有接口。运行中/排队中可取消；终态重复取消返回 409（界面给出错误 toast） |
| 重试任务 | `POST /api/jobs/{id}/retry`（JSON `{}`） | 既有接口。新建一个从头执行的任务；失败/取消/完成（含降级）任务均显示重试入口 |
| 从检查点续跑 | `POST /api/jobs/{id}/continue`（form `resume_stage=transcription\|summarize\|render\|artifacts\|...`，来自 `available_resume_stages`） | 既有接口。失败卡片内的下拉框列出 `available_resume_stages`，默认 `suggested_resume_stage`；非法阶段 400 |
| 删除任务 | `DELETE /api/jobs/{id}?delete_files=false\|true` | 既有接口。详情头部「删除」内联确认，可选「同时删除最终输出文件（workdir / 工件）」。**内部临时副本（`data/web_ui/workers/<job_id>/`、上传输入副本 `data/web_ui/uploads/<uuid>-<name>`）无论 `delete_files` 取值都会在删除任务时清理**；`delete_files=false` 仅保留最终输出 workdir/工件，`delete_files=true` 连同最终输出一并删除且不可恢复。详见 §3.1 |
| 批量导出 ZIP | `POST /api/jobs/export`（JSON `{job_ids:[...]}`）→ `application/zip` | 既有接口。任务卡片复选框 + 「全选本页」+ 批量条「导出所选（ZIP）」；浏览器用 blob 下载 |
| 任务工件列表 | `GET /api/ui/jobs/{id}/artifacts` | 新增（`app/web_ui/__init__.py`）。返回 `{job_id, workdir, artifacts:[{name, kind, path, relative_path, media_type, exists, bytes, text}]}`；只列出解析后仍位于任务 `workdir` 内的文件/目录（越界、软链接逃逸一律忽略） |
| 工件文本预览 | `GET /api/ui/jobs/{id}/artifacts/{name}/preview?max_bytes=200000` | 新增。仅 UTF-8 文本；按字节上限读取，若截断落在多字节字符中间会自动退回到完整字符边界（不会误报非文本）；二进制 415 `artifact_not_text`、目录 400 `artifact_not_file`、缺失 404 `artifact_not_found`、越界 404 |
| 工件下载 | `GET /api/ui/jobs/{id}/artifacts/{name}/download` | 新增。任意类型文件（二进制/目录中的文件）下载，携带正确的 `Content-Type` 与文件名 |
| 打开输出目录 | `POST /api/open-folder?path=<job.workdir>` | 既有接口（限制在 `data_dir` 内） |
| 摘要 / 逐字稿 / 校准 / 日志渲染 | 直接读取 `GET /api/jobs/{id}` 的 `job.result` 与 `job.events` | `result.summary`（`overview/core_points/controversies/action_suggestions/playful_comment/provider/degradation`）、`result.transcript`（`text/timeline/segments`）、`result.calibration`（`cn_text/en_text/provider/degradation`）；缺失字段时给出明确的空态/旧结果提示（legacy 的 `degradation.legacy=true` 会被展示为「旧结果缺少结构化元数据」） |
| 模型目录读取 | `GET /api/models/catalog` | 既有 W4 接口。提供 `providers/models/selected/selected/revision/validation/resolved` |
| 角色选择保存 | `POST /api/models/selection` `{role, selection:{model, reasoning, fallbacks?}, expected_revision}` | 既有 W4 接口。`selection:null` 清空（校准可恢复为继承摘要）；409 revision 冲突、400 字段级校验错误（`error.details.issues[].path`，如 `selected.summary.reasoning`） |
| 预算/推理 wire 预览 | `GET /api/ui/models/resolve/{role}?llm_max_chars=&reasoning=&model=` | 新增薄适配（`app/web_ui/__init__.py`），内部调用 W1/W4 的 `models_resolve_payload`。用于设置页在不保存的情况下预览「单次输入上限 / 推理等级 / 模型」变化后的 `budget`（`effective_char_budget`、`map_note_cap_chars`、`request_max_tokens`、`request_timeout_seconds` 等）与 `reasoning.wire`。不写入目录。退出码：400 非法参数/角色，404 无可用选择 |
| 目录校验 | `POST /api/models/catalog/validate` `{catalog, strict:true}` | 既有 W4 接口。返回 `validation.errors/warnings`（含 `path`）与 `preview.resolved`；SPA 把 issue 按 `providers[i]...` / `selected.<role>...` 路径展示在对应字段与角色卡片上 |
| 目录保存 | `PUT /api/models/catalog` `{catalog, expected_revision}` | 既有 W4 接口。严格校验 + 原子写 + revision+1；非法字段路径与 409 冲突都会回显在页面；密钥字段被 `secret_field_forbidden` 拒绝且不回显值 |
| 凭据状态 / 只写密钥 | `GET /api/models/providers/{id}/credential-status`、`PUT .../secret` `{api_key}`、`DELETE .../secret` | 既有 W4 接口。界面只显示「已配置/未配置 + 来源（env / secret_store / dsh_credentials）+ 环境变量名」，从不回显密钥；写入要求该服务在草稿与已保存目录中的 `credential_sources` 含 `secret_store` |
| 连接诊断 | `POST /api/models/diagnostics` `{purpose:"summary"\|"vision", model_ref, reasoning, timeout_seconds, api_key?}` | 既有 W4 接口。返回 `{ok, latency_ms, model_ref, protocol, reasoning, http_status, error?}`；`api_key` 仅用于本次请求、不保存不回显；失败也以 HTTP 200 + `ok:false` 返回并由界面显示错误码/消息 |
| 旧版摘要 Provider 偏好（AI 服务页） | `GET/POST /api/preferences/summary-providers`、`POST .../select`、`DELETE .../{id}` | 既有接口。可添加/编辑/删除/设为默认旧版 Provider；密钥只写且不回显；当目录有匹配的 (base_url, model) 时设置默认会同步目录选择（W4 bridge） |
| 默认输出目录 | `POST /api/preferences/output-dir`（form `data_dir`） | 既有接口。存储与输出页「设为默认目录」 |
| Bilibili 登录 | `POST /api/bilibili/auth/qrcode`、`GET /api/bilibili/auth/poll?qrcode_key=`、`GET /api/bilibili/auth/status`、`POST /api/bilibili/auth/logout` | 既有接口。账号与来源页显示登录态、生成二维码 SVG 并每 2s 轮询；扫码成功后自动刷新状态；支持注销；手工 Cookie 等高级项在 `/legacy` 或环境变量中提供 |
| 任务列表与旧 API 兼容 | `GET /api/jobs`（原分页/搜索）、`GET /api/bootstrap`、`/api/health` 等 | 全部保持原行为不变 |

### 3.1 删除任务的清理语义

Web 任务（子进程 worker，`python -m app.web_worker`）在 `data/web_ui/workers/<job_id>/` 写有 `input.json`（worker 读后即删）、`events.jsonl`、`result.json`（**完整结果副本：含逐字稿、摘要、渲染文本**）、`stdout.log`、`stderr.log`；上传的本地媒体在 `data/web_ui/uploads/<uuid>-<name>` 保存一份**临时副本**（用户原始文件不会被改动或删除）。这两类都属于**产品内部临时数据**，不是用户输出。`DELETE /api/jobs/{job_id}` 的语义（`app/web.py::WebJobManager.delete`）：

| `delete_files` | 任务历史记录 | 内部 worker 目录 `data/web_ui/workers/<job_id>/` | 上传输入副本 `data/web_ui/uploads/<uuid>-<name>` | 最终输出 `workdir/artifacts`（用户输出） |
|---|---|---|---|---|
| `false`（SPA 默认「仅删除历史」） | 删除（随后 `GET` 为 404） | **删除** | **删除** | **保留**（含全部工件；用户仍可到原输出目录查看） |
| `true`（勾选「同时删除最终输出文件」） | 删除（404） | **删除** | **删除** | **删除**（整个 `workdir`，不可恢复） |

实现要点：
- 成功完成分支：`_run_job_subprocess` 在写 `status=completed` 时把 `worker_dir` 追加进 `record.data_paths`（`_job_data_paths_from_result_payload(..., worker_dir=worker_dir)`）。此前成功分支用结果 `files` + 上传路径覆盖 `data_paths`，把 `preparing` 事件记下的 `worker_dir` 丢掉，导致 `delete_files=true` 后成功任务仍遗留 `result.json`；失败分支从未覆盖所以原本能删，现已一致。
- 无论 `delete_files` 取值，`WebJobManager.delete` 在移除记录后都调用 `_delete_job_internal_copies`：`_delete_job_worker_dir` 删除 `data_dir/web_ui/workers/<job_id>`（即使旧记录 `data_paths` 未含它也会按 `job_id` 清理），`_delete_job_uploaded_copy` 仅删除**该记录 `data_paths` 列出的**、位于 `data_dir/web_ui/uploads` 下的直属文件（上传副本）。用户本地的原始素材（库文件/视频路径）、其它任务的 worker 目录与上传副本、以及 `delete_files=false` 时的最终输出目录都不会被触碰。
- 路径边界沿用 `_is_safe_job_delete_path`（必须位于 `data_dir` 内、不能是 `data_dir` 或 `uploads` 根目录本身）与 `_job_worker_dir_path`（`job_id` 仅允许 `[A-Za-z0-9_-]{1,64}`，且必须恰为 `web_ui/workers` 的直属子目录）；正在运行的任务仍不可删除（409），不存在的任务仍 404。
- SPA 文案：删除确认框说明「输出目录中的工件文件会保留；上传输入副本与运行临时文件（worker 目录）会一并清理」（未勾选）或「同时删除输出目录中的工件文件（workdir）、上传输入副本与运行临时文件，此操作不可恢复」（已勾选）；复选框为「同时删除最终输出文件（workdir / 工件）」。旧版 `/legacy` 的删除按钮始终走 `delete_files=true`，文案不变。
- 回归：`tests/test_security_hardening.py::test_delete_removes_internal_worker_scratch_and_upload_copy_but_keeps_outputs_per_delete_files` 用**真实子进程** worker（`tmp_path` 内 `app` shadow 副本 + 离线 shim runner，无网络/模型）跑成功与失败任务：成功 + `delete_files=true` → worker 目录、workdir 与上传副本全部删除，`data_dir` 内 transcript/summary canary 扫描为 0，`GET` 404，且另一任务的 worker 目录/上传副本/记录不受影响；失败 + `delete_files=true` 同样清理；成功 + `delete_files=false` → worker 目录与上传副本删除、历史 404，但 `workdir/artifacts` 保留且内容完整（canary 只存在于该 workdir 下）；重复删除不存在任务仍 404 且不触碰保留的输出。回归测试前后真实 `configs/web_ui/preferences.json`、`configs/models/catalog*.json` 仍由 autouse SHA-256 fixture 保护。

> 密钥安全：`/api/ui/bootstrap` 不含任何密钥值；`/api/models/*` 只在保存时返回掩码/布尔与来源；`/api/preferences/summary-providers` 只给 `has_api_key`；`/api/ui/jobs*` 返回的 `job.request` 已由既有 `_public_request` 去除敏感键。测试中注入的哨兵密钥值断言不出现在任何响应体、页面内容或临时目录之外的文件中。

---

## 4. 界面设计与交互摘要

- **主题**：首次访问跟随系统 `prefers-color-scheme`（浅色系统得到浅色主题、深色系统得到深色主题，且不写 `localStorage`；系统切换时实时跟随）；用户点击左下角 / 底栏的主题按钮后视为显式选择：写入 `localStorage["vivid-theme"]`，此后即使系统主题变化或刷新页面也以持久化选择为准。`web/index.html` 的预绘制内联脚本在首帧前解析同一规则（避免闪白/闪黑），`App.tsx` 负责之后的状态同步；`<meta name="color-scheme">` 跟随。
- **信息架构**：左侧导航（新建任务 `N`、任务、设置、旧版界面、主题），顶栏面包屑 + 全局搜索（`/` 聚焦）+ 新建任务；任务页 = 状态筛选胶囊（计数）+ 排序 + 任务列表（状态/平台/时间/标题/元信息/进度/失败或降级提示/选择框）+ 详情（头部操作 + 状态提示区 + 五标签）。
- **五标签按状态可用**：任务运行中显示进度英雄区（阶段、百分比、五段步骤条）与「实时更新中」日志；排队中显示队列位置；失败显示失败卡（原因、`error_code`、检查点与续跑阶段选择器）；降级完成显示「降级生成」标签与警告条（已处理块数、原因码、策略）；已取消显示计费边界说明。
- **降级透明**：读取 `summary.degradation`（t5 结构）与 `calibration.degradation`；`coverage.chunks_used/chunks_total`、`strategy`、`reasons[].code`、`provider_fallback`、`legacy` 全部在界面显示；降级任务卡片也直接提示「摘要降级：…」。
- **逐字稿**：搜索框实时过滤分段并显示「匹配 x / N 段」；点击分段高亮并更新「已定位到 mm:ss」；时间轴不可用时显示原因与无分段全文，不伪造时间戳。
- **工件**：列表展示真实 `bytes/relative_path/text`；文本点击后调 preview 接口显示；图片/目录给出说明与下载/打开输出目录入口。
- **模型设置**：三张角色卡片（摘要 / 校准 / 画面识别），每张含模型下拉（来自目录全部 enabled 模型）、推理等级下拉（该模型 `available_levels`）、生效解析（模型、协议、选择来源、凭据、上下文/输出、输入模态、wire JSON）、预算预览（可改单次输入上限并刷新，含 9 项预算数字）、诊断测试（超时、临时 key、测试连接并展示结果）。
- **服务与模型目录**：每个服务一卡片（ID、名称、协议、Base URL、API Path、Key 环境变量名、凭据来源顺序、DSH 引用、compat）；每个模型可展开编辑（ID、显示名、上下文窗口、max_output_tokens、输入模态复选框、模型 compat、默认推理等级、六个等级 off/low/medium/high/xhigh/max 的启用开关 + wire JSON + budget_tokens）；校验/保存/放弃/重新载入；校验错误在字段下方与顶部问题列表展示，并带 JSON 路径。顶部有「目录校验通过 / N 个校验错误」状态、revision 与 dirty 提示。
- **响应式**：≥1100px 双栏 + 210px 侧栏；≤1024px（`data-view=detail/dashboard` 切换列表/详情）；≤720px 底部固定导航 + 全屏抽屉 + 单列设置；浏览器测试在 390×844 断言任务列表、详情、新建任务抽屉、模型设置均无横向溢出。任务列表是显式的 `grid-template-columns: minmax(0, 1fr)` 轨道，`.task-row/.task-card/.task-card-top/.task-title/.task-stage` 均为 `min-width: 0` + `max-width: 100%`，卡片与详情容器 `overflow-wrap: anywhere`：任意超长无空格标题、错误文本或摘要只会在卡片/详情内部换行或省略，不会撑宽列表列、覆盖详情列或拦截 Tabs 点击。
- **移动端触控目标**：≤720px 时按钮（`.btn`/`.btn-sm`/详情操作/提示操作）、图标按钮、筛选胶囊、Tabs、选择框/输入框、排序与分页下拉、分段控件、底栏导航、主题切换、复选框与单选框均达到至少 44×44 px（复选框/单选框为 44px 透明命中框 + 内联 SVG 勾选图形，开关为 44px 命中框包住 40×24 轨道）；「旧版界面」链接在手机上收进设置页（存储与输出）与 `/legacy` 直达。
- **无障碍**：新建任务抽屉实现 WAI-ARIA Dialog 键盘模式：可聚焦集合只含真正的 HTML 可交互控件（`a[href]`、`area[href]`、`button:not([disabled])`、非 hidden 的 `input/select/textarea`、`summary`、`[contenteditable]`、`[tabindex]:not([tabindex="-1"])`，并排除 SVG `<use href>`、`aria-hidden`、`inert`、不可见或 `tabindex<0` 的元素），Tab 在最后（提交）→ 首个（关闭）循环、Shift+Tab 反向循环，焦点永远不会落到 `BODY`；Esc 或关闭后焦点归还给打开抽屉的按钮（底栏/顶栏「新建任务」；用 `N` 快捷键且无聚焦元素时归还给可见的「新建任务」触发按钮）。任务列表与详情同样使用真实的 `button`/语义标签，超长文本按文本渲染（React 转义），不会被当作 HTML/SVG 执行。以及：跳过链接、地标（aside/nav/main/header/section/article）、标签页 `role=tablist/tab/tabpanel` + roving tabindex + 方向键/Home/End、筛选 `aria-pressed`、任务卡 `aria-current`、进度条 `role=progressbar`、抽屉 `role=dialog aria-modal` + 焦点陷阱 + Esc 关闭 + 焦点返回、Toast `role=status aria-live=polite`、装饰图标 `aria-hidden`、`prefers-reduced-motion` 关闭动效、可见 `:focus-visible` 轮廓。
- **文案**：全中文界面；失败/降级/取消/空态/排队均给出「发生了什么 + 下一步」；技术错误码作为辅助信息保留（如 `pipeline_failed`、`summary_provider_partial`）。

---

## 5. 测试

| 测试文件 | 覆盖 |
|---|---|
| `tests/test_ui_fixes.py` | 真实浏览器回归：抽屉焦点陷阱 Tab/Shift+Tab 循环 + Esc/关闭按钮/快捷键后的 opener 焦点归还（且不含 SVG `<use href>`）；超长无空格标题/错误文本在 360/390/1280/1440/1920 视口下无整页横向溢出、无列重叠、卡片不出列、Tabs 命中测试与真实点击可用；首次访问跟随 `prefers-color-scheme`（浅/深）且不写存储、系统切换实时跟随、显式切换后持久化优先、双主题令牌/状态色与画布色；浏览器选择/拖拽 + 后端 API 拒绝不支持的扩展名与 0 字节文件（明确中文错误、不建任务、无残留上传），合法 mp4/wav 可提交；390×844 任务列表/抽屉/详情所有可见 button/link/tab/select/checkbox/radio ≥44×44（含标签命中区实测点击）；构建产物/源码/锁文件一致性静态断言。 |
| `tests/test_security_hardening.py` | 真实浏览器 + API 安全回归：Host/Origin 校验、XSS、上传限制、路径边界、密钥脱敏与删除清理等。 |
| `tests/test_ui_models.py` | 7 个 API 级测试：静态托管（`/` 是 SPA、assets 存在、无外部/CDN 引用、SPA fallback、API 名称空间 404、`/legacy` 旧页面完整）；`/api/ui/bootstrap` 不含密钥；`/api/ui/jobs` 筛选/搜索/排序/分页/统计；`/api/ui/jobs/{id}/artifacts` 列表/预览（含多字节 UTF-8 边界）/下载/越界与错误码；提交（多 URL、上传、选项、失败→续跑、重试、取消、删除、ZIP 导出）；`/api/models/*` 与 `/api/ui/models/resolve`（选择、409、字段级错误、校验、保存、密钥只写、诊断、不泄漏哨兵密钥）；`web_ui_static` 缺构建页 |
| `tests/test_ui_browser.py` | 1 个真实浏览器端到端测试：进程内 uvicorn 启动真实服务 + 已安装 Chromium（Playwright）走完列表自动选中、五标签、逐字稿搜索/定位、工件预览与下载链接、降级诊断、失败续跑（新子任务继承 workdir 且跳过已完成的转写阶段）、新建任务抽屉（多 URL 解析/无效行/批量提交/空提交禁用）、`/` 快捷键搜索、主题切换持久化、设置 › 模型（角色卡片、预算刷新、模型展开、非法值校验失败、修正后校验通过、保存 revision+1 落盘到临时 repo、刷新保持、只写密钥保存/删除且页面无回显）、旧 Provider 添加、转写页、账号页、默认输出目录修改、390×844 移动端无溢出与列表/详情切换、`/legacy` 可访问；并断言无未捕获 `pageerror` 与 console error |
| `tests/test_web_ui.py` | 既有 65 个测试：根 `/` 的断言更新为 SPA shell；依赖旧内联页面的 3 个测试改读 `/legacy`（旧 UI 与旧 API 行为不变） |

测试隔离（重要）：`tests/test_ui_models.py` 与 `tests/test_ui_browser.py` 的每个测试都在 `tmp_path` 下构建独立 `Settings`（独立 `data_dir` 与 `repo_root`，临时 `configs/models/catalog.json` 由示例复制），并**同时** monkeypatch `app.web.load_settings` 与 `app.web_models.load_settings`。一个自动使用的 fixture 在测试前后对真实仓库的 `configs/web_ui/preferences.json`、`configs/models/catalog.json`、`configs/models/catalog.example.json` 取 SHA-256，若发生变化即失败。所有密钥写入与目录保存只落在临时 repo。浏览器测试中 Playwright 的临时目录被指向 `tmp_path/pw-tmp`（本机 `%TEMP%` 受限）。

运行：

```powershell
.venv\Scripts\python.exe -m pytest tests/test_ui_models.py tests/test_ui_browser.py tests/test_web_ui.py -q
.venv\Scripts\python.exe -m pytest -q -rs
```

浏览器说明：测试优先从 `PLAYWRIGHT_BROWSERS_PATH` / `%LOCALAPPDATA%\ms-playwright` / `~/.cache/ms-playwright` 查找已安装的 Chromium（本机 Python Playwright 1.65.2 期望 chromium-1255，但缓存中已有 1217，故直接使用本机已有可执行文件）；若找不到可执行文件则回退 `p.chromium.launch()`，仍不可用则 `pytest.skip`（环境性）。不下载浏览器、不访问外网、不调用真实模型。

---

## 6. 打包（PyInstaller）

`Vivid.spec` 的 `datas` 已加入 `(app/web_ui_dist → app/web_ui_dist)`；`app/web_ui_static.py` 在冻结环境中依次检查 `sys._MEIPASS/app/web_ui_dist`、可执行文件目录及其 `_internal/` 下的 `app/web_ui_dist`。`pyproject.toml` 增加 `[tool.setuptools.package-data]` 让 `app/web_ui_dist/*.html` 与 `assets/*` 随包安装。

构建 exe 前先确认 `app/web_ui_dist/index.html` 存在（`scripts/build_web_ui.ps1 -CheckOnly`），然后 `scripts/build_exe.ps1`。**未在本次任务中实际运行 PyInstaller**（见 REPORT 的未核实边界），打包路径为按现行 spec 与冻结路径解析逻辑的设计连接。

---

## 7. 已知限制与边界

1. **旧版保存表单的 AI 连接字段未进入新 SPA**：新任务抽屉默认使用全局模型目录选择（`summary_model_ref/summary_reasoning/llm_max_chars` 覆盖）；「自定义 Provider / API Base / API Key」的旧式逐任务字段仍只在 `/legacy` 中。全局 Provider 与模型管理使用新版模型目录（「模型与上下文」）与旧版 Provider 偏好（「AI 服务」）。
2. **SSE 是快照流**：`GET /api/jobs/{id}/events` 推送 job 快照并在终态关闭；浏览器断开后由 EventSource 自动重连，另有 2.5s 轮询兜底。进度值来自后端阶段映射（`progress` 是提示值，以 stage/status 为准）。
3. **续跑阶段集合**来自 `available_resume_stages`（检查点推导）；不同任务的可用阶段可能不同。界面下拉框只列后端给出的可用阶段。
4. **Bilibili 二维码**由既有 `generate_bili_qrcode()` 生成（需要本机可访问 Bilibili 接口）；离线/受限网络下生成会失败并显示错误。手工 Cookie 输入不在新 SPA 中（旧版保留）。
5. **逐字稿点击定位只做高亮与时间提示**，未接视频播放器（无媒体流/Range API）。
6. **`/api/ui/models/resolve/{role}` 是新增的 UI 适配端点**：W4 的 `GET /api/models/resolved/{role}?llm_max_chars=` 直接把 query 字符串传给要求 int 的 `_llm_max_chars`，实际返回 400 `invalid_request`（本次只读发现，未改 `app/web_models.py`，留给其维护者）；因此适配端点负责解析字符串并调用共享的 `models_resolve_payload`，同时支持 `reasoning`/`model` 预览覆盖且不保存。
7. **`insufficient budget` 等校验错误以 W1/W4 的中文/英文原文显示**（例如 `context_window must be an integer...`），字段路径以 `providers[i].models[j]...`、`selected.<role>...` 呈现。
8. **无自动化无障碍扫描**（axe/Lighthouse）与读屏实测；只做了语义、ARIA、方向键、焦点与对比度 token 的代码级落实。
9. **前端构建依赖网络**：`npm ci` 需访问 npm registry（本机可用）；运行期不需要 Node 或网络。未做 Firefox/Safari 实测（仅 Chromium 1217 headless via Playwright）。
10. **未实测 PyInstaller 冻结包**内的 SPA 托管；仅更新 spec 与路径解析并按源码路径验证。
11. **新 SPA 不再内联旧的 `_render_index()` HTML**：`tests/test_web_ui.py` 中依赖旧页面文本的断言改读 `/legacy`；旧 API 测试全部原样通过。


## 8. 交互与无障碍实现细节

- **焦点陷阱与归还**：`web/src/components/ui.tsx` 的 `useDialogA11y` 现在用 `DIALOG_FOCUSABLE_SELECTOR` + `isTabbableElement`（只接受 HTML 命名空间、`tabIndex >= 0`、可见、未禁用、不在 `aria-hidden/inert/svg` 内的元素）而不是旧的 `[href]`（它会把图标 sprite 的 `<use href="#i-…">` 也算成可聚焦末尾元素）。对话框打开时记录 `document.activeElement` 为 opener，关闭/卸载后的 `setTimeout(0)` 内归还焦点（opener 已断开或为 `body` 时回退到第一个可见的 `[data-dialog-opener="new-task"]` 按钮）。keydown 监听在捕获阶段处理 Esc/Tab。
- **超长文本与响应式**：见 §4「响应式」。修复位于 `web/src/ui-extra.css`（追加在 `styles.css` 之后加载），未改桌面视觉尺寸；`overflow-wrap: anywhere` 同时改善 flex/grid 的 min-content 计算。
- **主题**：见 §4「主题」。`web/index.html` 去掉了硬编码 `data-theme="dark"`，改为 `<head>` 内联预绘制脚本（localStorage → `matchMedia('(prefers-color-scheme: light)')` → 默认 dark）。
- **上传校验**：后端 `app/web.py::_save_upload_file` 在流式写入前校验扩展名白名单（`MEDIA_EXTS`）与主动内容，写完后校验字节数 >0；前端 `NewTaskSheet.tsx` 的 `validateUploadFile` 同步同一白名单与 0 字节/大小检查，文件选择与拖拽共用 `acceptUpload`，错误显示在 `#file-error` 且提交按钮保持禁用。主动内容拒绝、大小上限 413 + 半成品清理、文件名截断/路径边界、`nosniff`/attachment 行为保持不变；`tests/test_security_hardening.py` 的上传样例已改用媒体扩展名。
- **触控目标**：见 §4「移动端触控目标」。全部在 `@media (max-width: 720px)` 内，桌面尺寸不变。
- **构建产物**：`web/` 源码改动后重新执行 `npm run build`（`tsc --noEmit && vite build`），`app/web_ui_dist/` 的 `index.html` 与 `assets/index-*.{js,css}` 已同步更新；`package.json` / `package-lock.json` 未增删依赖。
- **测试**：`tests/test_ui_fixes.py` 为真实 uvicorn + 本机 Chromium（Playwright）回归；`tests/test_ui_browser.py::test_spa_browser_end_to_end` 的上下文显式 `color_scheme="dark"`（因为首访主题现在跟随系统）；`tests/test_security_hardening.py` 的上传夹具改用 `.mp4` 扩展名以匹配新的媒体白名单。
