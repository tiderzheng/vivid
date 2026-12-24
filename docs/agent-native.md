# Vivid Agent 原生接口（CLI + MCP + 本机任务运行时）

本文档面向要让 AI Agent 调用 Vivid 的开发者，说明如何用**机器可读 CLI** 和 **MCP（stdio）入口**驱动 Vivid：提交异步视频理解任务、等待/查询状态、读取时间轴、摘要与降级诊断、访问工件、取消与断点续跑。

- 接口契约：`vivid-agent-contract/1`（实现位于 `app/agent/`、`app/agent_cli.py`、`app/mcp_server.py`、`app/agent_worker.py`）
- 共用服务：`AgentService`（`app/agent/service.py`）是 CLI、MCP 与测试共用的唯一门面；两者读写同一个本机 SQLite 任务库，看到同一批任务与同一份结果。
- 范围：本机、单用户、离线优先的异步任务层；**不改写**现有 `app.cli`、`app.control_cli`、Web UI 与脚本包装器的行为。

---

## 1. 安装与依赖

### 1.1 运行环境

- Python **>= 3.10**（本仓库开发环境为 Python 3.11）。
- Agent 原生层**不新增第三方依赖**：任务库用标准库 `sqlite3`，MCP 服务器是标准库手写的 JSON-RPC 2.0/stdio 实现，**不需要安装官方 `mcp` SDK**，也不引入 SQLAlchemy / Click / Typer 等。
- 既有依赖（`requirements.txt`）仍是运行真实流水线所需：`requests`、`opencv-python-headless`、`faster-whisper`、`funasr`、`modelscope`、`torch`、`torchaudio`、`yt-dlp`、`fastapi`、`uvicorn`、`playwright` 等。
- 运行**真实任务**时还需要 ffmpeg、可用的本地 ASR/OCR 模型或远端服务配置、以及（按输入平台）Node.js / 浏览器 / 平台 helper；是否就绪用 `doctor` 查看（见 §3.2）。

### 1.2 安装命令

Windows（PowerShell）：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e ".[dev]"   # pytest / httpx，仅开发与测试需要
```

Linux / macOS：

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
```

下面示例中的 `.venv\Scripts\python.exe` 在 Linux / macOS 上请替换为 `.venv/bin/python`。

### 1.3 环境变量

Vivid **不会自动加载 `.env` 文件**（仓库内没有 dotenv 加载逻辑）；`.env.example` 是变量清单参考，使用前请在 shell、任务计划或 MCP 客户端配置里真正设置环境变量。

Agent 运行时专用变量（已在 `.env.example` 说明）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VIVID_DATA_DIR` | `./data` | Vivid 数据根目录（既有设置）；Agent 默认把任务运行在 `<data_dir>/agent/` 下 |
| `VIVID_AGENT_DB` | `<data_dir>/agent/agent.db` | Agent 任务 SQLite 路径；优先级：CLI `--db` > `VIVID_AGENT_DB` > 默认派生路径 |
| `VIVID_AGENT_MAX_WORKERS` | `1` | 同一数据库上允许同时处于 `running` 的 Agent 任务数（整数 ≥ 1） |
| `VIVID_AGENT_STALE_SECONDS` | `30` | 心跳过期阈值（秒，正数）：用于重启恢复时判断 worker 是否已失联 |
| `VIVID_AGENT_RUNNER` | `app.pipeline.orchestrator:run_quickread` | 执行器 `module:callable` 覆盖；**仅用于测试/嵌入**（例如离线 fake runner），CLI / MCP 不暴露该开关 |

真实流水线需要的既有变量（详见 `.env.example` 与 [配置说明](配置说明.md)）。摘要/校准与 OCR 的当前默认 provider 是 DSH `cnki` coding provider 的 `deepseek`（Anthropic Messages 协议；摘要/校准 `reasoning=high`，OCR `reasoning=off` 即显式 `thinking: {"type": "disabled"}`），凭证优先读 `CNKI_API_KEY` 环境变量，再只读回退到 DSH credentials 的 `refs.CNKI_API_KEY`（`<DSH_HOME>/.credentials.yaml`，`DSH_HOME` 默认 `~/.dsh`）。旧的 OpenAI 兼容变量 `SILICONFLOW_API_KEY`、`DASHSCOPE_API_KEY`、`VIVID_VISION_API_KEY` 仍作为可选回退/手工覆盖，另有 Bilibili 会话 `VIVID_BILI_COOKIE` / `BILI_SESSDATA`。

> 密钥只能来自 worker 进程的环境变量或既有配置文件。Agent 原生 CLI / MCP 的请求参数**拒绝**任何密钥类字段（见 §8）。

---

## 2. 两个入口一览

| 入口 | 启动方式 | 适用场景 |
|---|---|---|
| 原生机器可读 CLI | `python -m app.agent_cli [全局选项] <command> [选项]` | shell 脚本、子进程调用、人在终端排查 |
| MCP stdio 服务器 | `python -m app.mcp_server --transport stdio [--db PATH] [--data-dir PATH]` | 支持 MCP 的 Agent 客户端（一次握手后按工具调用） |
| 旧人类 CLI（不变） | `python -m app.cli "<source>" [--json] ...` | 兼容既有脚本；同步执行、无任务 id（见 §11） |
| Web UI（不变） | `python -m uvicorn app.web:app --host 127.0.0.1 --port 8765` | 浏览器使用；其任务与 Agent 任务互不可见 |

两个 Agent 入口都调用同一个 `AgentService` 与同一个 SQLite 文件：**CLI 提交的任务可以在 MCP 里查到，MCP 提交的任务也可以在 CLI 里读到结果**。

---

## 3. 原生 CLI 使用

### 3.1 约定

- **stdout 始终只输出一个 JSON 文档（信封）**，以换行结尾；日志、警告、traceback 走 stderr。默认紧凑单行；加 `--pretty` 可读缩进，仍是单个 JSON 文档。
- 调用方以 `ok` 字段 + 进程退出码双判。
- 全局选项 `--db PATH`、`--data-dir PATH`、`--pretty` 放在子命令前或后均可；`--version` 打印契约/包版本信封。
- 参数解析失败也返回 JSON 信封（`error.code = "usage_error"`，退出码 2）；`--help` 是唯一例外，输出 argparse 标准帮助并退出 0。
- **关于 `--json`**：原生 `app.agent_cli` **没有** `--json` 开关，因为它永远输出 JSON；给 `agent_cli` 传 `--json` 会被判为 `usage_error`（退出 2）。旧入口 `python -m app.cli ... --json` 仍然保留，见 §11。
- `source` 可以是视频 URL、本地视频/音频文件路径；测试/嵌入时还可以是 fake runner 的 `fake://` 源（见 §10）。

成功信封：

```json
{
  "schema_version": "1",
  "ok": true,
  "command": "submit",
  "request_id": "3f9c0e2a8d7b4f1e9a0b1c2d3e4f5a6b",
  "data": {"job": {"job_id": "job_0123456789abcdef", "status": "queued", "stage": "queued", "progress": 5, "...": "..."}, "created": true},
  "warnings": [],
  "meta": {"elapsed_ms": 12, "contract_version": "1"}
}
```

错误信封没有 `data`，改为 `error = {"code", "message", "retryable", "details"}`。

### 3.2 快速开始

```powershell
# 1) 能力诊断：只读、离线、不建库、不安装、不联网；密钥只返回布尔
.venv\Scripts\python.exe -m app.agent_cli doctor --pretty

# 2) 提交任务（立即返回 job_id）
.venv\Scripts\python.exe -m app.agent_cli submit "D:\videos\demo.mp4" --platform local --format both --project-name demo

# 3) 等待任务进入终态（这里的 job_xxx 替换为上一步返回的 job_id）
.venv\Scripts\python.exe -m app.agent_cli wait job_xxx --timeout 300

# 4) 读取结果 / 转写 / 摘要 / 分段 / 工件
.venv\Scripts\python.exe -m app.agent_cli result job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli transcript job_xxx --include-segments --limit 50 --pretty
.venv\Scripts\python.exe -m app.agent_cli summary job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli segments job_xxx --offset 0 --limit 200 --pretty
.venv\Scripts\python.exe -m app.agent_cli artifacts job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli artifact job_xxx summary_json --pretty
```

一次性执行（入队并阻塞等到终态；`--timeout 0` 表示不限时）：

```powershell
.venv\Scripts\python.exe -m app.agent_cli run "D:\videos\demo.mp4" --format both --timeout 600 --pretty
```

`run` 只有任务 `completed` 时才退出 0；`failed` → 退出 5（`error.code = "job_failed"`，`error.details.job` 带回 `JobView`）；`cancelled` → 退出 5（`job_cancelled`）；等待超时 → 退出 6（`wait_timeout`，任务继续运行，不会自动取消）。

`doctor` 的关键字段（均来自 `app/agent/capabilities.py` 的只读检查）：

- `ready`：只要求 `checks` 中 `id = "python"` 的必需项通过；其余能力是可选的。`checks` 的固定 id：`python, ffmpeg, opencv, faster_whisper, ctranslate2, funasr, modelscope, torch, torchaudio, yt_dlp, node, browser, bilibili_helper, douyin_helper, summary_configs, vision_configs, transcription_presets`。
- `queue`: `queued/running/completed/failed/cancelled` 计数（DB 不存在时为 0，`runtime.db_exists = false`，且**不会创建** DB 或目录）。
- `runtime`: `python_version, platform, repo_root, data_dir, db_path, db_exists, max_workers, runner={\"module\",\"callable\"}`。
- `inputs`: `local_file/bilibili/douyin/youtube/generic` 可用性布尔。
- `backends`: `output_formats, acquisition_modes, transcription_backends, vision_backends, transcription_models, resume_stages, summary={providers_configured, provider_ids, models}`。
- `secrets_present`: 仅布尔值：`SILICONFLOW_API_KEY, DASHSCOPE_API_KEY, VIVID_VISION_API_KEY, VIVID_BILI_COOKIE, BILI_SESSDATA`（沿用既有契约字段，只反映这些进程环境变量是否存在；不会输出或读取密钥值到本字段）。`backends.summary.providers_configured` 会按解析顺序判断已启用 provider 的密钥是否可用（`CNKI_API_KEY` 环境变量或只读 DSH `refs.CNKI_API_KEY` 回退；不泄露值）。

### 3.3 命令参考

所有 `SOURCE` 类选项（`submit` 与 `run` 共用，均可省略，除非另有说明）：

| CLI 选项 | 作用 / 取值 |
|---|---|
| `SOURCE`（位置参数） | 视频 URL、本地媒体路径；测试时可用 `fake://` 源 |
| `--format {transcript,summary,both}` | 输出格式 |
| `--project-name NAME` | 输出项目名 |
| `--platform {bilibili,douyin,youtube,generic,local}` | 强制平台 |
| `--model MODEL` | 转写模型名 |
| `--acquisition-mode {auto,smart,prefer_ocr,force_ocr}` | 文本获取策略 |
| `--transcription-backend {auto,internal,ears4_api}` | 转写后端 |
| `--vision-backend {auto,internal,eyes_api}` | OCR 后端 |
| `--language LANG` | 首选语言 |
| `--transcription-preset-id ID` | 转写预设 id |
| `--summary-prompt-id ID` | 摘要提示词预设 id |
| `--summary-system-prompt TEXT` / `--summary-user-prompt TEXT` | 摘要提示词覆盖 |
| `--vision-api-config-id ID` / `--vision-prompt-id ID` | OCR 配置/提示词预设 |
| `--vision-prompt TEXT` / `--vision-system-prompt TEXT` | OCR 提示词覆盖 |
| `--vision-sample-ms N` / `--vision-min-duration-ms N` | OCR 采样与最短字幕时长 |
| `--llm-max-chars N` | **单次** LLM 请求输入字符预算（长文会走分层摘要，见 §9.2） |
| `--transcribe-timeout N` / `--ocr-timeout N` | 对应后端超时（秒） |
| `--no-keep-files` | 任务结束后删除临时媒体 |
| `--idempotency-key KEY` | 幂等键（1–200 字符）；相同请求返回同一任务，不同请求报 `idempotency_conflict` |

> 原生 CLI **没有任何密钥类选项**（`--bili-cookie`、`--sessdata`、`--vision-api-key` 等一律不存在）；密钥走环境变量。

完整命令面：

| 命令 | 参数 | `data` 主要内容 | 说明 |
|---|---|---|---|
| `doctor` | 无 | 见 §3.2 | 只读离线；不建库 |
| `submit SOURCE [源选项]` | 源选项 + `--idempotency-key` | `{"job": JobView, "created": bool}` | 入队即返回 |
| `run SOURCE [源选项]` | 源选项 + `--idempotency-key` + `--timeout SECONDS`（默认 `0`=不限时） | `{"job": JobView}` | 仅 `completed` 退出 0 |
| `list` | `--status S`（5 个状态之一）、`--limit N`（1–100，默认 20）、`--cursor C` | `{"jobs": [JobView], "next_cursor": str\|null, "stats": {...}}` | 按创建时间倒序 |
| `status JOB_ID` | `--events N`（0–100，默认 10） | `{"job": JobView, "events": [JobEvent]}` | 最近 N 条事件按 seq 升序 |
| `wait JOB_ID` | `--timeout SECONDS`（默认 30；`0`=只查一次） | `{"job": JobView, "timed_out": bool, "waited_ms": int}` | 失败/取消也是 ok=true，看 `job.status` |
| `events JOB_ID` | `--after-seq N`（默认 0）、`--limit N`（1–500，默认 100） | `{"events": [...], "next_after_seq": int\|null}` | 增量轮询事件 |
| `result JOB_ID` | `--include-transcript`、`--include-rendered` | `{"job": JobView, "result": {...}}` | 非 `completed` 报 `job_not_completed` |
| `transcript JOB_ID` | `--include-segments`、`--offset N`（默认 0）、`--limit N`（1–500，默认 100） | 转写投影（§7） | 默认不返回分段 |
| `summary JOB_ID` | 无 | `{"job_id", "summary", "calibration"}` | 两者均带 `degradation` |
| `segments JOB_ID` | `--offset N`（默认 0）、`--limit N`（1–1000，默认 200） | `{"job_id", "timeline", "segments", "total", "next_offset"}` | 时间轴不可用时 `segments=[]`, `total=0`，仍退出 0 |
| `artifacts JOB_ID` | 无 | `{"job_id", "workdir", "artifacts": [...]}` | 见 §7.3 |
| `artifact JOB_ID NAME` | `--max-bytes N`（1–1048576，默认 65536）、`--out PATH`、`--overwrite` | 无 `--out`：内联文本；有 `--out`：`{"job_id","name","path","saved_to","bytes"}` | 见 §7.3；MCP 无写文件能力 |
| `cancel JOB_ID` | 无 | `{"job": JobView, "changed": bool}` | 排队/运行中可取消；终态规则见 §6.3 |
| `resume JOB_ID` | `--stage {transcription,summarize,calibrate,render,artifacts}`、`--idempotency-key` | `{"job", "created", "parent_job_id"}` | 新建子任务从父任务检查点续跑 |
| `retry JOB_ID` | `--idempotency-key` | `{"job", "created", "parent_job_id"}` | 新建子任务从头重试 |

### 3.4 退出码与错误码

| 退出码 | 含义 / `error.code` |
|---|---|
| `0` | 成功（信封 `ok=true`）。`wait` 对 failed/cancelled 任务仍为 0 |
| `1` | `internal_error`（未预期异常；traceback 在 stderr） |
| `2` | `usage_error`、`invalid_argument`、`artifact_not_file`、`artifact_not_text`、`artifact_outside_workdir` |
| `3` | `job_not_found`、`artifact_not_found` |
| `4` | `job_not_completed`、`job_not_cancellable`、`job_not_terminal`、`stage_unavailable`、`workdir_missing`、`idempotency_conflict`、`result_unavailable`、`artifact_exists` |
| `5` | 仅 `run`：`job_failed`、`job_cancelled` |
| `6` | 仅 `run`：`wait_timeout`（任务仍在运行，需要显式 `cancel`） |
| `7` | `runtime_error`（DB 打不开、迁移失败、worker 派生失败、运行时配置非法） |
| `130` | `KeyboardInterrupt`（stderr 一行说明，不写半截 JSON） |

`job.error`（任务内部失败，与调用错误码不同）的 `code` 取值：`data_dir_busy`、`invalid_argument`、`source_not_found`、`pipeline_timeout`、`pipeline_failed`、`worker_spawn_failed`、`interrupted_after_restart`。`completed` / `cancelled` 的 `error` 为 `null`。

---

## 4. MCP stdio 服务器

### 4.1 启动

```powershell
# 在仓库根目录运行（或把仓库根加入 PYTHONPATH），否则 python -m app.mcp_server 找不到包
.venv\Scripts\python.exe -m app.mcp_server --transport stdio
.venv\Scripts\python.exe -m app.mcp_server --transport stdio --db "D:\path\to\agent.db" --data-dir "D:\path\to\data"
```

- `--transport` 只支持 `stdio`（也是默认值）；其他值在 stderr 打印错误、退出 2、stdout 不输出内容。
- `--db`、`--data-dir` 语义与 CLI 相同；未指定时读 `VIVID_AGENT_DB`、`VIVID_DATA_DIR` 环境变量与默认值。
- stdin EOF → 正常退出 0；stdout **只**写 JSON-RPC 响应/错误（换行分隔，每行一个 UTF-8 JSON 对象）；日志与 traceback 只走 stderr。

### 4.2 客户端配置片段

最小可复制示例见 `examples/agent-native/mcp.json`（Windows）与 `examples/agent-native/mcp.posix.json`（Linux/macOS）；使用前把占位仓库路径替换为你的绝对路径。

```json
{
  "mcpServers": {
    "vivid": {
      "command": "C:\\path\\to\\Vivid\\.venv\\Scripts\\python.exe",
      "args": [
        "-m", "app.mcp_server",
        "--transport", "stdio",
        "--db", "C:\\path\\to\\Vivid\\data\\agent\\agent.db",
        "--data-dir", "C:\\path\\to\\Vivid\\data"
      ],
      "env": {
        "PYTHONPATH": "C:\\path\\to\\Vivid",
        "VIVID_DATA_DIR": "C:\\path\\to\\Vivid\\data",
        "VIVID_AGENT_MAX_WORKERS": "1",
        "VIVID_AGENT_STALE_SECONDS": "30"
      }
    }
  }
}
```

- 不同客户端的顶层键名可能是 `mcpServers`（Claude Desktop 等）或 `mcp_servers`/`config.toml` 表（按你的客户端文档改写）；`command` / `args` / `env` 三个字段的含义一致。
- 如果客户端支持 `cwd`，也可以把 `cwd` 设为仓库根目录来代替 `PYTHONPATH`；两者至少设置一个。
- 需要真实摘要/OCR 时，把 `CNKI_API_KEY`（或让服务器通过 `DSH_HOME` / 默认 `~/.dsh` 只读访问 DSH credentials 的 `refs.CNKI_API_KEY`）加入该服务器的环境；旧 OpenAI 兼容回退才需要 `SILICONFLOW_API_KEY`、`DASHSCOPE_API_KEY`、`VIVID_VISION_API_KEY` 等。**不要**把任何密钥写进请求参数。示例文件不包含任何密钥。
- 服务器无状态、不要求 `Mcp-Session-Id`；即使请求先于 `initialize` 到达也可以处理。

### 4.3 协议行为

- 传输：换行分隔的 JSON-RPC 2.0；`initialize` 支持协商 `2024-11-05`、`2025-03-26`、`2025-06-18`（客户端版本属于该集合则原样回显，否则返回 `2025-06-18`）。
- `initialize` 结果包含 `protocolVersion`、`capabilities`（`tools.listChanged=false`、`resources.listChanged=false, subscribe=false`）、`serverInfo`（`name="vivid"`、`title="Vivid video understanding layer"`、`version`）与 `instructions`。
- `notifications/initialized` 及其他无 `id` 的 notification 不响应；`ping` 返回 `{}`。
- `tools/list` 返回 14 个工具（§5）；每个工具包含 `name`、`description`、`inputSchema`（`type:"object"`、`additionalProperties:false`、`required` 明确）与 `annotations`（`title`、`readOnlyHint`、`destructiveHint`、`idempotentHint`、`openWorldHint`）。不提供 `outputSchema`。
- `tools/call` 的 `result` 形如 `{"content": [{"type": "text", "text": "<信封 JSON>"}], "structuredContent": <信封对象>, "isError": bool}`；`structuredContent` 与 CLI 信封同构，`command` 为 `mcp.<工具名>`。
  - 业务成功：`isError=false`。
  - 服务层 `AgentError`：`isError=true`，信封 `ok=false` 且带 `error={code,message,retryable,details}`。
  - `vivid_wait` 的等待超时或任务 failed/cancelled 仍属于调用成功（`isError=false`），看 `data.timed_out` 与 `data.job.status`。
- 资源：`resources/templates/list` 返回 5 个模板；`resources/list` 返回 `{"resources": []}`（v1 仅模板）；`resources/read` 读取模板 URI（§5.2）。不支持 `resources/subscribe`。
- JSON-RPC 错误码：`-32700` 非 JSON 行；`-32600` 非法请求或缺 `jsonrpc`/`method` 或 JSON 数组批处理；`-32601` 未知方法；`-32602` 非法参数/未知工具/输入 schema 校验失败（`data.code="invalid_argument"`，`data.details` 列出字段错误）；`-32603` 内部错误；`-32002` 资源不存在（`data.code` 为 `job_not_found` / `job_not_completed` / `artifact_not_found`）。
- 只有 `vivid_wait` 可能阻塞（`timeout_s` 上限 120，默认 30）；`vivid_submit` / `vivid_resume` / `vivid_retry` / `vivid_cancel` 立即返回。

---

## 5. MCP 工具与资源清单

### 5.1 工具（17 个：14 个既有冻结工具 + 3 个模型目录工具）

| 工具 | 作用 | 必需参数 / 常用可选参数 | 重要注解 |
|---|---|---|---|
| `vivid_doctor` | 只读离线能力诊断（同 CLI `doctor`） | 无（输入 `{}`） | readOnly |
| `vivid_submit` | 入队异步任务并立即返回 `job_id` | `source`（必填）；可选 `project_name, output_format, whisper_model, platform, acquisition_mode, transcription_backend, vision_backend, language, transcription_preset_id, summary_prompt_id, summary_system_prompt, summary_user_prompt, vision_api_config_id, vision_prompt_id, vision_prompt, vision_system_prompt, vision_sample_ms, vision_min_duration_ms, transcribe_timeout, ocr_timeout, llm_max_chars, no_keep_files, idempotency_key` | openWorld；带 key 时幂等 |
| `vivid_status` | 当前 `JobView` + 最近事件 | `job_id`；可选 `event_limit`（0–100，默认 10） | readOnly |
| `vivid_list_jobs` | 任务列表（新→旧）、游标分页与队列统计 | 可选 `status, limit`（1–100，默认 20）、`cursor` | readOnly |
| `vivid_wait` | 等待任务进入终态（唯一可阻塞工具） | `job_id`；可选 `timeout_s`（0–120，默认 30） | readOnly；超时/失败仍 `isError=false` |
| `vivid_cancel` | 取消排队/运行中任务 | `job_id` | 变更型；destructiveHint=true；幂等 |
| `vivid_resume` | 从父任务检查点新建续跑任务 | `job_id`；可选 `stage`（5 个阶段之一）、`idempotency_key` | openWorld；带 key 时幂等 |
| `vivid_retry` | 从头新建重试任务 | `job_id`；可选 `idempotency_key` | openWorld；带 key 时幂等 |
| `vivid_result` | 完成任务的投影结果 | `job_id`；可选 `include_transcript`、`include_rendered`（默认 false） | readOnly |
| `vivid_transcript` | 转写全文 + 时间轴 + 可选分段页 | `job_id`；可选 `include_segments`（默认 false）、`offset`（默认 0）、`limit`（1–500，默认 100） | readOnly |
| `vivid_summary` | 摘要与校准投影（均带 `degradation`） | `job_id` | readOnly |
| `vivid_segments` | 分段时间轴页 | `job_id`；可选 `offset`（默认 0）、`limit`（1–1000，默认 200） | readOnly |
| `vivid_artifacts` | 工件清单 | `job_id` | readOnly |
| `vivid_read_artifact` | 读取 workdir 内的 UTF-8 文本工件（受限长度） | `job_id`、`name`（模式 `^[a-z0-9_]+$`）；可选 `max_bytes`（1–1048576，默认 65536） | readOnly；无写文件能力 |

注意事项：

- `vivid_submit` 的字段名用 `platform`（CLI 是 `--platform`）；它映射到内部 `forced_platform`，其余字段同名。
- MCP 工具入参不接受任何未列出的字段；`vivid_submit` 也不接受任何密钥字段。
- MCP 工具的错误码与 CLI 一致（`job_not_found`、`job_not_completed`、`stage_unavailable` 等），只是包装在 `isError=true` 的信封里；输入 schema 不合法则在 JSON-RPC 层返回 `-32602`。
- `vivid_read_artifact` 只内联文本；PNG 等二进制或非法 UTF-8 返回业务错误 `artifact_not_text`（CLI 的 `--out` 导出可以复制二进制，MCP 不行）。`max_bytes` 按字节上限读取并在 UTF-8 字符边界安全截断为合法前缀（详见 §7.2 与 §12 第 13 条），不会因为中文等多字节字符恰好跨过上限而误报非文本。

### 5.2 资源模板

| URI 模板 | 读取结果（`contents[0].text` 是 JSON，`mimeType=application/json`） |
|---|---|
| `vivid://jobs/{job_id}/result` | `vivid_result` 的 `data.result` 加上 `{"job": JobView}`（顶层直接是 `source, summary, calibration, degradation, ... , job`） |
| `vivid://jobs/{job_id}/transcript` | 同 `vivid_transcript(include_segments=true, offset=0, limit=100)` 的 `data` |
| `vivid://jobs/{job_id}/summary` | 同 `vivid_summary` 的 `data` |
| `vivid://jobs/{job_id}/segments` | 同 `vivid_segments(offset=0, limit=200)` 的 `data` |
| `vivid://jobs/{job_id}/artifacts` | 同 `vivid_artifacts` 的 `data` |

未知 URI 模板或非法任务 id → `-32002`；任务不存在 → `-32002` 且 `data.code="job_not_found"`；任务非 `completed` → `-32002` 且 `data.code="job_not_completed"`。

---

## 6. 异步任务生命周期

### 6.1 状态机

状态只有 5 个：`queued → running → completed | failed | cancelled`，以及 `queued → cancelled`。终态不可再变。

- **单一真源**：状态与事件只写 SQLite（`<data_dir>/agent/agent.db`，WAL 模式）；结果内容以 `<data_dir>/agent/jobs/<job_id>/result.json` 为准。
- **并发槽**：worker 在 claim 前检查同库 `running` 数，`< VIVID_AGENT_MAX_WORKERS` 才把 `queued` 原子改为 `running`（默认 1）。超出的任务保持 `queued` 轮询等待。
- **全局数据目录锁**：真正执行流水线时仍由 `run_quickread` 内部的快速阅读锁 `<data_dir>/.vivid/quickread.lock` 保证互斥（与旧 CLI / Web 共用）。锁被占用时任务直接 `failed`，`error.code="data_dir_busy"`、`retryable=true`，`details` 带持有者 `holder_pid/holder_source/holder_started_at`；**不会排队等锁**，稍后显式 `retry` 即可。
- **进度**：`progress` 是 0–100 的提示值（`completed`/`failed` 为 100），以 `stage`/`message` 为准；`stage` 名沿用现有流水线阶段（如 `queued, preparing, detect_platform, acquire, transcription, ocr, summarize, calibrate, render, artifacts, completed` 等）。
- **事件**：`job_events` 追加写不可改，形状 `{"seq", "ts", "stage", "message", "data"}`，`seq` 严格递增；运行时事件包含 `queued, preparing, cancel_requested, cancelled, failed, completed, interrupted, dispatch_retry, dispatch_failed`，流水线事件原样写入。用 `events JOB_ID --after-seq <last_seq>` 或 MCP `vivid_status`/`vivid_wait` 轮询。
- **时间戳**：Agent 层所有时间均为 UTC ISO-8601 毫秒 `YYYY-MM-DDTHH:MM:SS.mmmZ`；既有流水线工件里的本地时间诊断不变。
- **worker 进程**：每次 `submit`/`resume`/`retry` 以 detached 子进程启动 `python -m app.agent_worker`，stdout/stderr 追加到 `<data_dir>/agent/jobs/<job_id>/worker.stdout.log` 与 `worker.stderr.log`；worker 每 2 秒刷新心跳，退出前写终态并清空 `worker_pid`。
- **重启恢复**：`AgentService` 在任务相关操作首次执行时会运行幂等 `recover()`（CLI/MCP 每次启动后的首个任务操作，或显式调用），只读的 `doctor` 不触发恢复：
  - `running` 但进程不存在或心跳超过 `VIVID_AGENT_STALE_SECONDS` → 置 `failed`，`error.code="interrupted_after_restart"`、`retryable=true`，写 `interrupted` 事件；**不动** `workdir`、`run_state.json` 与已写工件，可随后 `resume`。
  - `queued` 且 `cancel_requested=1` → 置 `cancelled`。
  - `queued` 且 worker 失联 → 重新派发 worker（写 `dispatch_retry` 事件）；派生失败置 `failed`（`worker_spawn_failed`）。
  - 注意：恢复只在有 Agent 调用时懒执行；它不会主动续跑 `running` 任务，只标记失败/重派队列任务。

### 6.2 幂等与去重

- `submit` / `resume` / `retry` 接受可选 `idempotency_key`（1–200 字符，同一数据库内唯一）。
- 同 key + 同请求指纹 → 返回已有任务，`created=false`，不重复派生 worker。
- 同 key + 不同请求（含不同 `source`、参数、父任务或 relation）→ `idempotency_conflict`（退出码 4 / CLI 错误信封；MCP `isError=true`），`details.existing_job_id` 指向已有任务。
- 不带 key 时不去重，每次一个新任务。

### 6.3 cancel

- 排队中（`queued`，含等槽的 worker）：直接置 `cancelled`，写 `cancelled` 事件，等待中的 worker 检测到后退出。
- 运行中（`running`）：先写 `cancel_requested=1` + `cancel_requested` 事件，再终止 worker 进程树（Windows 用 `taskkill /PID <pid> /T /F`；POSIX 用进程组信号），随后 CAS 置 `cancelled`。若期间 worker 已经提交终态，则返回该终态且 `changed=false`。
- 对已是 `cancelled` 的任务再取消：幂等，`changed=false`；对 `completed`/`failed` 任务取消：`job_not_cancellable`（退出码 4）。
- **边界**：取消只保证本机 worker 进程被终止、后续阶段不再写盘；已经发出的远端 ASR / LLM / OCR 请求可能已在服务端完成并计费，无法撤回，也不承诺退款。

### 6.4 resume / retry

- 两者都要求父任务已处于终态（否则 `job_not_terminal`，退出码 4），都会**新建**一个子任务并记录 `parent_job_id` 与 `relation`；父任务本身任何字段都不修改。
- `resume JOB_ID [--stage STAGE]`：
  - 要求父任务有 `workdir` 且目录存在（否则 `workdir_missing`）；读取 `<workdir>/artifacts/run_state.json` 检查点。
  - 可用阶段来自检查点，阶段名固定为 `transcription, summarize, calibrate, render, artifacts`；不传 `--stage` 时用建议阶段（`JobView.resume.suggested_stage`，`JobView.resume.stages` 列出可用列表，`available=false` 表示不可续跑）。
  - 指定阶段不在可用列表 → `stage_unavailable`（退出码 4），`details` 带 `available_stages` 与 `suggested_stage`。
  - 新任务 `relation = {"kind": "resume", "parent_job_id": ..., "resume_stage": ...}`，`request` 中写入 `resume_workdir` 与 `resume_stage`，其余参数沿用父任务。
- `retry JOB_ID`：新建子任务从零重跑，`relation = {"kind": "retry", "parent_job_id": ...}`，请求中去掉 `resume_workdir`/`resume_stage`。
- 典型用法：任务因 `data_dir_busy` / `pipeline_timeout` / 临时网络失败而 `failed` → 先看 `status`（或 `vivid_status`）里的 `job.resume.stages` 与 `job.error`，决定 `retry` 还是 `resume --stage ...`；worker 被杀或进程重启后任务被标 `interrupted_after_restart` → 检查 `workdir` 仍在后 `resume`。

---

## 7. 结果、工件与数据布局

### 7.1 目录结构

```text
<data_dir>/
  .vivid/quickread.lock                  # 与旧 CLI / Web 共用的全局执行锁
  agent/
    agent.db (+ -wal / -shm)             # 任务状态、事件、幂等键
    jobs/<job_id>/
      result.json                        # 结果唯一真源（完成后）
      worker.stdout.log
      worker.stderr.log
  <任务 workdir>/                         # 流水线决定（data_dir/<标题> 或暂存目录）
    artifacts/
      quickread.md  transcript.txt  transcript.segments.json
      summary.md    summary.json    metadata.json    run_state.json
      calibrated_cn.md  calibrated_en.md
      vector_source/{document.json, chunks.jsonl, manifest.json}
      （以及流水线可能生成的其他文件，如缩略图）
```

`result.json` 外层为 `{"schema_version": "1", "ok": true, "result": {...}}`；`result` 包含 `source, transcript, summary, calibration, artifacts, files, rendered, diagnostics, failure_chain, error_summary`，经投影后对外输出（见下）。

### 7.2 `JobView` 与结果投影

- `JobView` 字段：`job_id, status, stage, progress, message, source, title, platform, created_at, updated_at, started_at, finished_at, error, workdir, parent_job_id, relation, idempotency_key, cancel_requested, result_available, degraded, resume={available, stages, suggested_stage}`。`error` 为 `null` 或 `{"code","message","retryable","stage","details"}`。`degraded` 对已完成任务取自投影的 `summary.degradation.degraded`，否则 `null`。
- `result`（`result JOB_ID` 的 `data.result` / MCP `vivid_result` 的 `data.result`）：`source{raw_source,platform,title}`、`summary`、`calibration`、`degradation{legacy, summary, calibration}`、`diagnostics`、`failure_chain`、`error_summary`、`artifacts`；`transcript` 与 `rendered` 默认省略，分别用 `--include-transcript` / `--include-rendered` 或 MCP 的 `include_transcript` / `include_rendered` 获取。
- `transcript` 投影字段：`job_id, status("completed"), text, acquisition_method, timeline, segments, segments_total, next_segment_offset`（`include_segments=false` 时 `segments=[]`）。
- `segments` 投影字段：`job_id, timeline, segments, total, next_offset`。
- `summary` 投影字段：`job_id, summary{...,"degradation"}, calibration{...,"degradation"}|null`。
- `artifacts` 投影字段：`job_id, workdir, artifacts[{name, kind("file"|"dir"), path, relative_path, media_type, exists, bytes, text}]`。
- 读取文本工件：`artifact JOB_ID NAME [--max-bytes N]` 返回 `{"job_id","name","path","media_type","bytes","encoding":"utf-8","truncated":bool,"content":str}`。`max_bytes` 是返回内容的**字节上限**（1–1048576，默认 65536）：读取前 `N` 字节后如末尾落在多字节 UTF-8 字符中间，会丢弃该不完整字符的尾部字节，返回字符边界上的合法 UTF-8 前缀（`content` 的 UTF-8 字节数 ≤ `N`，最多比 `N` 少 3 字节）；若 `N` 小于首个字符的字节数，`content` 为空字符串。`truncated` 在文件字节数大于 `N` 时为 `true`；`bytes` 始终是原文件完整字节数。读取时会流式校验整个文件为严格 UTF-8 文本（且不含 NUL 字节），因此真正二进制或任意位置损坏的非 UTF-8 文本仍返回 `artifact_not_text`（不会因为损坏位于返回前缀之后而被忽略）。截断返回的是原始字节前缀，不保证截断后的 JSON/Markdown 仍能整体解析；需要完整文件时请增大 `max_bytes`（最大 1048576）或使用 CLI `--out` 导出。

### 7.3 工件名与读取/导出边界

工件清单以 `result.to_dict()["artifacts"]` 的键并集生成，并补齐标准键（与 `app/agent/projection.py` 的 `STANDARD_ARTIFACT_RELATIVE` 一致）：

| 名称 | 相对位置（workdir 下） | 类型 |
|---|---|---|
| `quickread_markdown` | `artifacts/quickread.md` | 文本 |
| `transcript_text` | `artifacts/transcript.txt` | 文本 |
| `transcript_segments_json` | `artifacts/transcript.segments.json` | JSON |
| `summary_markdown` / `summary_json` | `artifacts/summary.md` / `artifacts/summary.json` | 文本 / JSON |
| `metadata_json` / `checkpoint_json` | `artifacts/metadata.json` / `artifacts/run_state.json` | JSON |
| `calibrated_cn_markdown` / `calibrated_en_markdown` | `artifacts/calibrated_cn.md` / `artifacts/calibrated_en.md` | 文本 |
| `vector_source_dir`（目录）及 `vector_document_json` / `vector_chunks_jsonl` / `vector_manifest_json` | `artifacts/vector_source/` 下对应文件 | 目录 / JSON / JSONL / JSON |
| `workdir` / `artifacts_dir` | 工作目录本身 / `artifacts/` | 目录 |

规则（`app/agent/service.py` + `app/agent/projection.py`）：

- 工件名必须是 `[a-z0-9_]+`，且必须出现在该任务的工件清单中；解析后的真实路径（`Path.resolve()`）必须位于任务 `workdir` 之内，越界/路径穿越/符号链接逃逸一律 `artifact_outside_workdir`（退出码 2）；不存在的名字为 `artifact_not_found`（退出码 3，`details.available` 列出可用名）；目录为 `artifact_not_file`（退出码 2）；二进制内联读取为 `artifact_not_text`（退出码 2）。这里的“二进制”包括非文本 media type、文件任意位置不是合法 UTF-8（含文件末尾不完整的 UTF-8 序列）或包含 NUL 字节的工件；`max_bytes` 截断只影响返回内容长度，不会把非法 UTF-8 当作正常文本返回，也不会让合法多字节字符因截断边界被误报。
- CLI `artifact --out PATH` 会把工件**复制**到目标位置（适用于任意类型文件）。目标已存在且未加 `--overwrite` → `artifact_exists`（退出码 4）；目标是目录同样拒绝。结果返回 `saved_to` 与 `bytes`。
- MCP 没有导出/写文件工具；`vivid_read_artifact` 只读且拒绝二进制。

---

## 8. 安全边界

1. **秘密不进请求**：`submit` / `resume` / `retry` 入口拒绝敏感键（`bili_cookie`、`sessdata`、`*api_key` / `*_api_key`、`authorization` 等），返回 `invalid_argument` 并在 `details` 指出字段名；密钥值不会进入 `request_json`、事件、错误消息、日志或 `doctor`。worker 从继承的环境变量或既有配置读取密钥。
2. **脱敏**：事件 `data`/`message` 与 worker 异常消息经过脱敏（敏感键名、`Bearer ...`、`SESSDATA=...`、`api_key=...` 等模式）；worker 的 `error.message` 截断到 2000 字符，traceback 只写 `worker.stderr.log`。
3. **`doctor` 只读**：只用 `importlib.util.find_spec`、`shutil.which`、路径存在性、`inspect_ffmpeg` 与只读 SQLite（`mode=ro`）；不安装、不下载模型、不发网络请求；对不存在的 DB 不创建文件或目录。
4. **工件读取边界**：见 §7.3；读取只在任务 workdir 内，按名字白名单 + 真实路径校验，不提供任意文件读取。
5. **本机单用户假设**：Agent 任务库与 MCP 服务器没有鉴权、租户或网络监听（stdio 由客户端子进程拉起）。不要把 `app.mcp_server` 暴露成远程服务；SQLite 与 `data_dir` 的访问控制依赖本机文件权限。
6. **取消不撤回远端调用**：见 §6.3。已发出的付费请求可能已计费。
7. **请求白名单**：`request_json` 只接受 `build_runtime_options` 已知字段（`source, project_name, output_format, whisper_model, forced_platform, acquisition_mode, transcription_backend, vision_backend, language, transcription_preset_id, transcribe_timeout, ocr_timeout, llm_max_chars, summary_prompt_id, summary_system_prompt, summary_user_prompt, vision_api_config_id, vision_prompt_id, vision_prompt, vision_system_prompt, vision_sample_ms, vision_min_duration_ms, no_keep_files`，以及续跑时的 `resume_workdir, resume_stage`）；白名单外字段 `invalid_argument`；`data_dir` 不能按任务覆盖。

---

## 9. 跨模块数据契约：时间轴、摘要降级与 OCR

### 9.1 转写时间轴（timeline / segments）

`transcript` 里的 `timeline` 与 `segments` 是一等可选数据（毫秒、0-based、不伪造）：

```json
{
  "timeline": {
    "unit": "milliseconds",
    "status": "available",
    "source": "whisper",
    "segment_count": 2,
    "covered_ms": 42000,
    "media_duration_ms": 42000,
    "reason": null,
    "legacy": false
  },
  "segments": [
    {"index": 0, "start_ms": 0, "end_ms": 18000, "text": "...", "source": "whisper", "chunk_index": null, "confidence": null}
  ]
}
```

- `status`: `available` | `partial` | `unavailable`；`source`: `whisper` | `paraformer` | `ocr` | `subtitle` | `mixed` | `none`。
- 不变量：`index` 0-based 连续递增；`0 <= start_ms <= end_ms`；无分段时 `status=unavailable`、`source=none`、`segment_count=0`、`covered_ms=null`；`text` 仍是权威全文。
- 来源映射：faster-whisper 分段秒→毫秒（`source=whisper`）；Paraformer 按 120 秒块偏移（有 FunASR 毫秒时间戳则用，否则每块为 chunk 级段，`source=paraformer`）；OCR entries 直接用毫秒（`source=ocr`）；Ears4 与 B 站官方字幕只回文本 → `status=unavailable, reason="backend_no_timestamps"`，**不会**生成均匀假时间轴。
- 其它 `reason`：`no_segments`、`missing_timestamps`、`missing_entry_timestamps`；部分可用时 `status=partial`。
- 工件 `artifacts/transcript.segments.json` 形状：`{"schema_version":"1","job_id":null,"timeline":...,"segments":[...]}`，内容与上面一致（`job_id` 可省略）。
- 向量切块（`artifacts/vector_source/`）：`document.json` 的 `transcript` 含 `timeline` 与 `segments`；`chunks.jsonl` 的 transcript chunk `metadata` 增加 `start_ms`、`end_ms`（该 chunk 覆盖各段的最早 start / 最晚 end，映射不到为 `null`）与 `segment_indexes`（列表）；摘要/校准 chunk 的这几个字段为 `null`。
- 恢复透传：从 `summarize/calibrate/render/artifacts` 检查点续跑时 `segments/timeline` 随 `transcript` 一并恢复。
- 旧结果兼容：缺少 `timeline/segments` 的旧 `result.json`/检查点，先尝试读 `artifacts/transcript.segments.json`，仍无则投影为 `status=unavailable, source=none, segment_count=0, reason="legacy_payload", legacy=true, segments=[]`，原 `text` 保留；有 segments 但缺 timeline 时按 segments 合成并标 `legacy=true`。

### 9.2 长文分层摘要与显式降级（`summary.degradation` / `calibration.degradation`）

`llm_max_chars` 是**单次 LLM 请求**的输入预算（默认 8000）。转写长度超过预算时，摘要不再静默截取前缀：

- 按段落/句子边界切成不重叠、无遗漏、每块不超过预算的块，逐块 map 提取要点，再单次 reduce 汇总为既有六字段摘要（`title, overview, core_points(≤5), controversies(≤3), action_suggestions(≤5), playful_comment, provider`）。覆盖全文时 `strategy="hierarchical"` 且 `degraded=false`（正常策略，不是降级），`reasons` 可带信息性（`informational: true`）的 `input_exceeds_single_pass_budget`。
- map 阶段部分块失败：继续汇总剩余块，但 `degraded=true, truncated=true, coverage.complete=false`，`reasons` 含 `summary_provider_partial` / `partial_input_coverage`——绝不把部分覆盖标成完整。
- provider 全部失败或未配置：使用既有规则回退 `fallback_summary(transcript)`（全文规则抽取，不截断），`provider="rule-based fallback"`、`provider_fallback=true`、`strategy="rule_based_fallback"`、`degraded=true`、`coverage.complete=true`、`truncated=false`，`reasons` 含 `summary_provider_not_configured` 或 `summary_provider_failed`。
- 小文本单次成功：`strategy="single_pass"`, `truncated=false`, `coverage.complete=true`, `chunks_total=chunks_used=1`, `input_chars=covered_chars=len(transcript)`, `reasons=[]`, `degraded=false`。

降级对象形状（摘要与校准同形）：

```json
{
  "degraded": false,
  "provider_fallback": false,
  "strategy": "single_pass",
  "truncated": false,
  "coverage": {"complete": true, "chunks_total": 1, "chunks_used": 1, "input_chars": 5200, "covered_chars": 5200},
  "reasons": [{"code": "summary_provider_partial", "message": "...", "informational": false}],
  "legacy": false
}
```

- 不变量：`degraded == (provider_fallback or truncated is True or coverage.complete is False)`；`provider_fallback=true` ⇔ `strategy="rule_based_fallback"`；`strategy` 取值 `single_pass | hierarchical | rule_based_fallback | unknown`。
- 原因码（`code`）：`summary_provider_not_configured`、`summary_provider_failed`、`summary_provider_partial`、`partial_input_coverage`、`input_exceeds_single_pass_budget`（信息性）、`calibration_provider_not_configured`、`calibration_provider_failed`、`calibration_partial`（中文成功、英文失败 `en_text=""` 时保留现有行为并显式标 `degraded=true, coverage.complete=false, reasons` 含它）；旧载荷由 Agent 层合成时为 `legacy_payload`。`reasons[].informational` 为 `true` 时表示提示而非降级原因（序列化时仅在为 true 时出现该键）。
- 校准（`calibration.degradation`）：同形；`provider="rule-based fallback"` 同样对应 `provider_fallback=true, degraded=true`；长文校准不得静默截断，只覆盖前缀时必须 `truncated=true, coverage.complete=false, degraded=true`。
- 旧结果兼容：`summary`/`calibration` 缺 `degradation` 时，投影合成 `{degraded:(provider=="rule-based fallback"), provider_fallback:同, strategy:"rule_based_fallback" 或 "unknown", truncated:null, coverage 全 null, reasons:[{code:"legacy_payload", message:"摘要结果早于 degradation 元数据；截断状态未知"}], legacy:true}`；`JobView.degraded` 与 `result.degradation` 使用同一投影结果，`degradation.legacy=true` 表示至少一项是合成值。
- 工件 `summary.json` 由 `SummaryResult.to_payload()` 写出，自动包含 `degradation`；`metadata.json` 诊断记录分层/降级相关事件，但**降级事实以结构化 `degradation` 为准**，不要解析 `error_summary.items` 文本判断。
- `informational: true` 的原因只做提示，不会使 `degraded` 变成 true；`truncated: true` 或 `coverage.complete: false` 才会触发降级。

### 9.3 OCR 效率优化（流水线内部，Agent 层间接受益）

OCR 优化在内部视觉引擎 `app/subsystems/vision/engine.py`（`InternalVisionEngine`）内，对 Agent CLI/MCP 透明：

- 默认对画面下半部 `(0.0, 0.5, 1.0, 1.0)` 做字幕区域 ROI 预处理后再送 OCR；可通过 `VisionRequestConfig.roi_enabled/roi_box` 关闭或调整（代码层配置，不是 Agent CLI/MCP 参数）。裁剪失败回退原全帧并记录 `roi_fallbacks`/`roi_fallback_reasons`。
- 变化门控：对送入 OCR 的图像计算 192×48 灰度签名，与上次实际识别比较；只有“平均绝对差 ≤1.5 且变化单元数为 0”才跳过识别并复用上一结果；另设默认 `heartbeat_ms=5000` 的强制复检（按视频取样时间计），ROI 状态变化或签名不可用时强制调用。
- 单次 OCR 调用有超时上限（默认 `max_attempts=2`、间隔 `retry_backoff_seconds=0.25`，仅对超时/429/5xx/解析类等可重试错误重试，4xx 非 429 直接失败）；整体超时/空输出仍抛与基线一致消息的 `VividError`，并在异常上附带 `ocr_stats` 快照与 stderr 结构化日志（`internal_ocr_error` 等）。
- `InternalVisionResult` 新增可选 `stats`（如 `frames_scanned, frames_sampled, ocr_calls, cache_hits, recognize_retries, empty_results, roi_applied, roi_fallbacks, elapsed_ms` 等，不含秘密）；`VisionEntry(start, end, text)` 与 `transcript/entries/srt_path/txt_path` 语义不变。**注意**：这些 OCR 统计属于视觉引擎返回值，当前 Agent 的 `result.json` / CLI / MCP 投影没有单独的 `ocr_stats` 字段；Agent 侧能看到的是 OCR 文本、`source="ocr"` 的时间轴以及原有诊断/日志。
- 时间语义与文本语义保持一致：entries 的毫秒边界与既有 `VisionEntry` 一致（`0 <= start <= end`），`_filter_subtitle_text`/`clean_transcript` 结果对同一输入保持一致；不因缓存、合并或门控丢失时间范围或在未扫描完时静默截断。

---

## 10. 离线验证、测试与 fake runner

- 完整测试套件（仓库根目录）：

  ```powershell
  .venv\Scripts\python.exe -m pytest -q -rs
  .venv\Scripts\python.exe -m pytest tests/test_agent_e2e.py -q
  ```

  `test_agent_e2e.py` 使用 `tmp_path` 临时数据目录、真实子进程 `python -m app.agent_cli` 与 `python -m app.mcp_server --transport stdio`，不访问网络、不调用付费服务、不写仓库 `data/`。环境缺少 `bash` 时 `tests/test_skill_wrapper_state.py` 中两条既有包装脚本用例会被标记为环境性 skip（`bash is not available`），与 Agent 原生层无关。

- **fake runner（仅测试/嵌入）**：设置 `VIVID_AGENT_RUNNER=app.agent.testing:fake_run_quickread` 后，worker 不下载媒体、不加载模型，而是按 `source` 生成符合契约的合成工件（`transcript.segments.json`、带 `degradation` 的 `summary.json`、`run_state.json`、`metadata.json`、`quickread.md`、`vector_source/*`、`thumbnail.png`）。`fake://` 源模式：
  - `fake://ok`：正常完成，`degraded=false`，2 段 whisper 时间轴；
  - `fake://degraded`：正常完成但摘要/校准为 `rule-based fallback`（`degraded=true`, `provider_fallback=true`, `strategy=rule_based_fallback`, reason `summary_provider_not_configured`）；
  - `fake://fail`：写出 `transcription` 检查点后抛 `VividError` → 任务 `failed`（`pipeline_failed`），可 `resume --stage summarize` 验证从父 workdir 重启；fake 仍会按其模式再次失败；
  - `fake://slow`：进入 `running` 后长睡，用于验证等待超时、并发槽与取消；
  - `fake://lock`：抛 `QuickreadLockBusyError` → 任务 `failed`，`error.code="data_dir_busy"`。
  fake runner **不**经由 CLI/MCP 暴露选择；它只通过 `VIVID_AGENT_RUNNER` 环境变量（测试/嵌入）启用。用 fake runner 的示例见 `examples/agent-native/offline_smoke.ps1`，该脚本只写入临时目录并演示 doctor/submit/run/status/result/summary/cancel。
- 不设 `VIVID_AGENT_RUNNER` 时，worker 使用默认 `app.pipeline.orchestrator:run_quickread` 执行真实流水线；这需要真实依赖、模型与（按输入平台）密钥。离线测试套件**未**用真实模型/在线服务验证真实流水线的 worker 端到端路径（见 §12）。

---

## 11. 旧 CLI 与现有入口兼容

旧入口**行为未变**，Agent 原生层是并列新增的：

| 入口 | 命令 | 说明 |
|---|---|---|
| 旧人类 CLI | `python -m app.cli "<source>" --json` | 同步执行并打印 `OrchestratorResult.to_dict()` 的 JSON（缩进）；不带 `--json` 打印渲染后的 markdown；失败时 stdout 打印 `[error] ...` 并退出 1。无任务 id、无持久化任务。`python -m app.cli --help` 可看到完整选项（包括 `--json` 与密钥选项）。 |
| 控制 CLI | `python -m app.control_cli paths` / `doctor` / `quickread ...` | `paths` 与 `doctor` 输出 JSON；`quickread -Source ...` 同步运行。 |
| 脚本包装器 | `scripts/vivid_tool.ps1` / `scripts/vivid_tool.sh`、`skill/vivid-operator/` | 行为不变，不在本期改造范围。 |
| Web UI | `python -m uvicorn app.web:app --host 127.0.0.1 --port 8765` | 任务仍存 `data/web_ui/jobs.json`，与 Agent 任务库互不可见。 |

关系与边界：

- 旧 CLI 的 `--json` 属于 `app.cli`，不要传给 `app.agent_cli`；后者的 stdout 永远是 JSON 信封，没有该开关。
- 两个世界**只共享**全局执行锁（`<data_dir>/.vivid/quickread.lock`）与输出目录约定：同一 data_dir 下旧 CLI、Web 与 Agent 的流水线不会同时执行（会得到锁冲突/`data_dir_busy`）；Agent 任务不会出现在 Web 的 `jobs.json`，Web 任务也不会出现在 Agent 的 SQLite。
- Agent 的 `request` 白名单覆盖了其 CLI/MCP 的全部参数，但不暴露旧 `app.cli` 的所有高级选项（例如 `--vision-api-base`、`--vision-api-key`、`--summary-prompts-file` 等不在 Agent 参数面；请通过环境变量或配置文件提供）。

---

## 12. 已知限制与未核实边界

1. **真实流水线的 worker 端到端未在离线验收中运行**：自动化测试只跑 fake runner / 本地 fake HTTP 响应；真实模型/下载/付费接口的 worker 全流程（`load_settings → build_runtime_options → run_quickread(options, event_callback=...) → result.json`）依赖真实环境，需在有模型与密钥的机器上手工验证。CNKI `cnki/deepseek` 的 Anthropic Messages 请求、`thinking` 关闭/`high` 预算与 SSE 解析均只用离线 fake 响应验证；未对真实 CNKI 网关做自动化 live 验收（延迟、配额、网关细节与真实输出质量需按环境实测），不替代对真实工件的检查。
2. **仅 stdio 传输**：没有 HTTP/SSE/WebSocket MCP；没有远程多用户、鉴权、租户、网络队列或分布式 worker。
3. **Web 与旧 CLI 任务不在 Agent 任务库**：不做 Web→Agent 桥接，不迁移 `data/web_ui/jobs.json`；反之亦然。
4. **不提供的能力**（本期明确不做）：任务优先级、批量提交接口、上传文件接口、任务删除/保留期 GC、压缩导出、失败自动重试/退避（用显式 `retry`）、任务全文搜索、摘要流式 token、说话人分离、帧级时间戳精度、为无时间戳来源伪造时间轴。模型协议面只新增了 Anthropic Messages（用于 DSH `cnki` provider）并保留既有 OpenAI 兼容 chat-completions；不提供其他新供应商协议或自动模型路由（`cnki` 失败时按配置顺序尝试其他已启用且密钥可用的 OpenAI 兼容 provider，再规则回退）。
5. **取消边界**：只终止本机 worker 进程树并停止后续阶段写入；已发出的远端 ASR/LLM/OCR 请求无法撤回或退款。
6. **PID 复用的残余风险**：恢复判定使用 PID 存活（Windows `OpenProcess + WaitForSingleObject` / POSIX 信号探测）+ 心跳过期双判据；PID 被无关进程复用且心跳缺失时可能误判为存活。
7. **平台验证范围**：本机在 Windows 上验证（`taskkill /T /F`、`DETACHED_PROCESS` 派生等）；POSIX 分支（`start_new_session=True`、进程组信号）已实现但未在 Linux/macOS 主机上执行验证。
8. **时间轴来源限制**：Ears4、B 站官方字幕等只回文本的后端不产生时间轴（`unavailable`, `backend_no_timestamps`）；Paraformer 无 FunASR 毫秒时间戳时只能给出 chunk 级时间范围；OCR 时间轴依赖采样间隔，不是帧级。
9. **摘要/校准降级语义**：`provider="rule-based fallback"` 的 `provider` 文本与既有统计口径保持不变；长文走分层会发出多次 provider 调用（成本随块数增加）；`llm_max_chars` 仍是单次请求预算。旧结果缺 `degradation` 时只能合成 `legacy=true, truncated=null` 的保守占位，真实截断状态不可追溯。
10. **OCR 统计不经 Agent 投影**：`stats` 只在视觉引擎返回值/日志中可见；CLI/MCP 结果没有 `ocr_stats` 字段。ROI/门控的默认参数是代码层 `VisionRequestConfig` 的默认值，不是 Agent CLI/MCP 开关。
11. **环境性 skip**：本机缺少 `bash` 时技能包装脚本的两条既有测试按条件 skip；核心 Agent 原生验收（CLI、MCP、运行时、时间轴、长文摘要/降级、OCR、E2E）不被跳过。
12. **`.env` 不自动加载**：必须在进程环境或 MCP 客户端 `env` 中提供变量；`examples/agent-native/mcp.json` 不含密钥，仅含路径/运行时参数。
13. **`artifact --max-bytes` / `vivid_read_artifact.max_bytes` 按字节预算、字符边界截断**：实现先流式校验整个工件为严格 UTF-8 文本（拒绝任意位置的非 UTF-8 字节、末尾不完整序列与 NUL），再取前 `N` 字节并在 UTF-8 字符边界处向前裁剪不完整尾部（`app/agent/projection.py` 的 `_read_validated_utf8_prefix` / `_trim_incomplete_utf8_tail`），因此对含中文等 3 字节/4 字节字符的工件（如 `summary_json`、`quickread_markdown`）在任意 `max_bytes` 下都返回合法 UTF-8 前缀而不会误报 `artifact_not_text`。若 `N` 小于首个字符的字节宽度，`content` 为空字符串且 `truncated=true`。返回元数据：`content` 的 UTF-8 字节数 ≤ `N`（可能因裁剪少 1–3 字节）、`truncated = 文件字节数 > N`、`bytes` 为原文件完整字节数。剩余边界：`max_bytes` 是字节预算而不是字符计数；截断只给原始前缀，不保证是完整 JSON/Markdown（例如截断的 `summary_json` 不能直接 `json.loads`）；CLI `--out` 导出可复制任意类型的完整工件（MCP 无写文件能力，单文件上限仍为 1048576 字节）。离线冒烟脚本同时覆盖默认上限全文读取与在中文中间截断的 `--max-bytes` 读取。
14. **CNKI / Anthropic Messages provider 的边界**：`cnki` provider 使用 `https://coder.cnki.net/KCoder-Claude` + `/v1/messages`、`x-api-key` + `anthropic-version` 请求头；`protocol` 字段显式区分 `openai_chat`（旧默认）与 `anthropic_messages`，`reasoning` 支持 `off`（显式 `thinking: {"type":"disabled"}`）与 `high`（`thinking: {"type":"enabled","budget_tokens":16384}`，`max` 映射为同一预算；`high` 时 `max_tokens` 在思考预算之上另留输出预算并把单次请求超时放宽到至少 600 秒）。响应仅取 `text` 内容块/`text_delta`，忽略 `thinking`/`redacted_thinking` 等；不支持工具调用、多轮对话编排或非文本响应提取。CNKI 凭证只从 `CNKI_API_KEY` 环境变量或只读 DSH credentials `refs.CNKI_API_KEY` 解析，读取/缓存失败不崩溃并以可操作错误（变量名/引用名/路径）呈现，密钥不进入请求参数、日志、事件或产物；`preferences.json` 中不保存 CNKI 密钥。Web UI 的任务提交路径（`default_summary_openai`/选中 provider → runtime options → resolver）使用新配置，但 Web UI 既有“诊断/连通性测试”辅助逻辑仍按 OpenAI chat-completions 发送，不在本次协议适配范围内，因此对 CNKI provider 的该项诊断可能不可用。

---

## 13. 可复制示例与相关文档

- `examples/agent-native/README.md`：示例目录说明与最短调用序列
- `examples/agent-native/mcp.json`：Windows MCP 客户端配置片段（无密钥）
- `examples/agent-native/mcp.posix.json`：Linux/macOS MCP 客户端配置片段（无密钥）
- `examples/agent-native/env.example`：仅 Agent 运行时变量的最小环境文件参考（不含密钥）
- `examples/agent-native/offline_smoke.ps1`：用临时目录 + fake runner 的离线冒烟脚本（doctor → run → status → result → summary → cancel）
- 仓库根 `README.md` 的「Agent 原生入口（CLI + MCP）」：入口索引
- `docs/安装与依赖.md`、`docs/配置说明.md`、`docs/使用示例.md`：既有安装与真实流水线配置
- `skill/vivid-operator/SKILL.md`：既有 skill 包装器（未改动）


---

## 13. 模型目录、上下文配置与双协议诊断（vivid-model-config/2）

本版新增统一的模型目录与上下文预算配置（`configs/models/catalog.json`，schema `vivid-model-config/2`；缺失时所有旧行为保持 legacy 不变）。配置示例见 `configs/models/catalog.example.json`，字段说明见下文。

### 13.1 配置与能力

- provider 声明 `api`（`openai_chat` | `anthropic_messages`）、`base_url`、`api_path`、`api_key_env`、`credential_sources`（`env` → 本地 `configs/secrets/provider_keys.json` → 只读 DSH `refs.*`）、`dsh_ref`、非敏感 `headers`、`compat`。
- model 声明 `context_window`、`max_output_tokens`、`input_modalities`、`reasoning`（`default` + `levels`，每级 `wire` 映射与可选 `budget_tokens`）、`timeouts`。未声明 `context_window` 的模型为 **unprofiled**，按 legacy 预算/请求形状处理。
- 角色选择：`selected.summary` / `selected.calibration`（null 时继承 summary）/ `selected.vision`，可带 `reasoning` 与 `fallbacks`（vision 不支持 fallbacks）。
- 默认值：`defaults` 可覆盖 `max_output_tokens`(8192)、`safety_margin_tokens`(256)、`min_input_tokens`(128)、`image_tokens`(2048)、`vision_max_output_tokens`(2048)、`reasoning_floor_seconds`(600)。

### 13.2 环境变量（全部可选）

| 变量 | 说明 |
|---|---|
| `VIVID_MODELS_CONFIG_FILE` | catalog 路径，默认 `<repo_root>/configs/models/catalog.json`；文件不存在即 legacy |
| `VIVID_SUMMARY_MODEL_REF` / `VIVID_CALIBRATION_MODEL_REF` / `VIVID_VISION_MODEL_REF` | 任务级模型引用覆盖（`provider/model`） |
| `VIVID_SUMMARY_REASONING` / `VIVID_CALIBRATION_REASONING` / `VIVID_VISION_REASONING` | 等级覆盖：`off`、`low`、`medium`、`high`、`xhigh`、`max`（须为模型声明的等级） |
| `VIVID_LLM_MAX_CHARS` | 正整数为硬上限（默认 8000）；`0` = auto，仅按 token 预算决定输入预算 |

Agent CLI `submit` / `run` 对应参数：`--summary-model-ref`、`--calibration-model-ref`、`--vision-model-ref`、`--summary-reasoning`、`--calibration-reasoning`、`--vision-reasoning`、`--llm-max-chars 0`。Web 表单可提交同名字段，经 `web_worker` 的 `Settings`/`values` 传到 `RuntimeOptions` 与 resolver。任务级**不**接受 `models_config_path`/`models_file`（catalog 路径由部署环境决定）。

### 13.3 Web API（`/api/models/*`，JSON）

成功为 `{"ok": true, ...}`；失败为 `{"ok": false, "error": {"code", "message", "details"?}}`（400 校验/语义、404 资源不存在、409 revision 冲突、429 诊断并发占用、500 内部错误且不含堆栈/密钥）。

| 方法/路径 | 说明 |
|---|---|
| `GET /api/models/catalog[?provider=&role=&llm_max_chars=]` | provider/model 视图 + `selected` + `resolved`（三角色，calibration 继承标记）+ `validation`；catalog 缺失时 `mode:"legacy"` 并给 legacy 预览 |
| `PUT /api/models/catalog` | body `{"expected_revision": n, "catalog": {...}}` 或 `If-Match: "n"`；严格校验（未知字段 error、拒绝 `api_key/secret/token` 等字面量密钥）；revision 自增并原子写入；冲突 409 `model_config_revision_conflict` |
| `POST /api/models/catalog/validate` | body `{"catalog": {...}, "strict": false}`；不落盘；校验失败仍 HTTP 200 且 `ok:false` 附 issues 与 `preview.resolved`；非 JSON/非对象 400 |
| `POST /api/models/catalog/migrate` | `{"dry_run": true, "overwrite": false, "profiles": {...}?}`；默认 dry-run；已存在且未 overwrite → 409 `catalog_exists`；覆盖前备份 `catalog.json.bak-<ts>` |
| `POST /api/models/selection` | `{"role":"summary|calibration|vision","selection":{...}|null,"expected_revision":n?}` → revision/selected/resolved；清空 summary 会同时清空显式 calibration |
| `GET /api/models/resolved/{role}` | 解析结果（model_ref/protocol/reasoning_level/selection_source/capabilities/budget/credential/warnings）；无可用选择 → 404 `no_model_selected` |
| `POST /api/models/diagnostics`（别名 `/test`） | `{"purpose":"summary|vision","model_ref"?,"reasoning"?,"use_selected":true,"api_key"?（write-only）,"timeout_seconds":1..120}`；经 `ChatGateway` 按所选 provider 协议发**一次**最小请求（vision 带内嵌 1×1 PNG）；provider 失败为 HTTP 200 + `ok:false` + `error{code,message,retryable,http_status,protocol}`；同一时刻仅一个诊断，否则 429 `diagnostic_busy`；绝不回显 `api_key` |
| `GET /api/models/providers/{id}/credential-status` | 仅 `configured/source/env_name/dsh_ref/secret_store_entry`（+错误提示文本，不含值）；未知 provider 404 |
| `PUT /api/models/providers/{id}/secret` | `{"api_key":"..."}`（write-only）写入本地 secret store；仅当 provider 的 `credential_sources` 含 `secret_store`；响应只给状态 |
| `DELETE /api/models/providers/{id}/secret` | 移除 secret store 条目，返回 `removed` 与最新状态 |

旧接口兼容：`/api/preferences/summary-openai`、`/api/preferences/vision-openai` 在 catalog 存在且 (base_url, model) 命中已有 provider/model 时，把 `selected.summary` / `selected.vision` 同步到该模型（响应追加 `catalog_bridge: "updated"|"unmatched"|"not_configured"` / `model_ref` / `revision`；不创建新 catalog 模型）；`/api/preferences/summary-providers/select` 同理；`/api/bootstrap` 追加 `models_summary`，`options` 追加 `model_reasoning_levels` 与 `models_summary`（旧字段不变）。
旧诊断 `/api/diagnostics/summary-openai`、`/api/diagnostics/vision-openai`：表单显式给出旧字段时仍走原 OpenAI 兼容逻辑（响应追加 `deprecated:true, use:"/api/models/diagnostics"`）；表单为空且 catalog 有可用选择时改走 `models_test` → `ChatGateway`，按所选 provider 协议（Anthropic 或 OpenAI）诊断并返回旧字段形状 + `protocol/model_ref/latency_ms/text_preview/usage`。

- Web 访问边界：仍按本地模型运行（`uvicorn 127.0.0.1`）。`app/web.py::WriteOriginGuardMiddleware` 在 ASGI 层对**所有** HTTP 请求校验 `Host` 主机名（默认只允许回环 `127.0.0.1` / `localhost` / `::1`；其它名字须通过 `VIVID_WEB_ALLOWED_HOSTS`（逗号分隔，支持 `host:port` 与 `*.suffix`）或 `VIVID_WEB_HOST` 监听主机别名显式配置），非允许 Host 返回 403 `host_not_allowed`、畸形/缺失/重复 Host 返回 400 `host_header_invalid`——这是对 DNS rebinding 的防护。写请求（PUT catalog/selection/secret、diagnostics 与旧写端点）另受同源校验：跨源 `Origin`/`Referer`/`Sec-Fetch-Site`、`Origin: null`、任何 `text/plain` 写返回 403（`cross_origin_write_forbidden` / `text_plain_write_forbidden`），回环 Host 下的 Vite `http://127.0.0.1:5173` / `http://localhost:5173` 开发 Origin 仍放行；无来源头的本机非浏览器客户端（curl/CLI/MCP）在 Host 合法时照常。测试进程内 Starlette `TestClient` 的 `Host: testserver` 由 `tests/conftest.py` 通过 `VIVID_WEB_ALLOWED_HOSTS` 声明，产品默认不含它。诊断有并发锁与 `timeout_seconds≤120` 上限。
- `python -m app.control_cli vision-select-config` 在 catalog 存在且 `(api_base, model)` 命中时同步 `selected.vision`（输出追加 `catalog_bridge/model_ref/catalog_revision`）；`vision-upsert-config` 新增可选 `--protocol`、`--reasoning`（默认保留旧值），保存旧 store 并尽力桥接同名匹配的 catalog 模型（不修改已声明能力字段，不创建新 provider）。

### 13.4 Agent CLI `models` 子命令（`python -m app.agent_cli models ...`）

全部返回既有 JSON 信封（`command` 为 `models.list`、`models.show`、`models.resolve`、`models.validate`、`models.select`、`models.test`）；除 `models test` 外均只读/离线。

| 命令 | 说明 |
|---|---|
| `models list [--provider ID] [--role summary|calibration|vision]` | 目录 + selected/resolved/validation（`provider` 过滤 providers，`role` 只保留该角色引用的 provider/model，resolved 仍三角色） |
| `models show MODEL_REF` | 单模型详情 + provider 摘要 + `resolved_preview` |
| `models resolve --role ROLE [--reasoning LEVEL] [--llm-max-chars N]` | 解析结果与 BudgetPlan 预览（覆盖等级保留主选择的 fallbacks；不支持的等级返回 `resolved:false` + `selection_errors`） |
| `models validate [--strict]` | `data.validation{ok,errors,warnings}`；有 error 时 `ok:false`、`error.code="model_config_invalid"`、**退出码 4** |
| `models select --role ROLE --model REF [--reasoning LEVEL] [--fallback REF[:LEVEL] ...] [--expected-revision N]` / `--clear` | 写 catalog 并 revision 自增；stale revision → 退出码 4 `model_config_revision_conflict`；校验失败 → 退出码 2 `model_config_invalid`（details.issues） |
| `models test --role summary|vision [--model REF] [--reasoning LEVEL] [--timeout S]` | 唯一联网探测（等价 `/api/models/diagnostics`）；`data.ok` 表示诊断结果；失败详情在 `data.error{code,message,retryable,http_status,protocol}`；信封仍 `ok:true`（查询本身成功） |

退出码沿用 agent CLI 表（2 usage/invalid_argument、3 not found、4 conflict/validation），模型相关错误码带显式退出码。

### 13.5 MCP 新工具（保留原 14 个）

| 工具 | 输入 | 语义 / annotations |
|---|---|---|
| `vivid_models_list` | `{provider?: string, role?: summary|calibration|vision}` | 同 GET catalog；readOnly=true, openWorld=false |
| `vivid_models_resolve` | `{role (required), reasoning?, llm_max_chars?: int ≥0}` | resolved + budget；readOnly=true, openWorld=false |
| `vivid_models_test` | `{role: summary|vision (required), model_ref?, reasoning?, timeout_seconds?: 1..120}` | 单次最小网络探测；readOnly=false, destructive=false, idempotent=true, **openWorld=true** |

`vivid_submit` schema 追加 `summary_model_ref`/`calibration_model_ref`/`vision_model_ref`（`^[a-z0-9][a-z0-9_-]{0,63}/.+$`，≤200）、`summary_reasoning`/`calibration_reasoning`/`vision_reasoning`（enum 6 级），`llm_max_chars` 最小值改为 0。子模块参数校验同样在 `validate_request`：非法 ref/等级/负值 → `invalid_argument`；任何 `api_key`/`secret`/`models_config_path` 字段继续被拒绝且不回显。MCP 不提供目录写入/选择/迁移工具。

### 13.6 doctor 模型摘要

`python -m app.agent_cli doctor` 的 `backends.models`（`app.control_cli doctor` 顶层 `models`）包含：

```json
{
  "catalog": {"exists": true, "path": "…/catalog.json", "mode": "catalog", "revision": 1, "validation_ok": true, "error_count": 0, "warning_count": 0},
  "selected": {"summary": "cnki/deepseek@high", "calibration": "cnki/deepseek@high(inherited)", "vision": "cnki/deepseek@off"},
  "resolved": {"summary": {"mode":"declared","protocol":"anthropic_messages","model_ref":"cnki/deepseek","reasoning_level":"high","selection_source":"catalog.selection","budget":{…},"warnings":[]}, "calibration": {…}, "vision": {…}},
  "providers": [{"id":"cnki","api":"anthropic_messages","enabled":true,"credential":{"configured":true,"source":"env"},"models":["deepseek","KCoder","glm"]}]
}
```

只读、离线、不建库；`secrets_present` 仍只含原 5 个键，models 摘要只给布尔/ID/模型名/预算数字，不含任何密钥值。catalog 缺失或损坏时 `validation_ok:false`、`error_count>0`，doctor 本身不失败。

### 13.7 迁移

```powershell
python -m app.model_admin migrate --dry-run            # 只预览（默认）
python -m app.model_admin migrate --apply              # 原子写 configs/models/catalog.json（已存在需 --overwrite/--force，先备份）
python -m app.model_admin validate --strict
python -m app.model_admin_cli view                      # 或 python -m app.model_admin view
```

迁移不修改旧 `summary/providers.json`、`vision/api_configs.json`、`web_ui/preferences.json`，不复制任何明文 `api_key`；CNKI deepseek 带确认的能力档（800000/8192/text+image/off·high·max），其余模型 unprofiled。

## 14. 新版 Web UI 与 Agent 原生层的关系

- 新版前端（`/`，源码 `web/`，构建产物 `app/web_ui_dist/`）只是 Agent 原生应用服务的一层**本机可视化**：它调用的仍是 `app/web_models.py`（`/api/models/*`）、既有 `/api/jobs*`、以及 `app/web_ui/__init__.py` 中两个薄投影（`/api/ui/jobs*`、`/api/ui/jobs/{id}/artifacts*`）和一个非持久化预算预览适配（`/api/ui/models/resolve/{role}`）。不新增任务存储，不改 CLI/MCP 的 `JobView`、工件边界或模型目录契约。
- 旧版单页界面保存在 `/legacy`；旧 `/api/bootstrap`、`/api/jobs`、`/api/preferences/*`、`/api/diagnostics/*` 行为不变。
- Agent 侧（CLI `jobs`、MCP 工具）与 Web 侧看到的是**同一份** `data/web_ui/jobs.json` 任务历史：Web 新建的任务可被 `python -m app.agent_cli jobs get <job_id>` 读取，Agent 提交的任务也会出现在 Web 列表（`/api/ui/jobs` 支持 `q/filter/sort/page/page_size`）。注意 `GET /api/ui/jobs` 是面向界面的列表投影（含 `stats.attention` = failed + 降级完成），Agent 请继续使用稳定契约的 `app.agent.service` / CLI / MCP 视图。
- 安全：`/api/ui/bootstrap` 不含任何密钥字段；`/api/ui/jobs/{id}/artifacts*` 只列出解析后仍位于任务 `workdir` 内的白名单工件（越界路径、未知名称一律 404），文本预览按字节上限读取并在多字节字符边界安全截断，二进制 415；模型目录保存仍由 `AdminService.save` 的 `secret_field_forbidden` 拒绝密钥字段。界面中的只写密钥输入走 `PUT /api/models/providers/{id}/secret`，仅在该 provider 的 `credential_sources` 含 `secret_store` 时可用。
- 删除任务的清理口径（详见 [docs/ui.md](ui.md) §3.1）：`DELETE /api/jobs/{id}` 无论 `delete_files` 取值都会删除该任务的两个**内部临时副本**——worker 暂存目录 `data/web_ui/workers/<job_id>/`（含 `result.json` 完整结果副本、events/stdout/stderr）与上传输入副本 `data/web_ui/uploads/<uuid>-<name>`；`delete_files=false` 仅保留最终输出 `workdir/artifacts`，`delete_files=true` 连同最终输出一并删除且不可恢复。`jobs.json` 历史记录在两种模式下都移除；用户原始素材、其它任务的 worker/uploads 与保留的输出目录不会被触碰。正在运行的任务仍不可删除（409），不存在的任务仍 404。
- 无 CDN / 外部字体依赖：运行期不需要 Node.js，只需仓库内已构建的 `app/web_ui_dist/` 与 Python 依赖。构建见 [docs/ui.md](ui.md)。
