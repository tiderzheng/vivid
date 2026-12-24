<div align="center">
  <img src="docs/assets/vivid-banner.svg" alt="Vivid · 瞬知" width="100%">
  <p><strong>把视频，变成可读、可检索、可追溯的知识。</strong></p>
  <p>
    <a href="README.en.md">English</a> · <strong>简体中文</strong>
  </p>
  <p>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white">
    <img alt="React 18" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=0b1f26">
    <img alt="Vite 5" src="https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white">
    <img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-64748b">
  </p>
</div>

**Vivid（瞬知）** 是一个本地优先的视频理解工作台：输入视频链接或本地音视频，自动完成转写 / OCR、时间轴对齐、结构化摘要、双语校准，并保存可复用的工件。它同时提供 **Web 界面**、**机器可读 CLI**、**MCP server** 与 skill 包装器，适合人使用，也适合让 AI Agent 稳定调用。

> 本项目只负责本地任务编排与数据；真正执行下载、转写和模型推理时，会按你的配置访问对应平台、模型服务，或使用本机 Whisper / 本地视觉模型。

![Vivid 任务工作台](docs/assets/vivid-dashboard.png)

<p align="center"><sub>界面预览：任务工作台与结构化摘要</sub></p>

## 亮点

- **从链接到笔记的一条龙** — Bilibili、抖音、常见站点（yt-dlp）与本地媒体统一入口。
- **双协议一等支持** — OpenAI-compatible Chat Completions 与 Anthropic Messages 共用一套 `ChatGateway`；支持文本与图片输入、流式/非流式、reasoning wire、统一错误分类与脱敏。
- **懂上下文的模型配置** — `vivid-model-config/2` 声明 `context_window`、`max_output_tokens`、输入模态、reasoning 等级与 wire、超时与 fallback；预算会真实影响长文分块和请求上限，不只是展示。
- **诚实的失败与降级** — OCR 空帧、静音、空转写不会伪造成功；所有降级都带 `degradation`、覆盖率与原因码。
- **Agent 原生** — JSON 信封 CLI（17 个子命令）与 17 个 MCP 工具共享 SQLite 任务库，支持后台任务、取消、重试、断点续跑。
- **现代 Web 工作台** — React 18 + TypeScript + Vite，任务工作台、结果五标签、模型与上下文设置、批量导出；跟随系统主题，键盘与移动端可用。
- **本地优先与安全默认** — 默认只监听回环，Host allowlist、同源写校验、上传类型/大小白名单、URL/文件路径边界、密钥不回显；不包含任何 API Key 或登录 Cookie。

## 工作流

```mermaid
flowchart LR
    A[视频链接 / 本地文件] --> B[来源识别与获取]
    B --> C[字幕 / 音频转写 / 视频 OCR]
    C --> D[时间轴 + 逐字稿]
    D --> E[分层摘要 / 中英校准]
    E --> F[Markdown · JSON · 文本 · 向量源工件]
```

1. **获取**：Bilibili 优先官方字幕，必要时媒体回退；抖音使用真实浏览器会话；其它站点走 `yt-dlp`；本地文件直接读取。
2. **转写 / OCR**：内部 `faster-whisper`（默认 `large-v3-turbo`），可切换中文 `paraformer-zh`；OCR 抽帧后经 OpenAI-compatible 或 Anthropic Messages 视觉模型识别；可选 Ears4 / Eyes 回退。
3. **理解**：按模型上下文预算自动分块，生成概览、关键要点、争议、建议与点评；中英文校准共用模型目录配置；失败或截断有显式降级信息。
4. **产出**：生成 `quickread.md`、`summary.md/json`、`transcript.txt`、`metadata.json`，以及 `vector_source/` 下的 `document.json`、`chunks.jsonl`、`manifest.json`。

## 快速开始

### 环境要求

| 依赖 | 用途 |
|---|---|
| Python **3.10+** | 主程序、CLI、Web 后端 |
| **ffmpeg** | 音视频解码与抽帧 |
| Chrome / Edge（可选） | 抖音浏览器路径（Playwright 随依赖安装） |
| Node.js 18+（可选） | 仅在修改 `web/` 或重新构建 SPA 时需要；运行时不需要 |
| 模型服务凭据（可选） | 配置了外部摘要/OCR provider 时需要；可改用本地模型 |

### 安装

```bash
git clone https://github.com/tiderzheng/vivid.git
cd vivid
python -m venv .venv
```

```powershell
# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 开发和测试
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

```bash
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
```

Windows 也可以让仓库包装脚本自动创建 `.venv` 并安装依赖：

```powershell
.\scripts\vivid_tool.ps1 -Action doctor
.\scripts\vivid_tool.ps1 -Action quickread -Source "https://www.bilibili.com/video/BVxxxx"
```

### 第一次运行

```powershell
# 检查环境（JSON 信封输出，方便人看也方便脚本消费）
.venv\Scripts\python.exe -m app.agent_cli doctor --pretty

# 旧同步 CLI：直接处理一个来源
.venv\Scripts\python.exe -m app.cli "https://www.bilibili.com/video/BVxxxx" --format both

# 处理本地文件
.venv\Scripts\python.exe -m app.cli "D:\videos\demo.mp4" --platform local --format both --json
```

首次使用 Whisper/Paraformer 时会自动下载模型（除非已在本机缓存）。抖音下载需要本机安装 Chrome 或 Edge。

### 启动 Web UI

```powershell
.venv\Scripts\python.exe -m uvicorn app.web:app --host 127.0.0.1 --port 8765
```

打开 <http://127.0.0.1:8765>。新版界面在 `/`，旧版兼容界面在 `/legacy`。生产构建已随仓库放在 `app/web_ui_dist/`，运行不需要 Node.js。

## 模型与上下文配置

Vivid 的模型配置由 `configs/models/catalog.json` 描述，schema 为 `vivid-model-config/2`；完整示例见 [`configs/models/catalog.example.json`](configs/models/catalog.example.json)。

| 字段 | 说明 |
|---|---|
| `api` | `openai_chat`（OpenAI-compatible）或 `anthropic_messages`（Anthropic Messages） |
| `base_url` / `api_path` | provider 地址；Anthropic Messages 自动拼接 `/v1/messages` |
| `api_key_env` 等 | 只声明凭据来源**名称**；可来自环境变量、本地 secret store 或只读 DSH credential refs |
| `context_window` | 模型上下文窗口，用于输入预算与长文分块 |
| `max_output_tokens` | 输出上限，含 reasoning 预算与输出预留 |
| `input_modalities` | `text` / `image`；用于判断模型是否能承担 OCR 视觉角色 |
| `reasoning` | 默认等级与 `off/low/medium/high/xhigh/max` 的 wire 映射、可选思考预算 |
| `timeouts`, `compat` | 角色超时、协议兼容开关（如 `anthropic_version`、`max_tokens_field`） |
| `fallbacks` | 主模型失败时按顺序尝试的模型引用 |

- 摘要（`summary`）、校准（`calibration`）与画面识别（`vision`）分别解析角色配置；校准缺省时可继承摘要。
- 预算计划（`BudgetPlan`）决定有效输入字符上限、单块要点上限、请求 `max_tokens` 与超时；`unprofiled`（未声明能力）的模型保持 legacy 行为。
- 修改方式：在 Web **设置 → 模型与上下文** 中编辑与校验，或使用：
  ```powershell
  .venv\Scripts\python.exe -m app.model_admin_cli view
  .venv\Scripts\python.exe -m app.model_admin_cli validate --strict
  .venv\Scripts\python.exe -m app.model_admin_cli resolve --role summary
  .venv\Scripts\python.exe -m app.model_admin_cli migrate --dry-run
  ```
- 随仓库的 `catalog.json` 当前包含一个 Anthropic Messages provider（`cnki`，模型 `deepseek`；摘要/校准 `reasoning=high`，OCR `reasoning=off`）以及 SiliconFlow 等 OpenAI-compatible provider。**目录中没有任何密钥**；请按你的服务修改 `base_url`、模型 id 和环境变量名。
- 若没有 catalog 文件，旧的 `configs/summary/providers.json`、`configs/vision/api_configs.json` 与 Web 偏好继续生效。

环境变量清单见 [`.env.example`](.env.example)。常用项：

| 变量 | 用途 |
|---|---|
| `CNKI_API_KEY` / `DSH_HOME` | 随仓库默认 Anthropic provider 的凭据；可选只读回退到 DSH credentials |
| `SILICONFLOW_API_KEY`, `DASHSCOPE_API_KEY`, `VIVID_VISION_API_KEY` | OpenAI-compatible 服务凭据 |
| `VIVID_MODELS_CONFIG_FILE` | 指定另一个模型目录路径 |
| `VIVID_SUMMARY_MODEL_REF`, `VIVID_VISION_MODEL_REF`, `VIVID_*_REASONING` | 运行时覆盖角色模型与推理等级 |
| `VIVID_DATA_DIR` | 数据根目录，默认 `./data` |
| `VIVID_WEB_ALLOWED_HOSTS` | 非回环访问 Web UI 时显式允许的 Host 名 |
| `VIVID_BILI_COOKIE` / `BILI_SESSDATA` | 可选的 Bilibili 登录态；不要提交到仓库 |

> **密钥只从运行时环境 / 本地 secret store / 只读 DSH refs 读取。** 不要把 API Key、Cookie 或 `configs/secrets/` 提交到 Git。未配置可用 LLM 时，摘要会走规则降级并显式标记；OCR/转写结果仍会保存。

## Agent 原生接口

激活虚拟环境后，可直接使用 `python -m app.agent_cli ...` 与 `python -m app.mcp_server --transport stdio`；下面的 Windows 示例显式写出 `.venv` 下的解释器路径。

### 机器可读 CLI

```powershell
# 提交异步任务并立即拿到 job id
.venv\Scripts\python.exe -m app.agent_cli submit "D:\videos\demo.mp4" --platform local --format both --project-name demo --pretty

# 等待、查询与读取
.venv\Scripts\python.exe -m app.agent_cli wait job_xxx --timeout 300
.venv\Scripts\python.exe -m app.agent_cli status job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli summary job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli segments job_xxx --offset 0 --limit 200 --pretty
.venv\Scripts\python.exe -m app.agent_cli artifacts job_xxx --pretty
```

- stdout 永远是一个 JSON 信封（`--pretty` 只控制缩进）；日志与错误走 stderr。
- 子命令：`doctor / submit / run / list / status / wait / events / result / transcript / summary / segments / artifacts / artifact / cancel / resume / retry / models`。
- 任务状态保存在本机 SQLite（默认 `data/agent/agent.db`），支持取消、重试与从检查点续跑；CLI 与 MCP 共用同一个 `AgentService`，看到同一批任务。

### MCP

```powershell
.venv\Scripts\python.exe -m app.mcp_server --transport stdio
```

提供 17 个 `vivid_*` 工具（`vivid_submit`、`vivid_status`、`vivid_wait`、`vivid_summary`、`vivid_segments`、`vivid_artifacts` 等）与 `vivid://jobs/{job_id}/...` 资源。客户端配置片段见 [`examples/agent-native/`](examples/agent-native/README.md)，离线冒烟脚本见 [`examples/agent-native/offline_smoke.ps1`](examples/agent-native/offline_smoke.ps1)。

完整协议、错误码、退出码与调用示例：[`docs/agent-native.md`](docs/agent-native.md)。

## Web 工作台

- **任务工作台**：搜索、状态筛选（全部 / 进行中 / 已完成 / 需处理）、排序、分页、多选与 ZIP 导出。
- **新建任务**：多行 URL 批量解析与平台识别、本地文件拖拽上传、预设、项目名、AI / 推理等级覆盖、转写与 OCR 高级选项。
- **结果阅读**：概览、逐字稿时间轴（搜索、点击定位）、中英校准、工件预览/下载、运行日志；明确展示降级范围与原因。
- **任务控制**：取消、重试、从可用检查点续跑、删除；删除可选择是否保留最终输出目录。
- **设置中心**：AI 服务、模型与上下文（能力、预算预览、诊断、凭据状态、目录编辑/校验）、转写与 OCR、Bilibili 扫码登录、存储与输出。
- **体验**：跟随系统明暗主题（手动选择会持久化）、键盘快捷键（`/` 搜索、`N` 新建、`Esc` 关闭）、ARIA 语义与焦点管理、≤720px 移动端 44px 触控目标。

修改前端源码后重新构建（Node.js 18+）：

```powershell
.\scripts\build_web_ui.ps1 -Install
# 或
npm --prefix web ci
npm --prefix web run build
```

开发模式：先启动后端，再运行 `npm --prefix web run dev`（Vite 5173 代理 `/api`、`/files` 到 8765）。详细 API 对照、无障碍说明与限制见 [`docs/ui.md`](docs/ui.md)。

## 输出工件

| 路径 | 内容 |
|---|---|
| `data/<项目名>/artifacts/quickread.md` | 可直接阅读的 Markdown 摘要 |
| `data/<项目名>/artifacts/summary.md` / `summary.json` | 结构化摘要、降级元数据 |
| `data/<项目名>/artifacts/transcript.txt` | 带时间轴的逐字稿 |
| `data/<项目名>/artifacts/metadata.json` | 运行元数据、回退与诊断 |
| `data/<项目名>/artifacts/calibrated*.md` | 中英文校准稿（如已启用） |
| `data/<项目名>/vector_source/document.json` | 面向 RAG 的全文与分段 |
| `data/<项目名>/vector_source/chunks.jsonl` | 可嵌入的文本块 |
| `data/<项目名>/vector_source/manifest.json` | 工件索引与元数据 |

路径可通过 `--data-dir` / `VIVID_DATA_DIR` 调整。Web 任务的上传副本、worker 暂存目录属于**内部临时数据**，删除任务时始终清理；最终输出目录按 `delete_files` 选择决定是否保留。

## 项目结构

```text
app/
  adapters/          平台、LLM 网关与驱动（openai_chat / anthropic_messages）
  model_config/      模型目录 schema、校验、预算、迁移、凭据与 AdminService
  pipeline/          来源检测、获取、转写、摘要、校准、编排与降级
  subsystems/        转写 / OCR / 摘要的后端、解析器、存储与预设
  agent/             AgentService、SQLite 任务库、worker、投影与错误模型
  web.py             FastAPI Web 应用与任务管理
  web_ui/, web_ui_dist/  SPA 后端投影与构建产物
  agent_cli.py, mcp_server.py, model_admin_cli.py
configs/             模型目录、摘要/OCR/转写/校准预设
web/                 React + TypeScript + Vite 前端源码
docs/                架构、配置、UI、Agent API 与示例文档
examples/agent-native/  MCP 客户端配置与离线冒烟脚本
scripts/             PowerShell / Bash 启动、诊断与构建脚本
skill/               面向 Agent 的 skill 包装器
tests/               pytest 自动化测试（含真实 uvicorn / Chromium / 本地 socket）
```

## 开发与测试

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest tests\test_ui_fixes.py tests\test_security_hardening.py -q

# 前端类型检查 + 构建
npm --prefix web ci
npm --prefix web run build
```

当前验证环境为 Windows 11 + Python 3.11 + Node 22.20 + Chromium；最近一次全量结果为 **1196 passed, 2 skipped**（两个 skip 是既有 `bash is not available` 的测试）。测试默认离线：外部服务使用本地假服务器或受控 stub，不要求真实 API Key。

## 安全与隐私

- 默认只接受回环 Host：`127.0.0.1`、`localhost`、`::1`。需要局域网/反向代理访问时显式设置 `VIVID_WEB_ALLOWED_HOSTS`；通配绑定 `0.0.0.0` 不会自动放开任意 Host。
- 写请求校验 `Origin` / `Referer` / `Sec-Fetch-Site`，拒绝跨源与 `text/plain` 写入；这是针对本地 CSRF 与 DNS rebinding 的防护。
- 上传校验扩展名白名单、0 字节与大小上限，并拒绝 HTML/SVG 等主动内容；`/files` 仅对安全类型内联，其余强制下载与 `nosniff`。
- 模型目录和 API 不回显密钥；`/api/ui/bootstrap` 只返回是否已配置与来源。任务事件、错误和诊断预演经过脱敏。
- Web UI 是单用户本地应用，**没有内置登录/权限系统**。不要直接暴露到不可信网络；如需远程访问，请置于有认证的反向代理之后并设置 Host 允许列表。

## 已知边界

- 平台下载依赖第三方页面结构；Bilibili 登录态、抖音浏览器路径或站点变化时，个别链接可能失败，请以任务错误与日志为准。
- 首次运行会下载或加载本地模型，需要可用磁盘与网络；在线模型/云端 OCR 需要自备兼容凭据。
- Web 界面以 Chromium 验证；未承诺 Firefox/Safari 完全一致。Linux/macOS 的 Bash 包装脚本覆盖少于 PowerShell。
- `tests/` 中与 `bash` 相关的一条测试在 Windows 上会跳过；PyInstaller 打包路径存在，但未在本次发布中提供预编译发行包。
- 项目仍在演进，模型能力与预算相关行为以 `configs/models/catalog*.json` 和实际 `/api/models/resolve` 输出为准。

## 文档

- [安装与依赖](docs/安装与依赖.md)
- [配置说明](docs/配置说明.md)
- [使用示例](docs/使用示例.md)
- [Agent 原生 CLI / MCP](docs/agent-native.md)
- [新版 Web UI](docs/ui.md)
- [贡献指南](CONTRIBUTING.md)
- [需求与验证范围](REQUIREMENTS.md)
- [变更记录](CHANGELOG.md)

## README 设计参考

这份 README 的结构参考了几类成熟开源项目的写法，同时保留 Vivid 自己的内容：

- [Open WebUI](https://github.com/open-webui/open-webui) — 多语言入口、徽章、界面展示与一键 Quickstart 的排布。
- [MarkItDown](https://github.com/microsoft/markitdown) — 先讲清“它解决什么问题”，再给安装、用法和安全注意事项。
- [Whisper](https://github.com/openai/whisper) — 依赖前置、按平台分组的安装命令，以及模型/能力说明的清晰分层。

## License

Vivid 使用 **MIT + NO CLAUDE License（MITNC-1.0，`LicenseRef-MITNC-1.0`）**，详见 [LICENSE](LICENSE)。它对大多数使用者授予 MIT 风格权利，但排除 Anthropic, PBC 及其关联方；因此这是 **source-available** 许可证，而不是 OSI 批准的 open source 许可证。
