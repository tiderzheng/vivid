<div align="center">
  <img src="docs/assets/vivid-banner.svg" alt="Vivid · 瞬知" width="100%">
  <p><strong>Turn video into readable, searchable, traceable knowledge.</strong></p>
  <p>
    <strong>English</strong> · <a href="README.md">简体中文</a>
  </p>
  <p>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white">
    <img alt="React 18" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=0b1f26">
    <img alt="Vite 5" src="https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white">
    <img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-64748b">
  </p>
</div>

**Vivid (瞬知)** is a local-first video understanding workbench. Give it a video URL or a local audio/video file and it produces a timed transcript, OCR where needed, a structured summary, bilingual calibration, and reusable artifacts. It ships with a **web workspace**, a **machine-readable CLI**, an **MCP server**, and a skill wrapper for agents.

> Vivid orchestrates the pipeline locally. Downloads, transcription, OCR, and model inference run against your configured platforms and model providers, or against local Whisper and vision backends.

![Vivid task workspace](docs/assets/vivid-dashboard.png)

<p align="center"><sub>Interface preview: task workspace and structured summary</sub></p>

## Highlights

- **One pipeline from link to notes** — Bilibili, Douyin, generic sites via yt-dlp, and local media through one entry point.
- **First-class OpenAI-compatible and Anthropic Messages support** — both protocols share one `ChatGateway`, with text and image inputs, streaming and non-streaming, reasoning wire mappings, unified errors, and redaction.
- **Context-aware model configuration** — `vivid-model-config/2` describes `context_window`, `max_output_tokens`, input modalities, reasoning levels and wire payloads, timeouts, and fallbacks. Budgets actually drive long-form chunking and request limits.
- **Honest failures and degradation** — empty OCR frames, silence, and empty transcripts are not turned into fake success. Fallbacks carry explicit `degradation`, coverage, and reason metadata.
- **Agent-native interfaces** — a JSON-envelope CLI with 17 commands and 17 MCP tools share one SQLite job store, with background jobs, cancellation, retry, and checkpoint resume.
- **A modern web workspace** — React 18, TypeScript, and Vite; task dashboard, five result tabs, model/context settings, ZIP export, system-aware theme, keyboard support, and mobile layouts.
- **Local-first and secure defaults** — loopback binding by default, Host allowlist, same-origin write checks, upload type/size checks, path containment, and write-only credentials. No API keys or login cookies are stored in this repository.

## How it works

```mermaid
flowchart LR
    A[Video URL / local file] --> B[Source detection and acquisition]
    B --> C[Subtitles / audio transcription / video OCR]
    C --> D[Timeline and transcript]
    D --> E[Layered summary and bilingual calibration]
    E --> F[Markdown · JSON · text · vector-source artifacts]
```

1. **Acquire** — Bilibili uses official subtitles first and falls back to media; Douyin uses a real browser session; other sites use `yt-dlp`; local files are read directly.
2. **Transcribe / OCR** — internal `faster-whisper` (default `large-v3-turbo`), with optional Chinese `paraformer-zh`; OCR samples frames and calls an OpenAI-compatible or Anthropic Messages vision model; optional Ears4 / Eyes fallbacks remain available.
3. **Understand** — input is chunked against the model context budget to produce an overview, key points, controversies, action suggestions, and a short comment. Chinese/English calibration shares the model catalog. Truncation or provider failure is reported as explicit degradation.
4. **Deliver** — files include `quickread.md`, `summary.md/json`, `transcript.txt`, `metadata.json`, and `vector_source/` (`document.json`, `chunks.jsonl`, `manifest.json`).

## Quick start

### Requirements

| Dependency | Purpose |
|---|---|
| Python **3.10+** | application, CLI, web backend |
| **ffmpeg** | audio/video decoding and frame extraction |
| Chrome or Edge (optional) | Douyin browser path (Playwright is installed with the Python dependencies) |
| Node.js 18+ (optional) | only for editing `web/` and rebuilding the SPA; not needed at runtime |
| Model credentials (optional) | required only for configured external summary or OCR providers; local models can be used instead |

### Install

```bash
git clone https://github.com/tiderzheng/vivid.git
cd vivid
python -m venv .venv
```

```powershell
# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements.txt
# development and tests
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

```bash
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
```

On Windows, the repository wrapper can create `.venv` and install dependencies for you:

```powershell
.\scripts\vivid_tool.ps1 -Action doctor
.\scripts\vivid_tool.ps1 -Action quickread -Source "https://www.bilibili.com/video/BVxxxx"
```

### First run

```powershell
# environment check (JSON envelope, suitable for humans and scripts)
.venv\Scripts\python.exe -m app.agent_cli doctor --pretty

# legacy synchronous CLI
.venv\Scripts\python.exe -m app.cli "https://www.bilibili.com/video/BVxxxx" --format both

# local media
.venv\Scripts\python.exe -m app.cli "D:\videos\demo.mp4" --platform local --format both --json
```

Whisper/Paraformer models download on first use unless already cached. Douyin downloads need Chrome or Edge installed locally.

### Start the web UI

```powershell
.venv\Scripts\python.exe -m uvicorn app.web:app --host 127.0.0.1 --port 8765
```

Open <http://127.0.0.1:8765>. The new SPA is served at `/`; the legacy interface remains at `/legacy`. The production build lives in `app/web_ui_dist/`, so Node.js is not required at runtime.

## Models and context configuration

Vivid describes models in `configs/models/catalog.json` using schema `vivid-model-config/2`. A complete example is in [`configs/models/catalog.example.json`](configs/models/catalog.example.json).

| Field | Purpose |
|---|---|
| `api` | `openai_chat` (OpenAI-compatible) or `anthropic_messages` (Anthropic Messages) |
| `base_url` / `api_path` | provider endpoint; the Anthropic driver appends `/v1/messages` |
| `api_key_env` and related fields | only the **name** of a credential source: environment, local secret store, or read-only DSH credential refs |
| `context_window` | context size used for input budgets and long-form chunking |
| `max_output_tokens` | response limit including reasoning budget and output reserve |
| `input_modalities` | `text` / `image`; used to decide whether a model can fill the OCR vision role |
| `reasoning` | default level, `off/low/medium/high/xhigh/max` wire mappings, optional thinking budget |
| `timeouts`, `compat` | per-role timeouts and protocol compatibility switches |
| `fallbacks` | ordered model fallbacks if the primary provider fails |

- `summary`, `calibration`, and `vision` resolve their own role configuration; calibration may inherit from summary.
- A `BudgetPlan` turns model capabilities into effective character limits, per-chunk note limits, request `max_tokens`, and timeouts. Models without declared capability profiles remain in legacy mode.
- Edit them in **Settings → Models & context**, or from the CLI:
  ```powershell
  .venv\Scripts\python.exe -m app.model_admin_cli view
  .venv\Scripts\python.exe -m app.model_admin_cli validate --strict
  .venv\Scripts\python.exe -m app.model_admin_cli resolve --role summary
  .venv\Scripts\python.exe -m app.model_admin_cli migrate --dry-run
  ```
- The shipped `catalog.json` includes an Anthropic Messages provider (`cnki`, model `deepseek`; summary/calibration use `reasoning=high`, OCR uses `reasoning=off`) plus OpenAI-compatible providers such as SiliconFlow. **The catalog contains no secrets.** Change the endpoint, model id, and credential environment variable names for your own setup.
- If the catalog file is absent, the legacy `configs/summary/providers.json`, `configs/vision/api_configs.json`, and web preferences keep working.

See [`.env.example`](.env.example) for the full environment list. Common variables:

| Variable | Meaning |
|---|---|
| `CNKI_API_KEY` / `DSH_HOME` | credentials for the shipped Anthropic provider; optional read-only fallback to DSH credential refs |
| `SILICONFLOW_API_KEY`, `DASHSCOPE_API_KEY`, `VIVID_VISION_API_KEY` | OpenAI-compatible provider credentials |
| `VIVID_MODELS_CONFIG_FILE` | path to an alternative model catalog |
| `VIVID_SUMMARY_MODEL_REF`, `VIVID_VISION_MODEL_REF`, `VIVID_*_REASONING` | per-run model and reasoning overrides |
| `VIVID_DATA_DIR` | data root, default `./data` |
| `VIVID_WEB_ALLOWED_HOSTS` | hostnames explicitly allowed for non-loopback web access |
| `VIVID_BILI_COOKIE` / `BILI_SESSDATA` | optional Bilibili login state; never commit values |

> **Credentials are read only at runtime**, from the environment, a local secret store, or read-only DSH refs. Do not commit API keys, cookies, or `configs/secrets/`. With no usable LLM credentials, summaries fall back to rule-based output and are marked as degraded; transcription/OCR artifacts are still saved.

## Agent-native interfaces

With the virtual environment activated, use `python -m app.agent_cli ...` and `python -m app.mcp_server --transport stdio` directly; the Windows examples below spell out the `.venv` interpreter path.

### Machine-readable CLI

```powershell
# enqueue and receive a job id immediately
.venv\Scripts\python.exe -m app.agent_cli submit "D:\videos\demo.mp4" --platform local --format both --project-name demo --pretty

# wait, inspect, read results
.venv\Scripts\python.exe -m app.agent_cli wait job_xxx --timeout 300
.venv\Scripts\python.exe -m app.agent_cli status job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli summary job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli segments job_xxx --offset 0 --limit 200 --pretty
.venv\Scripts\python.exe -m app.agent_cli artifacts job_xxx --pretty
```

- stdout is always one JSON envelope (`--pretty` only changes indentation); logs go to stderr.
- Commands: `doctor / submit / run / list / status / wait / events / result / transcript / summary / segments / artifacts / artifact / cancel / resume / retry / models`.
- Jobs live in local SQLite (default `data/agent/agent.db`) and support cancellation, retry, and checkpoint resume. CLI and MCP share one `AgentService` and one job store.

### MCP

```powershell
.venv\Scripts\python.exe -m app.mcp_server --transport stdio
```

Exposes 17 `vivid_*` tools (`vivid_submit`, `vivid_status`, `vivid_wait`, `vivid_summary`, `vivid_segments`, `vivid_artifacts`, and more) and `vivid://jobs/{job_id}/...` resources. Client snippets are in [`examples/agent-native/`](examples/agent-native/README.md); see [`examples/agent-native/offline_smoke.ps1`](examples/agent-native/offline_smoke.ps1) for an offline smoke test.

Full contract, error codes, exit codes, and examples: [`docs/agent-native.md`](docs/agent-native.md).

## Web workspace

- **Task dashboard** — search, status filters (all / running / completed / needs attention), sorting, pagination, multi-select, ZIP export.
- **New task** — multi-URL parsing and platform detection, drag-and-drop upload, presets, project name, AI/reasoning overrides, transcription and OCR options.
- **Result reader** — overview, timed transcript with search and click-to-locate, Chinese/English calibration, artifact preview/download, run log, and explicit degradation details.
- **Task control** — cancel, retry, resume from an available checkpoint, delete; deletion can optionally remove the final output directory.
- **Settings** — AI services, models and context (capabilities, budget preview, diagnostics, credential status, catalog editing/validation), transcription and OCR, Bilibili QR login, storage and output.
- **Experience** — system-aware light/dark theme with persistent explicit choice, shortcuts (`/` search, `N` new task, `Esc` close), ARIA semantics and focus management, and 44px touch targets below 720px.

Rebuild after changing front-end sources (Node.js 18+):

```powershell
.\scripts\build_web_ui.ps1 -Install
# or
npm --prefix web ci
npm --prefix web run build
```

For development, start the backend and run `npm --prefix web run dev`; Vite on 5173 proxies `/api` and `/files` to 8765. See [`docs/ui.md`](docs/ui.md) for the API map, accessibility notes, and limits.

## Artifacts

| Path | Content |
|---|---|
| `data/<project>/artifacts/quickread.md` | readable Markdown summary |
| `data/<project>/artifacts/summary.md` and `summary.json` | structured summary and degradation metadata |
| `data/<project>/artifacts/transcript.txt` | timed transcript |
| `data/<project>/artifacts/metadata.json` | run metadata, fallback path, diagnostics |
| `data/<project>/artifacts/calibrated*.md` | Chinese/English calibration drafts, when enabled |
| `data/<project>/vector_source/document.json` | full text and sections for RAG use |
| `data/<project>/vector_source/chunks.jsonl` | embeddable text chunks |
| `data/<project>/vector_source/manifest.json` | artifact index and metadata |

Use `--data-dir` or `VIVID_DATA_DIR` to change the root. Web upload copies and worker scratch directories are **internal temporary data** and are always removed with the task; final output follows the `delete_files` choice.

## Project layout

```text
app/
  adapters/          platform clients, LLM gateway and protocol drivers
  model_config/      catalog schema, validation, budgets, migration, credentials, admin service
  pipeline/          source detection, acquisition, transcription, summarization, calibration, orchestration
  subsystems/        transcription / OCR / summary backends, resolvers, stores, presets
  agent/             AgentService, SQLite job store, worker, projections, error model
  web.py             FastAPI app and job manager
  web_ui/, web_ui_dist/  SPA projections and production build
  agent_cli.py, mcp_server.py, model_admin_cli.py
configs/             model catalog, summary/OCR/transcription/calibration presets
web/                 React + TypeScript + Vite front-end source
docs/                architecture, configuration, UI, agent API, examples
examples/agent-native/  MCP client configs and offline smoke script
scripts/             PowerShell / Bash launch, diagnostics, build helpers
skill/               agent-facing skill wrappers
tests/               pytest suite (real uvicorn, Chromium, and local sockets included)
```

## Development and testing

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest tests\test_ui_fixes.py tests\test_security_hardening.py -q

# front-end type check and production build
npm --prefix web ci
npm --prefix web run build
```

The latest verification ran on Windows 11, Python 3.11, Node 22.20, and Chromium: **1196 passed, 2 skipped**. The two skips are pre-existing `bash is not available` tests. Tests are offline by default (local stub servers and controlled workers); real API keys are not required.

## Security and privacy

- Only loopback hosts are accepted by default: `127.0.0.1`, `localhost`, `::1`. For LAN or reverse-proxy access, set `VIVID_WEB_ALLOWED_HOSTS` explicitly; binding to `0.0.0.0` does not allow arbitrary Host headers.
- Writes check `Origin` / `Referer` / `Sec-Fetch-Site` and reject cross-origin and `text/plain` submissions — protection against local CSRF and DNS rebinding.
- Uploads enforce an extension allowlist, non-zero size, a size limit, and reject active content such as HTML/SVG. `/files` serves safe types inline and forces download plus `nosniff` for everything else.
- Catalog and API responses never echo secret values; `/api/ui/bootstrap` only exposes configured state and source. Task events, errors, and diagnostic previews are redacted.
- The web UI is a **single-user local application without built-in authentication**. Do not expose it to an untrusted network. For remote access, place it behind an authenticated reverse proxy and set the host allowlist.

## Known limits

- Platform downloaders depend on third-party page structures. A changed Bilibili session policy, Douyin browser path, or site response can make individual links fail; check the task error and log.
- The first run downloads or loads local models and needs disk/network. Cloud LLM and OCR require your own compatible credentials.
- The web UI is verified on Chromium, not Firefox/Safari. Bash wrappers on Linux/macOS have less coverage than the PowerShell scripts.
- Two bash-dependent tests are skipped on Windows. A PyInstaller spec exists, but no prebuilt binary is shipped with this release.
- The project evolves; model capability and budget behavior is defined by `configs/models/catalog*.json` and the actual `/api/models/resolve` output.

## Documentation

- [Installation and dependencies](docs/安装与依赖.md) (Chinese)
- [Configuration](docs/配置说明.md) (Chinese)
- [Usage examples](docs/使用示例.md) (Chinese)
- [Agent-native CLI / MCP](docs/agent-native.md) (Chinese)
- [New Web UI](docs/ui.md) (Chinese)
- [Contributing](CONTRIBUTING.md)
- [Requirements and verification scope](REQUIREMENTS.md)
- [Changelog](CHANGELOG.md)

## README design references

This README borrows structure from established open-source projects while keeping Vivid's own content:

- [Open WebUI](https://github.com/open-webui/open-webui) — language switch, badges, screenshot, and quick-start layout.
- [MarkItDown](https://github.com/microsoft/markitdown) — capability-first overview followed by install, usage, and security notes.
- [Whisper](https://github.com/openai/whisper) — prerequisites and per-platform setup as distinct, scannable steps.

## License

Vivid is licensed under the **MIT + NO CLAUDE License (MITNC-1.0, `LicenseRef-MITNC-1.0`)**; see [LICENSE](LICENSE). It grants MIT-style permissions to most users but excludes Anthropic, PBC and its affiliates. It is therefore **source-available**, not an OSI-approved open-source license.
