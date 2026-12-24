# Vivid Agent 原生示例（无密钥）

本目录是最小可复制的 Agent 原生调用示例，与 [docs/agent-native.md](../../docs/agent-native.md) 保持一致。所有文件都**不包含任何真实密钥**。

## 文件说明

| 文件 | 用途 |
|---|---|
| `mcp.json` | Windows 下的 MCP 客户端 stdio 配置片段（`command` 指向 `.venv\Scripts\python.exe`） |
| `mcp.posix.json` | Linux / macOS 下的同类片段（`command` 指向 `.venv/bin/python`） |
| `env.example` | 仅 Agent 运行时变量的最小环境参考，不含密钥 |
| `offline_smoke.ps1` | 用临时目录 + fake runner 的离线冒烟脚本：doctor → submit/wait → result/summary/transcript/segments/artifacts/artifact → degraded → cancel |

## 使用 MCP 配置

1. 复制 `mcp.json`（或 `mcp.posix.json`）中 `mcpServers.vivid` 这一段到你的 MCP 客户端配置。
2. 把 `C:\path\to\Vivid`（或 `/path/to/Vivid`）替换为本仓库的绝对路径。
3. 如果客户端能设置 `cwd` 为仓库根目录，也可用 `cwd` 代替 `PYTHONPATH`，两者保留一个即可。
4. 需要真实摘要 / OCR / Bilibili 时，把对应的环境变量（如 `SILICONFLOW_API_KEY`、`DASHSCOPE_API_KEY`、`VIVID_VISION_API_KEY`、`VIVID_BILI_COOKIE`）加入该服务器的 `env` 或继承进程环境；**不要**放进请求参数。

服务端直接启动方式（在仓库根目录执行）：

```powershell
.venv\Scripts\python.exe -m app.mcp_server --transport stdio
```

握手后可用 14 个工具：`vivid_doctor`、`vivid_submit`、`vivid_status`、`vivid_list_jobs`、`vivid_wait`、`vivid_cancel`、`vivid_resume`、`vivid_retry`、`vivid_result`、`vivid_transcript`、`vivid_summary`、`vivid_segments`、`vivid_artifacts`、`vivid_read_artifact`；以及 5 个资源模板 `vivid://jobs/{job_id}/{result,transcript,summary,segments,artifacts}`。完整说明见 [docs/agent-native.md](../../docs/agent-native.md)。

## 使用 CLI（真实本地文件，不需要密钥）

```powershell
# 1) 查看能力（只读，不建库）
.venv\Scripts\python.exe -m app.agent_cli doctor --pretty

# 2) 提交真实任务（本地视频；摘要 provider 需要你自行在环境变量中配置密钥才会走在线摘要，否则显式降级）
.venv\Scripts\python.exe -m app.agent_cli submit "D:\videos\demo.mp4" --platform local --format both --project-name demo

# 3) 等待并读取（把 job_xxx 换成上一步返回的 job_id）
.venv\Scripts\python.exe -m app.agent_cli wait job_xxx --timeout 600 --pretty
.venv\Scripts\python.exe -m app.agent_cli result job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli transcript job_xxx --include-segments --pretty
.venv\Scripts\python.exe -m app.agent_cli summary job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli artifacts job_xxx --pretty
.venv\Scripts\python.exe -m app.agent_cli artifact job_xxx summary_json --pretty
```

注意：原生 `app.agent_cli` **始终输出 JSON 信封，没有 `--json` 开关**；`--json` 只属于旧的 `python -m app.cli "<source>" --json`（行为不变，见文档 §11）。

取消 / 续跑示例（把 `job_xxx` 换成实际任务 id）：

```powershell
.venv\Scripts\python.exe -m app.agent_cli cancel job_xxx
.venv\Scripts\python.exe -m app.agent_cli status job_xxx --pretty          # 查看 job.resume.stages / suggested_stage
.venv\Scripts\python.exe -m app.agent_cli resume job_xxx --stage summarize
.venv\Scripts\python.exe -m app.agent_cli retry job_xxx
```

## 离线冒烟（无需密钥、无需真实模型）

`offline_smoke.ps1` 自动设置 `VIVID_AGENT_RUNNER=app.agent.testing:fake_run_quickread`，在临时目录里运行并恢复你的环境变量：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File examples\agent-native\offline_smoke.ps1
# 保留临时目录便于查看工件：
powershell -NoProfile -ExecutionPolicy Bypass -File examples\agent-native\offline_smoke.ps1 -KeepWorkDir -WorkDir .\.smoke-data
```

`fake://` 源只用于测试/嵌入：`fake://ok`、`fake://degraded`、`fake://fail`、`fake://slow`、`fake://lock`。不要在生产任务里设置 `VIVID_AGENT_RUNNER`。
