param(
    [string]$WorkDir = "",
    [int]$TimeoutSeconds = 120,
    [switch]$KeepWorkDir
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv not found at $python. Follow docs/agent-native.md section 1 first."
}

$autoWorkDir = $false
if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("vivid-agent-smoke-" + [guid]::NewGuid().ToString("N"))
    $autoWorkDir = $true
}
$WorkDir = [IO.Path]::GetFullPath($WorkDir)
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$dataDir = Join-Path $WorkDir "data"
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

$names = @(
    "VIVID_DATA_DIR", "VIVID_AGENT_DB", "VIVID_AGENT_MAX_WORKERS",
    "VIVID_AGENT_STALE_SECONDS", "VIVID_AGENT_RUNNER", "PYTHONIOENCODING", "PYTHONUTF8"
)
$saved = @{}
foreach ($name in $names) {
    $item = Get-Item -Path ("Env:" + $name) -ErrorAction SilentlyContinue
    if ($null -ne $item) { $saved[$name] = $item.Value } else { $saved[$name] = $null }
}

function Invoke-VividCli {
    param([string[]]$CliArgs)
    $lines = & $python -m app.agent_cli @CliArgs
    $code = $LASTEXITCODE
    $text = ($lines -join "`n")
    if ($code -ne 0) {
        throw "agent_cli exited $code for [$($CliArgs -join ' ')]: $text"
    }
    $document = $text | ConvertFrom-Json
    if (-not $document.ok) {
        throw "agent_cli returned an error envelope: $text"
    }
    return $document.data
}

try {
    $env:VIVID_DATA_DIR = $dataDir
    Remove-Item Env:VIVID_AGENT_DB -ErrorAction SilentlyContinue
    $env:VIVID_AGENT_MAX_WORKERS = "1"
    $env:VIVID_AGENT_STALE_SECONDS = "30"
    # Offline smoke only: the fake runner never downloads media or calls paid services.
    $env:VIVID_AGENT_RUNNER = "app.agent.testing:fake_run_quickread"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"

    $doctor = Invoke-VividCli @("doctor", "--data-dir", $dataDir)
    if ($doctor.runtime.db_exists) { throw "doctor should run before the database exists" }
    if (-not $doctor.ready) { throw "doctor reports the runtime is not ready" }
    Write-Output ("doctor: ready={0} checks={1} db_created={2}" -f $doctor.ready, $doctor.checks.Count, $doctor.runtime.db_exists)

    $submitted = Invoke-VividCli @("submit", "fake://ok", "--format", "both", "--project-name", "Offline Smoke", "--idempotency-key", "offline-smoke-demo")
    $jobId = $submitted.job.job_id
    $waited = Invoke-VividCli @("wait", $jobId, "--timeout", "$TimeoutSeconds")
    if ($waited.job.status -ne "completed") { throw "fake://ok job ended as $($waited.job.status)" }
    Write-Output ("job: {0} status={1} degraded={2}" -f $jobId, $waited.job.status, $waited.job.degraded)

    $status = Invoke-VividCli @("status", $jobId, "--events", "5")
    $result = Invoke-VividCli @("result", $jobId)
    $summary = Invoke-VividCli @("summary", $jobId)
    $transcript = Invoke-VividCli @("transcript", $jobId, "--include-segments", "--limit", "10")
    $segments = Invoke-VividCli @("segments", $jobId)
    $artifacts = Invoke-VividCli @("artifacts", $jobId)
    $inline = Invoke-VividCli @("artifact", $jobId, "summary_json")

    Write-Output ("events: latest stage={0}" -f $status.events[-1].stage)
    Write-Output ("timeline: status={0} source={1} segments={2}" -f $transcript.timeline.status, $transcript.timeline.source, $transcript.segments_total)
    Write-Output ("degradation: degraded={0} strategy={1} legacy={2}" -f $result.result.degradation.summary.degraded, $result.result.degradation.summary.strategy, $result.result.degradation.summary.legacy)
    Write-Output ("artifacts: {0}" -f (($artifacts.artifacts | ForEach-Object { $_.name }) -join ", "))
    if ($segments.total -ne $transcript.segments_total) { throw "segments count mismatch" }
    if (-not $summary.summary.degradation) { throw "summary has no degradation metadata" }
    if ($inline.truncated) { throw "summary_json unexpectedly truncated at the default max-bytes" }

    # Byte-bounded inline reads must cut on a UTF-8 character boundary: choose a budget
    # that lands inside the first multi-byte Chinese character of summary_json, and the
    # server must return a valid (shorter or empty) UTF-8 prefix with truncated=true and
    # the original file size instead of reporting artifact_not_text.
    $summaryPath = Join-Path (Join-Path ([string]$waited.job.workdir) "artifacts") "summary.json"
    $summaryBytes = [IO.File]::ReadAllBytes($summaryPath)
    $cut = 0
    for ($i = 1; $i -lt $summaryBytes.Length; $i++) {
        if (($summaryBytes[$i] -band 0xC0) -eq 0x80) { $cut = $i; break }
    }
    if ($cut -le 0) { throw "summary.json has no multi-byte UTF-8 character to probe" }
    $bounded = Invoke-VividCli @("artifact", $jobId, "summary_json", "--max-bytes", "$cut")
    $boundedBytes = [Text.Encoding]::UTF8.GetByteCount([string]$bounded.content)
    if (-not $bounded.truncated) { throw "small max-bytes read was expected to be truncated" }
    if ($bounded.encoding -ne "utf-8") { throw "bounded read returned unexpected encoding $($bounded.encoding)" }
    if ($boundedBytes -gt $cut) { throw "bounded read returned more than max-bytes UTF-8 bytes" }
    if ($boundedBytes -ge $cut) { throw "mid-character max-bytes read did not drop the incomplete trailing UTF-8 bytes" }
    if ($bounded.bytes -ne $summaryBytes.Length) { throw "bounded read did not report the original artifact byte size" }
    if ([string]$bounded.content -match [char]0xFFFD) { throw "bounded read returned a replacement character" }
    $tiny = Invoke-VividCli @("artifact", $jobId, "transcript_text", "--max-bytes", "1")
    if (-not $tiny.truncated -or [string]$tiny.content -ne "" -or $tiny.bytes -le 1) { throw "sub-character max-bytes read did not return an empty truncated prefix" }
    Write-Output ("artifact truncation: original_bytes={0} probe_budget={1} returned_bytes={2}" -f $bounded.bytes, $cut, $boundedBytes)

    $degradedSubmit = Invoke-VividCli @("submit", "fake://degraded", "--project-name", "Offline Smoke Degraded")
    $degradedWaited = Invoke-VividCli @("wait", $degradedSubmit.job.job_id, "--timeout", "$TimeoutSeconds")
    $degradedSummary = Invoke-VividCli @("summary", $degradedWaited.job.job_id)
    if ($degradedWaited.job.degraded -ne $true) { throw "fake://degraded job was not flagged degraded" }
    if (-not $degradedSummary.summary.degradation.provider_fallback) { throw "fallback provider was not reported" }
    Write-Output ("degraded job: {0} status={1} strategy={2} reasons={3}" -f $degradedWaited.job.job_id, $degradedWaited.job.status, $degradedSummary.summary.degradation.strategy, (($degradedSummary.summary.degradation.reasons | ForEach-Object { $_.code }) -join ","))

    $slowSubmit = Invoke-VividCli @("submit", "fake://slow", "--project-name", "Offline Smoke Slow")
    $slowWait = Invoke-VividCli @("wait", $slowSubmit.job.job_id, "--timeout", "2")
    if (-not $slowWait.timed_out) { throw "fake://slow job was expected to still be running" }
    $cancelled = Invoke-VividCli @("cancel", $slowSubmit.job.job_id)
    if ($cancelled.job.status -ne "cancelled") { throw "slow job was not cancelled" }
    Write-Output ("cancel: {0} status={1} changed={2}" -f $slowSubmit.job.job_id, $cancelled.job.status, $cancelled.changed)

    Write-Output ("OK: offline agent smoke finished; data dir = {0}" -f $dataDir)
    if ($KeepWorkDir) { Write-Output "kept work dir: $WorkDir" }
}
finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) {
            Remove-Item -Path ("Env:" + $name) -ErrorAction SilentlyContinue
        } else {
            Set-Item -Path ("Env:" + $name) -Value $saved[$name]
        }
    }
    if ($autoWorkDir -and -not $KeepWorkDir -and (Test-Path -LiteralPath $WorkDir)) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
