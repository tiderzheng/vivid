param(
    [switch]$Install,      # run `npm ci` first (needs network / npm cache)
    [switch]$CheckOnly     # only verify the shipped build is present and fresh enough
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$webDir = Join-Path $repoRoot "web"
$distIndex = Join-Path $repoRoot "app\web_ui_dist\index.html"

if (-not (Test-Path -LiteralPath $webDir)) {
    throw "Frontend source directory not found: $webDir"
}

if ($CheckOnly) {
    if (-not (Test-Path -LiteralPath $distIndex)) {
        Write-Error "Built SPA not found at $distIndex. Run scripts/build_web_ui.ps1 first."
        exit 1
    }
    Write-Host "Built SPA present: $distIndex"
    exit 0
}

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js (>=18) is required to build the frontend. Install Node.js 18+ or use Python >=3.11's http.server / a prebuilt release, then re-run. The legacy UI stays available at /legacy without a build."
    exit 1
}
$nodeVersion = (& node --version).Trim()
Write-Host "Node $nodeVersion"

Push-Location $webDir
try {
    $nodeModules = Join-Path $webDir "node_modules"
    if ($Install -or -not (Test-Path -LiteralPath $nodeModules)) {
        if (Test-Path -LiteralPath (Join-Path $webDir "package-lock.json")) {
            npm ci --no-audit --no-fund
        } else {
            npm install --no-audit --no-fund
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    npm run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

if (-not (Test-Path -LiteralPath $distIndex)) {
    Write-Error "Frontend build finished but $distIndex is missing."
    exit 1
}
Write-Host "Built SPA: $distIndex"
Write-Host "Serve it with: .venv\Scripts\python.exe -m uvicorn app.web:app --host 127.0.0.1 --port 8765"
