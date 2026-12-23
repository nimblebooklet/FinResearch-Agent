param([int]$Port = 8765)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $Root

$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host '未找到 .venv。请先在项目根目录执行：'
    Write-Host '  python -m venv .venv'
    Write-Host '  .\.venv\Scripts\python.exe -m pip install -e ".[dev]"'
    exit 1
}

& $Python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host '需要 Python 3.11 或更高版本。'
    exit 1
}

& $Python -c "import fastapi, uvicorn, langgraph, pydantic, numpy, pypdf, pdfplumber"
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Python 依赖不完整。请执行：.\.venv\Scripts\python.exe -m pip install -e ".[dev]"'
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $Root '.env'))) {
    Copy-Item -LiteralPath (Join-Path $Root '.env.example') -Destination (Join-Path $Root '.env')
    Write-Host '已从 .env.example 创建 .env。请填写 API Key 后重新运行本脚本。'
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $Root 'frontend\dist\index.html'))) {
    Write-Host '未找到 frontend/dist。请先构建前端：'
    Write-Host '  Set-Location frontend'
    Write-Host '  pnpm install --frozen-lockfile'
    Write-Host '  pnpm build'
    Write-Host '  Set-Location ..'
    exit 1
}

Write-Host "FinResearch-Agent: http://127.0.0.1:$Port"
Write-Host 'Ctrl+C 停止服务。首次启动会自动创建 data/ 下的空白数据库。'
& $Python -m uvicorn backend.app:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
