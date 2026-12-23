#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PORT="${PORT:-8765}"

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
else
  echo "未找到 .venv。请先执行："
  echo "  python -m venv .venv"
  echo "  python -m pip install -e '.[dev]'"
  exit 1
fi

if ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "需要 Python 3.11 或更高版本。"
  exit 1
fi

if ! "$PY" -c 'import fastapi, uvicorn, langgraph, pydantic, numpy, pypdf, pdfplumber'; then
  echo "Python 依赖不完整。请执行：$PY -m pip install -e '.[dev]'"
  exit 1
fi

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  echo "已从 .env.example 创建 .env。请填写 API Key 后重新运行本脚本。"
  exit 1
fi

if [[ ! -f "frontend/dist/index.html" ]]; then
  echo "未找到 frontend/dist。请先执行："
  echo "  cd frontend && pnpm install --frozen-lockfile && pnpm build && cd .."
  exit 1
fi

echo "FinResearch-Agent: http://127.0.0.1:${PORT}"
echo "Ctrl+C 停止服务。首次启动会自动创建 data/ 下的空白数据库。"
exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port "$PORT"
