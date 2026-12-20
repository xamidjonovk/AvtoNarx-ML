#!/bin/zsh
set -eu
cd "${0:A:h}"
export NEXT_TELEMETRY_DISABLED=1
export PATH="$HOME/.local/bin:$PATH"
web=http://127.0.0.1:3000
api=http://127.0.0.1:8000
if curl -fsS "$web/api/options" 2>/dev/null | grep -q '"models"'; then
  echo "AvtoBaho ishlayapti. $web"
  exit 0
fi
[[ -x .venv/bin/python && -x frontend/node_modules/.bin/next ]] || {
  echo "Mahalliy muhit topilmadi. README.md fayliga qarang."
  exit 1
}
if [[ ! -f frontend/.next/BUILD_ID ]]; then
  (cd frontend && npm run build)
fi
api_pid=""
web_pid=""
cleanup() {
  if [[ -n "$web_pid" ]]; then kill "$web_pid" 2>/dev/null || true; fi
  if [[ -n "$api_pid" ]]; then kill "$api_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM
if ! curl -fsS "$api/api/options" 2>/dev/null | grep -q '"models"'; then
  .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
  api_pid=$!
  for i in {1..60}; do
    if curl -fsS "$api/api/options" -o /dev/null 2>/dev/null; then break; fi
    sleep .25
  done
  curl -fsS "$api/api/options" -o /dev/null
fi
(cd frontend && exec node node_modules/next/dist/bin/next start --hostname 127.0.0.1 --port 3000) &
web_pid=$!
echo "AvtoBaho manzili $web"
echo "To‘xtatish uchun Ctrl+C bosing."
wait "$web_pid"
