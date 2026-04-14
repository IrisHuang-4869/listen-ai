#!/usr/bin/env bash
# 重複執行 frontend Dockerfile「相依安裝 vs 複製程式碼」順序的 build 時間實驗。
# 用法（在專案根目錄）:
#   ./scripts/benchmark-frontend-docker-layers.sh
#   ./scripts/benchmark-frontend-docker-layers.sh --skip-warm   # 略過暖快取（快取已存在時可省時間）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FRONTEND_DIR="$REPO_ROOT/frontend"
APP_PY="$FRONTEND_DIR/app.py"
DOCKERFILE_STD="$FRONTEND_DIR/Dockerfile"
DOCKERFILE_SWP="$FRONTEND_DIR/Dockerfile.swapped"
TAG_STD="bench-fe-layer-order-std"
TAG_SWP="bench-fe-layer-order-swp"
SKIP_WARM=false
USE_PLAIN=false

for arg in "$@"; do
  case "$arg" in
    --skip-warm) SKIP_WARM=true ;;
    --plain) USE_PLAIN=true ;;
    -h|--help)
      echo "Usage: $0 [--skip-warm] [--plain]"
      echo "  --skip-warm  略過暖快取階段（快取已存在時可省時間）"
      echo "  --plain      docker build 使用 --progress=plain（方便看到 CACHED）"
      exit 0
      ;;
  esac
done

if [[ ! -f "$DOCKERFILE_STD" ]]; then
  echo "error: 找不到 $DOCKERFILE_STD" >&2
  exit 1
fi
if [[ ! -f "$DOCKERFILE_SWP" ]]; then
  echo "error: 找不到 $DOCKERFILE_SWP（請先建立對照用 Dockerfile）" >&2
  exit 1
fi
if [[ ! -f "$APP_PY" ]]; then
  echo "error: 找不到 $APP_PY" >&2
  exit 1
fi

BACKUP="$(mktemp)"
cp "$APP_PY" "$BACKUP"
restore_app() {
  cp "$BACKUP" "$APP_PY"
}
trap 'restore_app; rm -f "$BACKUP"' EXIT

divider() {
  echo ""
  echo "════════════════════════════════════════════════════════════════"
  echo "$1"
  echo "════════════════════════════════════════════════════════════════"
}

run_phase() {
  local title="$1"
  shift
  divider "$title"
  # 將指令以可讀形式印出（避免 macOS Bash 3.2 + set -u 對空陣列 "${arr[@]}" 報 unbound）
  echo -n "執行指令: docker build"
  [[ "$USE_PLAIN" == true ]] && echo -n " --progress=plain"
  printf ' %q' "$@"
  echo
  echo "工作目錄: $FRONTEND_DIR"
  echo "開始: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  local start
  start=$(date +%s)
  # /usr/bin/time -p 會在 stderr 印出 real/user/sys
  if [[ "$USE_PLAIN" == true ]]; then
    ( cd "$FRONTEND_DIR" && /usr/bin/time -p docker build --progress=plain "$@" )
  else
    ( cd "$FRONTEND_DIR" && /usr/bin/time -p docker build "$@" )
  fi
  local ec=$?
  local end
  end=$(date +%s)
  echo "結束: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo ">>> 本階段牆鐘時間 (date 差): $((end - start)) 秒"
  echo ""
  return "$ec"
}

touch_app_py() {
  printf '\n# docker layer-order benchmark ts=%s\n' "$(date +%s)" >>"$APP_PY"
  echo "(已在 app.py 末端附加一行時間戳註解以觸發 COPY 層變更)"
}

restore_app_py_between() {
  restore_app
  touch_app_py
}

echo ""
echo "ListenAI frontend — Dockerfile 層順序 build 時間實驗"
echo "專案根目錄: $REPO_ROOT"
echo ""

if [[ "$SKIP_WARM" == "true" ]]; then
  echo "※ 已指定 --skip-warm：略過階段 1、3 的暖快取 build。"
else
  run_phase \
    "階段 1 — 暖快取【標準順序】先 requirements + pip，再 app.py" \
    -t "$TAG_STD" -f Dockerfile .

  run_phase \
    "階段 3 — 暖快取【對照順序】先 app.py + requirements，再 pip" \
    -t "$TAG_SWP" -f Dockerfile.swapped .
fi

touch_app_py

run_phase \
  "階段 2 — 僅改 app.py 後 rebuild【標準順序】（預期 pip 層 CACHED）" \
  -t "$TAG_STD" -f Dockerfile .

restore_app_py_between

run_phase \
  "階段 4 — 僅改 app.py 後 rebuild【對照順序】（預期 pip 層重跑）" \
  -t "$TAG_SWP" -f Dockerfile.swapped .

restore_app
divider "實驗結束"
echo "映像標籤: $TAG_STD / $TAG_SWP"
echo "app.py 已還原為實驗前內容（trap 結束時會再確認一次）。"
echo ""
echo "提示: 需要完整 build log 時可加上參數 --plain。"
