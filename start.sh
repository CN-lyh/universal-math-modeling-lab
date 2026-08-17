#!/usr/bin/env bash
# 通用数学建模平台 · 一键启动（Linux / macOS）
set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  通用数学建模平台 · 一键启动"
echo "============================================"
echo

PY=python3
command -v "$PY" >/dev/null 2>&1 || PY=python
command -v "$PY" >/dev/null 2>&1 || {
    echo "[错误] 未找到 Python。请先安装 Python 3.10+ 并加入 PATH。"
    exit 1
}

echo "[1/2] 检查依赖..."
if ! "$PY" -c "import modeling, numpy, scipy, sympy, pandas, matplotlib" 2>/dev/null; then
    echo "      首次运行：正在安装依赖（numpy scipy sympy pandas matplotlib statsmodels ...）"
    "$PY" -m pip install -e ".[stats]" >/dev/null 2>&1 || {
        echo "[错误] 依赖安装失败。请手动执行: pip install -e \".[stats]\""
        exit 1
    }
    echo "      依赖安装完成。"
fi

echo "[2/2] 启动服务：http://127.0.0.1:8000/"
echo "      按 Ctrl+C 停止服务。"
echo

( sleep 3
  xdg-open http://127.0.0.1:8000/ 2>/dev/null || \
  open http://127.0.0.1:8000/ 2>/dev/null || \
  echo "请手动打开浏览器访问 http://127.0.0.1:8000/" ) &

"$PY" web_app.py --host 127.0.0.1 --port 8000
