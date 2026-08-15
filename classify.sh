#!/usr/bin/env bash
# 一键运行脚本
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_EXEC="${DIR}/.venv/bin/python"

if [ ! -f "$PYTHON_EXEC" ]; then
    echo "未找到虚拟环境，请先初始化: uv venv --python 3.12 .venv && uv pip install -r requirements.txt"
    exit 1
fi

"$PYTHON_EXEC" "${DIR}/imageclassifyer.py" "$@"
