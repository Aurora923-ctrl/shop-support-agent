#!/usr/bin/env bash
# 容器入口：先兜底创建 checkpointer 库，再用 exec 启动实际进程（CMD/command）。
# 复用本镜像的所有服务（app/MCP）都会先执行一次，CREATE DATABASE IF NOT EXISTS 幂等。
set -euo pipefail

python -m scripts.container_init

exec "$@"
