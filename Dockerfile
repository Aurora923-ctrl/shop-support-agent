# syntax=docker/dockerfile:1

############################################################
# Stage 1: builder
# 从 PyPI（阿里云镜像）安装 uv，再按 uv.lock 构建独立 venv。
# 不依赖 ghcr.io，规避代理对 ghcr 的不稳定连接；依赖均使用 wheel。
# uv 的安装源在 pyproject 中已配置阿里云 default index。
############################################################
FROM python:3.12-slim AS builder

ENV PYTHONUTF8=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 从阿里云 PyPI 安装 uv（uv 自身在 PyPI 提供 wheel）
RUN pip install --no-cache-dir uv -i https://mirrors.aliyun.com/pypi/simple/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# 先复制依赖清单安装依赖，利用 Docker 层缓存（代码变动不重装依赖）
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# 再复制项目源码并安装项目本身
COPY . .
RUN uv sync --frozen --no-dev

############################################################
# Stage 2: runtime
# 精简运行镜像：不带构建工具与 dev 组，仅复制 venv 与源码。
# 健康检查用镜像内置 python，不额外安装 curl。
############################################################
FROM python:3.12-slim AS runtime

COPY --from=builder /app /app

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

EXPOSE 8000

# 入口兜底建 checkpointer 库，再执行下方命令；MCP 服务在 compose 中通过 command 覆盖
ENTRYPOINT ["bash", "scripts/entrypoint.sh"]

# 默认启动主应用；MCP 服务在 compose 中通过 command 覆盖复用本镜像
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
