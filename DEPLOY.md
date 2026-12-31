# MewHelp 部署任务书

这份文件是写给 AI 编程助手执行的。把它交给 Claude Code、Cursor 之类的工具，说一句
「按 DEPLOY.md 把项目部署起来」就行，它会自己走完下面的步骤。

想自己动手、或者想知道每一步在干什么，看 `README.md`。

---

## 目标

在本机把 MewHelp 跑起来，最终验收标准只有一条：

**浏览器打开 <http://localhost:8000>，问「订单 1001 的物流到哪了」，能看到回答，
并且回答上方出现两个工具调用标记（`query_order` 和 `query_logistics`）。**

只出文字、不出工具调用标记，不算完成。

---

## 本机启动

应用和物流/售后 MCP 服务都由本机项目代码运行；Docker Compose 仅管理 MySQL、Redis、Milvus、Neo4j 等依赖。

### 配置与依赖

确保 `.env` 中配置聊天、嵌入和重排服务的密钥，以及 customer/admin/support 演示账号。首次使用时可从 `.env.example` 复制并填写。

```bash
uv sync
docker compose up -d mysql redis etcd minio milvus-standalone neo4j
uv run python -m scripts.seed_auth_users
```

等待 MySQL、Redis 和 Milvus 健康后，启动本机 app 与 MCP 服务：

```bash
make dev
```

`make dev` 会等待 Milvus 就绪、启动本机物流和售后 MCP（8101/8102），再以前台方式启动 FastAPI（8000）。
浏览器访问 <http://localhost:8000>，使用 `.env` 中 customer 账号登录；询问“订单 1001 的物流到哪了”，回答中应出现 `query_order` 和 `query_logistics` 工具标记。

如需主题分类器，可单独运行 `docker compose --profile classifier up -d classifier`。

---

## 前置条件（执行前先确认，缺了就告诉用户，不要自己乱装）

| 项 | 检查命令 | 缺了怎么办 |
|---|---|---|
| uv | `uv --version` | macOS `brew install uv`；Linux `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Docker | `docker compose version` | 要用户自己装 Docker Desktop 或 Colima 并启动 |
| make | `make --version` | macOS/Linux 一般自带 |
| 三个模型密钥 | 见第 2 步 | **必须问用户要，不要编造，也不要从别处翻** |

内存 8G 起，磁盘 10G 起。Python 不用管，uv 会自己下。

---

## 第 1 步 装依赖

```bash
uv sync
```

会跑几分钟，中间长时间没输出是正常的，不要中断重试。

**验收**：命令退出码为 0，`.venv/` 目录已生成。

## 第 2 步 配置 .env

```bash
cp .env.example .env
```

然后编辑 `.env`，填这三项：

```bash
CHAT_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-flash
CHAT_API_KEY=<用户提供的聊天密钥>
EMBED_API_KEY=<用户提供的硅基流动密钥>
RERANK_API_KEY=<同一个硅基流动密钥>
```

嵌入和重排走硅基流动（`bge-m3` 和 `bge-reranker-v2-m3` 在那边免费），这两位填同一个值；
聊天上游用户自己选，上面给的是 DeepSeek 官方。地址那两行有代码默认值，不用填。

**密钥必须问用户要。** 不要从环境变量、其他项目、历史记录里翻，也不要写假值糊弄过去 ——
假值会让第 4 步静默产出错误结果，比直接失败更难查。

**验收**：`.env` 存在，三个 `*_API_KEY` 都非空。不要把密钥内容打印到终端。

## 第 3 步 起依赖容器

```bash
docker compose up -d
```

拉起 MySQL、Milvus、MinIO、etcd 四个容器。建表不用管，`sql/` 已经挂进 MySQL 的
初始化目录，首次启动会自动按序执行。

已有数据卷升级时不要重放初始化目录；按项目升级说明逐个应用迁移。退款授权与规则字段迁移，
需按顺序在项目根目录执行：

```bash
docker exec -i mysql mysql -uroot -proot mewhelp < sql/018_refund_authorization.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/019_refund_rule_fields.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/020_refund_verification.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/021_message_partial_status.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/022_refund_case.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/023_refund_evidence_analysis.sql
docker exec -i mysql mysql -uroot -proot mewhelp < sql/028_refund_analysis_removal.sql
```

退款案件表是新增业务表，不会自动迁移或改写旧退款记录。升级前备份数据库；
应用发布前按顺序执行全部 SQL 迁移，并将证据目录放在持久化磁盘。回滚应用代码时保留这些表，
不要直接删除案件、操作或模拟平台回执。

退款图片和视频存放在 `data/refund-evidence/`，部署时需将该目录放在持久化磁盘并纳入备份；
管理员通过 `/api/admin/refund-evidence/{evidence_id}` 获取审核材料。

退款图片和视频仅作为原始凭证保存，由审核人员查看；退款运行流程不调用视觉模型。
升级已有数据库时，`028_refund_analysis_removal.sql` 会删除旧材料助手表和图片分析字段；
执行前先备份数据库。`VISION_*` 配置仅供可选的视觉红队脚本使用。

**验收**：`docker compose ps` 里 mysql 和 milvus 都是 healthy。

> **头半分钟 MinIO 显示 starting 是正常的**，Docker 每 30 秒才做一次健康检查，刚起来那会儿
> 第一次还没轮到。等一下它会变成 healthy，四个容器最终都是 healthy。
> 要是它一直停在 unhealthy，那是真出问题了，别当成正常现象放过去。

### 3.1 建 checkpointer 独立库

LangGraph 的 checkpointer 用独立 database `mewhelp_checkpoints`，**saver 启动时只建表、不建库**，
库必须先存在，否则应用启动连接即失败。容器 healthy 后执行：

```bash
docker exec mysql mysql -uroot -proot -e \
  "CREATE DATABASE IF NOT EXISTS mewhelp_checkpoints CHARACTER SET utf8mb4;"
```

**不要手动指定 `COLLATE utf8mb4_unicode_ci`**：用 MySQL 8 默认的 `utf8mb4_0900_ai_ci` 即可，
否则与 asyncmy 连接默认排序规则不一致，查询会报 1267 collation 冲突。表由应用首次启动时
`setup()` 自动建，无需手动建。

**验收**：`docker exec mysql mysql -uroot -proot -e "SHOW DATABASES LIKE 'mewhelp%';"`
能同时看到 `mewhelp` 和 `mewhelp_checkpoints`。

> **镜像拉不下来**（国内常见）：Docker Hub 和 quay.io 经常连不上。先确认镜像站活着 ——
> `curl -sI https://docker.m.daocloud.io/v2/` **返回 401 是正常的**，那是 registry 的
> 鉴权挑战，不是失败。然后走镜像站拉、再打回原名：
>
> ```bash
> docker pull docker.m.daocloud.io/library/mysql:8
> docker tag  docker.m.daocloud.io/library/mysql:8  mysql:8
> docker pull docker.m.daocloud.io/minio/minio:RELEASE.2024-05-28T17-19-04Z
> docker tag  docker.m.daocloud.io/minio/minio:RELEASE.2024-05-28T17-19-04Z minio/minio:RELEASE.2024-05-28T17-19-04Z
> docker pull quay.m.daocloud.io/coreos/etcd:v3.5.16
> docker tag  quay.m.daocloud.io/coreos/etcd:v3.5.16  quay.io/coreos/etcd:v3.5.16
> docker pull docker.m.daocloud.io/milvusdb/milvus:v2.6.22
> docker tag  docker.m.daocloud.io/milvusdb/milvus:v2.6.22  milvusdb/milvus:v2.6.22
> ```
>
> 打回原名之后 `docker-compose.yml` 一个字都不用改。mysql 镜像有 1.1GB，
> **给足时间，不要用短超时去 pull**，没拉完就被中断会让人误以为镜像站不通。

> **3306 被占**：本机如果已经有别的 MySQL 容器占着 3306，`docker compose up` 会失败。
> 告诉用户端口冲突，让用户决定是停掉那个容器还是改端口，**不要自作主张停用户的容器**。

## 第 4 步 灌测试数据

```bash
make seed-auth   # 本地 customer/admin/support 演示账号
make seed-ecommerce
make seed-conv   # 历史会话（用于知识库挖掘）
```

`query_faq` 从知识库检索，不再依赖 MySQL `faq` 表；知识内容由下一步的知识库构建流程导入。
电商种子脚本可重复执行，用于准备商品、订单和库存演示数据。

## 第 5 步 建知识库

```bash
make kb-build       # 切 chunk 落 MySQL
make kb-vectorize   # 向量化写进 Milvus，这步会调用上游嵌入接口
```

**验收**：`kb-vectorize` 输出里 Milvus 现有条数大于 0。

这一步失败通常是密钥或网络问题，不是代码问题 —— 先回到第 2 步核对密钥，不要改代码。

## 第 6 步 启动

```bash
make dev
```

这条命令会拉起依赖容器、等 Milvus 健康检查通过、拉起两台 MCP Server（:8101 / :8102），
最后启动应用（:8000）。

人工接管 P0 只支持单个 FastAPI worker；不要使用 `--workers > 1`。跨进程运行互斥属于后续 P1。

**它是前台常驻进程**，需要放到后台执行，否则会一直阻塞。停的时候用 `make dev-down`
（关掉 MCP Server 和应用进程）。人工前台跑的话，Ctrl+C 就停了。启动要等几十秒，
因为它会等 Milvus 就绪才继续，这是正常的。

**验收**：`curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/` 返回 200。

## 第 7 步 验收

```bash
printf '{"user_id":"u1","message":"订单 1001 的物流到哪了"}' > /tmp/q.json
curl -s --max-time 90 http://localhost:8000/api/agent \
     -H 'Content-Type: application/json' --data-binary @/tmp/q.json
```

**验收**：返回的 JSON 里 `tool_calls` 数组包含 `query_order` 和 `query_logistics` 两项，
`answer` 里有物流状态。

只有 `answer` 没有 `tool_calls`，说明模型没有触发工具调用，通常是 `CHAT_MODEL` 写的
名字上游不认，或者中转端点不校验模型名、拿了别的模型应答。回到第 2 步核对。

---

## 完成之后

用一段话告诉用户：跑通了、访问地址是 <http://localhost:8000>、以及验收那一步实际
调用了哪几个工具。

不要顺手改动项目代码。这份任务书里的步骤如果和实际不符，报告差异，让用户来定。
