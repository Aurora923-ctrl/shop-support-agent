from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 必填,故意不给默认值。模型名跟随账号配置,不设默认值可避免启动时静默错配,
    # 启动时报错,而是在第一次调模型时抛一个看不懂的上游 401。没有默认值,缺了就在启动
    # 时报 chat_model Field required,直接指向 .env。调优常量(top_k、步数、阈值这些)
    # 是另一类,它们该留在代码里带默认值。
    chat_model: str
    # 三组上游各自直连,不经网关。base_url 和 key 跟着账号走,所以和 chat_model 一样必填;
    # 嵌入和重排都在硅基流动、地址固定,给了默认值,只有 key 要填。
    chat_base_url: str
    chat_api_key: str
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str
    # 思考链控制。三项都留空就用上游默认,填了才传。
    # 关不关是上游的能力、不是参数写法:同一个 thinking.type,硅基流动的 DeepSeek 和
    # MiniMax-M3 上能关(实测 22.4s/318 token → 1.4s/16),MiniMax-M2.x 上会被静默忽略。
    chat_thinking: str = ""           # disabled 关 / adaptive 开
    chat_reasoning_effort: str = ""   # 开着时的强度:low / high / max
    chat_reasoning_split: str = ""    # MiniMax 专属:true 让思考进 reasoning_content 独立字段,
                                      # 而不是混在 content 里的 <think>。关不掉思考链时靠它兜底
    token_budget: int = 2000
    database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp"
    test_database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp_test"
    # 业务库连接池:默认 5+10=15 远小于并发,高并发下请求排队等连接,显式调大
    db_pool_size: int = 20          # 常驻连接数
    db_max_overflow: int = 20       # 突发临时连接(峰值上限=20+20=40)
    # 知识库检索
    embed_model: str = "BAAI/bge-m3"          # 上游真实名(无网关别名可用)
    milvus_uri: str = "http://localhost:19530"   # Lite → Standalone
    # Milvus 检索线程数:同步 pymilvus 多线程共享 client 会间歇空返回,故配每线程独立
    # client(见 milvus_client)。设 1 回到单线程独占;4 为高并发并行检索的小池
    milvus_workers: int = 4
    milvus_timeout_seconds: float = 5.0  # 在线检索的单次 Milvus 总超时
    health_check_timeout_seconds: float = 1.0  # readiness 单依赖探活上限
    # 混合检索 + 重排
    rerank_model: str = "BAAI/bge-reranker-v2-m3"   # 上游真实名
    recall_top_k: int = 50        # dense/BM25 各召回 Top-50
    rerank_top_k: int = 10        # 精排出 Top-10
    subquery_split: bool = True   # 一问多意图时按子句拆开各检索一遍再轮转合并(见 retrieval)
    rerank_min_score: float = 0.3 # 重排最高分低于此 → 检索证据低,拒答
    # 图编排
    max_agent_steps: int = 6              # ReAct 环最大步数(封顶,超则兜底)
    # token 花销不在环里卡:那是成本控制,统一纳入 Langfuse 观测统计。
    # tokens_used 仍逐步累加,进 trace 供排障和统计,只是不再当停止条件。
    # saver 驱动 URL(底层 asyncmy 只认 mysql://,不能用 SQLAlchemy 的 mysql+asyncmy://)
    checkpointer_url: str = "mysql://root:root@localhost:3306/mewhelp_checkpoints"
    # checkpointer 连接池:AsyncMySaver 支持传入 asyncmy pool。池化 + 失效自愈,
    # 避免单连接在 MySQL 重启/空闲断连后永久失效。
    checkpointer_pool_min: int = 1
    checkpointer_pool_max: int = 20
    checkpointer_pool_recycle: int = 3600   # 秒,短于 MySQL 默认 wait_timeout 28800
    # 上下文任务识别单次调用的模型槽位；留空回落 CHAT_MODEL。
    intent_base_url: str = ""         # 空=回落 chat_base_url
    intent_api_key: str = ""          # 空=回落 chat_api_key
    summary_base_url: str = ""        # 空=回落 chat_base_url
    summary_api_key: str = ""         # 空=回落 chat_api_key
    intent_model: str = ""            # 上下文任务模型名;空=回落 chat_model
    # 会话上下文管理(滑窗 + 异步摘要)
    summary_model: str = ""               # 摘要模型,空=回落 chat_model
    # + 上下文预算:窗口按块分配,系统提示/检索证据/输出各占一块,滑窗拿剩下的
    model_context_window: int = 0           # 模型窗口。留 0 表示按 chat_model 名字查表(见 core/budget),
                                            # 填非 0 则以这里为准。OpenAI 兼容接口拿不到这个值,只能本地配
    context_budget_turns: int = 20          # 预算按多少轮的最坏情况留;这个量以内的对话不会被裁掉
    max_user_input_tokens: int = 2000       # X:单轮用户输入上限,约 1400 汉字
    max_output_tokens: int = 10000          # Y:单轮输出上限,兼作 API max_tokens。实测最长答复
                                            # 872 字≈1000 token,窗口 1M 下留 1w 只占 1%
    system_prompt_tokens: int = 800         # 实测旧值 700(AGENT_SYSTEM 208 + 5 工具 schema 476)；
                                            # 新增"外部内容不可信"红线后上调，精确值待重新实测
    evidence_tokens_per_chunk: int = 160    # 实测:answer 99 字 + 问法 10 + 标题路径 20,加编号格式
    # 层 2(半压层)的形态:用户原话一字不动,只压客服答复和大块工具结果
    layer1_ratio: float = 0.7               # 层 1(原文)占滑窗预算的比例,其余归层 2
    layer2_reply_keep_chars: int = 60       # 降到层 2 的客服答复留多少字,首句通常就是结论
    layer2_tool_keep_tokens: int = 200      # 工具结果小于这个数就原样留,大块的压成一行
    tool_result_max_tokens: int = 3000    # 单条工具结果回灌模型的硬上限,执行引擎按它截断。
                                          # 不卡就是无界的:实测 query_faq 单次返回 4251 token
    agent_step_ai_tokens: int = 500       # ReAct 中间步 AI 消息的估值:tool_call 参数,
                                          # 外加关不掉思考链时混在 content 里的那段
    summary_tokens: int = 750               # 当前滚动摘要的预算
    budget_safety_margin: int = 1000        # 估算误差余量
    # count_tokens_approximately 默认 chars_per_token=4.0 按英文定,中文偏低(实测 29 个汉字
    # 估成 12 token)。中文语料按 1 字≈1.2 token 校准。
    zh_chars_per_token: float = 1.2
    # 工具系统(注册中心 + 执行引擎 + MCP 接入)
    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"    # 物流 MCP Server
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"   # 售后 MCP Server
    tool_default_timeout: float = 5.0    # 内置工具默认超时(秒)
    mcp_tool_timeout: float = 10.0       # MCP 工具默认超时(走 HTTP,放宽)
    mcp_spec_cache_ttl: float = 60.0     # MCP 工具清单缓存 TTL(秒);0=关闭缓存回到现拉
    tool_max_retries: int = 2            # 只读工具暂时性故障最大重试次数
    demo_ticket_delay_seconds: float = 0.0  # 验收 6:>0 时 create_ticket 人为变慢(写超时演示)
    # 可观测(Langfuse 自部署;三者齐全才挂回调,缺省时系统照常跑、测试环境不依赖)
    # 环境变量名与 Langfuse SDK 保持一致:LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = ""     # 如 http://localhost:3000(自部署地址,数据不出门)
    # L2 成本口径: 按 USD / 1M token 配置, 0 表示尚未配置价格。
    # deepseek-flash 基线按峰时未命中缓存输入价与输出价估算;不应用缓存折扣。
    langfuse_input_price_per_million: float = 0.0
    langfuse_output_price_per_million: float = 0.0
    # 置信度闸(正式版):阈值由 make calibrate-confidence 在 RAG 评估集上校准回填,不拍脑袋
    # 实测:可答桶 p50=0.715 vs 应拒桶 p50=0.105/max=0.251,YoudenJ 最优点 0.26
    # (可答通过率 85%、应拒放行率 0%,报告见 data/observability/reports/confidence_calibration.txt,
    #  「观测与成本」页 /observability 上也能看,推荐值与这里不一致时页面会标出来)
    evidence_confidence_threshold: float = 0.26
    # 阶段二 语义缓存(Redis 集中式,多实例共享)
    redis_url: str = "redis://localhost:6379/0"   # 本地应用连映射端口;容器内用服务名 redis
    cache_ttl_seconds: int = 3600                 # 聊天答案缓存过期
    cache_embed_ttl_seconds: int = 86400          # 嵌入结果确定性强,给更长 TTL
    cache_key_prefix: str = "mewhelp"             # key 命名空间,避免与其他应用冲突
    # 本地同源 Session 认证
    session_ttl_seconds: int = 86400
    session_cookie_name: str = "mewhelp_session"
    session_cookie_secure: bool = False
    allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    auth_customer_username: str = ""
    auth_customer_password: str = ""
    auth_admin_username: str = ""
    auth_admin_password: str = ""
    auth_support_username: str = ""
    auth_support_password: str = ""
    human_handoff_enabled: bool = True
    # 直查层：订单/物流只读状态查询确定性直查，绕过 ReAct。已验收并正式开启；
    # 关闭 enabled 即完全恢复原链路。
    direct_query_enabled: bool = True
    # 输入信任边界：外部内容清洗/围栏。已完成四档验证并正式启用；
    # 如需回退，把 enabled 置 False 即完全恢复原链路。
    trust_boundary_enabled: bool = True
    external_content_max_chars: int = 4000
    refund_evidence_dir: str = "data/refund-evidence"
    refund_evidence_max_bytes: int = 20 * 1024 * 1024
    vision_base_url: str = ""
    vision_api_key: str = ""
    vision_model: str = ""
    vision_max_tokens: int = 1200
    # 售前导购：商品检索/对比/推荐/意向单。默认开启；关闭 enabled 即完全回退现有 product 路由。
    # 意向单不创建订单、不扣库存、不接支付。
    presales_enabled: bool = True
    presales_intent_min_confidence: float = 0.6
    presales_max_candidates: int = 5
    presales_only_in_stock: bool = True
    # Text-to-SQL 生成器最多允许的澄清轮数。
    presales_clarify_max_rounds: int = 1
    presales_rank_enabled: bool = True
    presales_rank_weight_price: float = 0.4
    presales_rank_weight_spec: float = 0.3
    presales_rank_weight_warranty: float = 0.2
    presales_rank_weight_stock: float = 0.1
    # Text-to-SQL migration mode. It stays disabled until the dedicated read-only
    # DSN, view grants, policy and release gates have been verified in deployment.
    presales_database_url: str = ""
    presales_sql_generation_timeout_ms: int = Field(default=10_000, ge=100, le=60_000)
    presales_sql_generation_max_tokens: int = Field(default=800, ge=64, le=2_000)
    presales_sql_db_timeout_ms: int = Field(default=1_500, ge=50, le=30_000)
    presales_sql_ready_timeout_ms: int = Field(default=10_000, ge=500, le=60_000)
    presales_sql_exec_timeout_ms: int = Field(default=2_500, ge=100, le=60_000)
    presales_sql_pool_size: int = Field(default=2, ge=1, le=20)
    presales_sql_pool_timeout_ms: int = Field(default=500, ge=50, le=10_000)
    presales_sql_max_result_bytes: int = Field(default=65_536, ge=1_024, le=1_048_576)
    presales_sql_max_chars: int = Field(default=12_000, ge=256, le=50_000)
    presales_sql_max_selects: int = Field(default=5, ge=1, le=10)
    presales_sql_max_depth: int = Field(default=2, ge=1, le=5)
    presales_sql_max_nodes: int = Field(default=400, ge=20, le=2_000)
    presales_sql_schema_version: str = "presales-catalog-v1"
    presales_sql_policy_version: str = "presales-sql-policy-v1"
    presales_sql_vocab_enabled: bool = True
    presales_sql_vocab_ttl_seconds: int = Field(default=300, ge=0, le=86_400)
    presales_sql_self_repair_enabled: bool = True
    presales_kb_enrichment_enabled: bool = True
    presales_kb_top_k_per_product: int = Field(default=2, ge=1, le=5)
    presales_kb_timeout_ms: int = Field(default=2_000, ge=100, le=10_000)
    # 售后联合诊断（场景 1 硬件故障）：18 题脚本评测 + 真实链路冒烟通过后默认开启；
    # 关闭时 repair_or_warranty 回退 prepare_ticket（D2 回退开关）。
    diagnosis_enabled: bool = True
    diagnosis_max_tool_steps: int = 2
    # Agentic RAG 有界补检循环（P0-1）：证据闸判不足时先有界补检再拒答。
    # G3 组合态端到端验收通过后默认放量；关闭 enabled 即恢复单轮检索现状(D2)。
    agentic_rag_enabled: bool = True
    agentic_rag_max_rounds: int = 2          # 追加补检轮次上限,总检索轮次 ≤ 3
    agentic_rag_max_queries_per_round: int = 2
    # 整轮时间预算守卫:剩余预算 < 单轮预估成本(gap+selfcheck+嵌入+重排)时不再补检,
    # 避免把用户等待拖过预算(协同规格 §2.4 不变量 6)。
    agentic_rag_turn_budget_seconds: float = 15.0
    agentic_rag_round_cost_seconds: float = 4.0
    # 跨会话长期记忆（MySQL 结构化画像 + Milvus 用户情节向量）
    ltm_enabled: bool = True
    ltm_debounce_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)
    ltm_profile_max_items: int = Field(default=12, ge=1, le=50)
    ltm_episode_top_k: int = Field(default=5, ge=1, le=20)
    ltm_milvus_collection: str = "user_episodic_memories"
    ltm_time_decay_half_life_days: float = Field(default=45.0, ge=1.0, le=3650.0)
    long_term_memory_tokens: int = Field(default=300, ge=0, le=4000)
    # 在线事务型多 Agent（复合跨领域只读并发会诊 + 代码级句柄验真）
    multi_agent_enabled: bool = True
    multi_agent_max_parallel: int = Field(default=3, ge=1, le=5)
    multi_agent_specialist_timeout_seconds: float = Field(default=4.5, ge=0.5, le=30.0)


settings = Settings()
