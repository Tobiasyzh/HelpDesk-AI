# 架构说明

## 1. 多智能体拓扑

系统不是把多个函数叫作多个 Agent。Supervisor、Query Planner、Knowledge、Ticket 与 Ticket Triage 有独立职责、提示词、模型调用与执行轨迹；Knowledge/Ticket Specialist 编译为子图，其余 Agent 作为有界节点挂入父级 StateGraph。父图负责路由和人工审批边界。

```text
用户请求
   │
   ▼
Conversation Context（判断新话题、连续追问与历史回顾）
   │
   ▼
历史回顾请求 ──────────────────────────────────────► History Recall ► END
   │
   ▼
Supervisor Agent（DeepSeek 路由）
   ├── greeting ─────────────────────────────────► END
   ├── out_of_scope ─────────────────────────────► END
   ├── Query Planner Agent（查询改写）
   │      │
   │      ▼
   │   Knowledge Agent 子图
   │      └── decide tool ─┬─► ToolNode检索 ► grounded answer ► END
   │                       └─► direct answer ─────────────────► END
   └── Ticket Agent 子图
          └── decide tool ─┬─► create DRAFT
                           └─► 请求补充信息 ──────────────────► END
                                      │
                                      ▼
                             Ticket Triage Agent
                         分类 ► 影响 ► 优先级 ► 分派
                                      │
                                      ▼
                                human_approval
                                  │ interrupt
                                  ▼
                             用户确认/取消
                                  │ Command(resume)
                                  ▼
                            finalize_ticket ───────► END
```

`AgentState` 保存原问题、上下文判断结果、相关历史、补全问题、改写查询、检索来源、工单草稿、分诊结果和 Agent 执行轨迹。Conversation Context 是进入五 Agent 工作流前的预处理节点：从业务数据库读取同一线程最近 8 条消息，区分 `new_topic`、`follow_up` 和 `history_recall`，仅为连续追问选择相关历史并生成独立请求。每次响应返回 `trace_id` 与节点耗时；同一 ID 可在 LangSmith 中定位整次父图执行，并继续展开子图与模型调用。

## 2. 分层

```text
Web / API
   │ 负责 HTTP、身份解析、参数校验
ApplicationService
   │ 负责一个业务用例的事务顺序和权限边界
LangGraph ─── KnowledgeBase ─── AnswerGenerator
   │                 │                 │
Checkpoint DB     InMemoryVectorStore  ChatModel
   │                 │
   └──────── Database repository ──────┘
            业务 SQLite
```

- `api.py` 不直接编排 Agent 细节，只把当前用户和请求交给服务层。
- `service.py` 创建会话、记录消息、调用或恢复图，并组装稳定的 API 响应。
- `agent.py` 表达 AI 决策流程；数据库写入放在明确的业务节点中。
- `database.py` 只处理持久化，不依赖 FastAPI 或 LangGraph。
- `knowledge.py` 从业务数据库读取文档，切分后构建内存向量索引。
- `providers.py` 隔离模型供应商，测试和演示无需外部服务。

## 3. 数据与状态为什么分开

系统有两类状态：

1. 业务事实：用户、文档、消息、工单、审计。它们写入 `business.db`，可查询、统计和约束。
2. Agent 执行状态：图执行到哪个节点、interrupt 的恢复信息、消息状态。它们写入 `checkpoints.db`。

Checkpoint 不能替代业务数据库。比如工单列表、角色权限和审计需要稳定的数据模型；反过来，业务表也不适合保存 LangGraph 每一步的内部状态。

## 4. RAG 数据流

管理员新增文档后，系统把 SQLite 中的全部文档重新加载并切分。每个 chunk 带 `document_id/title/source/chunk_index` 元数据。Query Planner 先把口语问题改写为短检索查询；Knowledge Agent 绑定只读 `search_enterprise_knowledge` 工具，由模型决定是否调用，调用时通过 ToolNode 执行 Embedding Top-K 检索。生成回答时把片段编号放入 Prompt，API 同时返回结构化来源。连续追问选中的历史消息只用于理解指代与意图，不能作为企业事实依据。

演示模式的 `HashEmbeddings` 对字符、双字组合和单词做稳定哈希并归一化，优点是可离线运行；真实模型模式通过 LangChain 接口替换 Embedding 和 ChatModel，业务代码不变。

## 5. 权限与安全

- 密码使用 PBKDF2-SHA256、随机 salt 和常量时间比较。
- 访问令牌包含用户、角色和过期时间，并用 HMAC-SHA256 签名。
- 普通员工只能读取知识文档、访问自己的会话和工单。
- 只有管理员能新增/删除知识文档、推进工单状态、查看审计。
- 工单在人工确认前保持 `DRAFT`，避免 Agent 擅自执行有副作用的动作。
- SQL 全部参数化，Pydantic 限制输入长度和枚举范围。

这套令牌是项目内实现的紧凑签名令牌，并非完整 OAuth2/OIDC。生产系统通常接企业统一身份认证。

## 6. 工单状态机

```text
DRAFT ──确认──► OPEN ──接单──► PROCESSING ──处理完成──► RESOLVED ──关闭──► CLOSED
   └──取消──► CANCELLED             └────────────────关闭──────────────► CLOSED
```

API 和服务层都不依赖前端按钮来保证合法性；`transition_ticket` 在后端校验允许的状态迁移，因此直接调用 API 也不能跳过流程。

## 7. 一次知识问答的时序

1. FastAPI 校验令牌，获得当前用户。
2. 服务层创建或验证会话归属，保存用户消息。
3. Conversation Context 判断当前问题与最近对话的关系，只为连续追问选择相关历史并补全“那、还是不行”等指代或省略信息。
4. 图根据补全后的请求分类到知识路由，Query Planner 保留关键实体和故障现象并生成检索查询。
5. KnowledgeBase 返回片段和结构化来源。
6. AnswerGenerator 生成有引用的回答。
7. 服务层保存助手消息并返回统一 `ChatResponse`。

## 8. 一次工单审批的时序

1. 图识别“创建/提交/报修”等动作，Ticket Agent 生成 `DRAFT` 业务记录。
2. Ticket Triage Agent 判断类别、影响范围、最终优先级和负责团队。
3. `await_approval` 调用 `interrupt`；图状态由 SQLite checkpointer 保存。
4. API 返回 `requires_approval=true`、结构化草稿和分诊结果。
5. 用户调用 decision 接口，服务层校验工单归属和状态。
6. `Command(resume=...)` 恢复同一图；确认变 `OPEN`，取消变 `CANCELLED`。
7. 状态变化和操作人写入审计日志。

## 9. 可扩展方向

- SQLite 迁移 PostgreSQL，向量索引迁移 pgvector/Milvus。
- 文档新增异步解析、对象存储、增量索引和权限标签。
- 意图分类从规则升级为结构化输出模型，并保留规则兜底。
- SSE 从应用分片升级为 ChatModel 原生 token stream。
- 工单工具接入真实 Jira、禅道或企业微信审批。
- 在网关增加限流，在工具节点增加幂等键、超时、重试和熔断。

项目没有实现离线评估流水线，这是根据作品项目范围主动取舍；自动化测试验证的是业务正确性与权限，而不是模型效果分数。
