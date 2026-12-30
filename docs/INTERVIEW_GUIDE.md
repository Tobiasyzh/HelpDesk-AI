# 简历与面试指南

## 简历项目名称

**企业知识库与智能工单多智能体平台｜Python、FastAPI、LangChain、LangGraph、DeepSeek、LangSmith、Docker**

可按实际完成和掌握情况写成：

- 设计企业内部知识问答与 IT 工单一体化平台，基于 LangChain 完成文档切分、查询改写、向量检索和带来源的 RAG 回答，支持零 API Key 演示及真实 LLM 可配置切换。
- 使用 LangGraph 构建 Supervisor、Query Planner、Knowledge、Ticket、Ticket Triage 五智能体协作图；Knowledge Agent 通过 ToolNode 动态调用只读检索工具，Ticket Agent 动态判断是否调用受限草稿工具，并通过 SQLite Checkpoint 与 `interrupt/Command` 实现可恢复的人工审批。
- 接入 DeepSeek 驱动意图路由、检索规划、RAG 回答、工单结构化与分诊，通过 LangSmith Trace ID 追踪父图、子图、节点和模型调用耗时。
- 基于 FastAPI 实现认证、RBAC、同线程上下文判断、会话历史、知识库管理、工单状态机和审计日志，区分业务持久化与 Agent 运行状态，并提供 SSE、Docker Compose 和健康检查。
- 编写端到端自动化测试，覆盖用户隔离、管理员权限、RAG 来源、工单确认/取消和非法状态迁移；默认离线运行，避免测试依赖外部模型稳定性。

不要写没有真实实现或自己讲不清的吞吐量、准确率和“提升百分比”。

## 60 秒介绍

“这是一个企业知识库和 IT 工单结合的五智能体项目。Supervisor 使用 DeepSeek 判断请求类型；知识路线由 Query Planner 改写查询，再由 Knowledge Agent 检索并生成带来源回答；工单路线由 Ticket Agent 创建草稿，再由 Ticket Triage 判断类别、影响、优先级和负责团队。父图在 interrupt 节点暂停，只有人工确认后才进入 OPEN。业务数据和 checkpoint 分库保存，LangSmith 通过 Trace ID 展示父图、子图与模型调用耗时。”

## 高频问题

### 为什么不用一个普通的 Agent 循环？

问答可以普通串联，但工单有暂停、外部确认、恢复和状态追踪。显式图比自由循环更容易限制副作用、定位失败步骤和解释业务流程。

### LangChain 和 LangGraph 各自做什么？

LangChain 提供模型统一接口、Prompt、文档切分、Embedding 和向量存储；LangGraph负责状态、节点、条件边、checkpoint 和人工审批编排。

### Checkpoint 和聊天记录有什么区别？

聊天记录是给用户查看的业务数据。Checkpoint 保存图的内部执行状态，用于从 interrupt 处恢复；两者生命周期、结构和查询目的不同。

### 为什么工单先写 DRAFT，再 interrupt？

人工需要看到稳定的草稿 ID 和内容才能决定。DRAFT 不进入正式队列；确认后状态迁移为 OPEN。这样既保留操作痕迹，又不把草稿误当已提交工单。

### 如何防止越权？

服务端从签名令牌解析身份，不相信前端传 user_id；创建或读取会话时验证 owner；普通员工只能看自己的工单；文档写操作、状态推进和审计查询要求 admin。

### 为什么向量库用内存，业务数据用 SQLite？

作品部署以简单、可复现为目标。原始文档持久化在 SQLite，索引只是可再生数据，启动时重建即可。生产数据增大或多实例时应换 pgvector/Milvus 并做增量索引。

### 本地 Hash Embedding 有什么意义和局限？

它保证没有 Key 也能启动、测试和演示，并维持相似词面匹配。它不具备强语义理解，生产应换正式 Embedding；Provider 工厂让替换不影响业务层。

### Agent 调用工具失败怎么办？

当前写数据库的节点是同步、短事务，并由状态机限制重复操作。接真实外部工单系统时会加入 idempotency key、超时、指数退避、重试上限和人工接管；对不可逆操作仍保留审批。

### 为什么没有做模型评估？

这个版本目标是完成业务闭环和工程化展示，因此优先测试权限、状态机和数据一致性。若产品化，会增加检索召回集、答案忠实度和回归数据集，但不会把少量人工样本包装成可靠指标。

## 建议阅读顺序

1. `models.py`：先认识 API 输入输出和业务枚举。
2. `database.py`：理解表结构与业务事实。
3. `knowledge.py`、`answering.py`：理解 RAG。
4. `agent.py`：手画节点、边和 AgentState。
5. `service.py`：理解一次用例如何落库并调用/恢复图。
6. `api.py`：理解鉴权、RBAC、生命周期和接口。
7. `tests/`：用测试反向验证你是否理解行为。

最后尝试不看代码画出架构图和工单状态图，并从空白写出 `supervisor → ticket_agent → ticket_triage_agent → interrupt → resume → finalize` 的简化版。能解释失败场景和取舍，比背 API 更有面试价值。

只有 `python scripts/live_smoke.py` 使用你自己的有效 Key 完整成功后，才在简历中保留“已接入 DeepSeek 与 LangSmith”的表述；凭据失效时只能说明代码支持该 Provider，不能声称真实联调已通过。
