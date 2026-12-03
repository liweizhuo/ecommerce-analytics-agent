# 架构与Agent分工

```mermaid
flowchart TD
    UI[原生Web页面] --> HTTP[HTTP与会话服务]
    HTTP --> Board[看板计算与缓存]
    HTTP --> Context[问题、筛选与对象上下文]
    Context --> Plan[LLM协调器]
    Plan --> Direct[直接调用数据工具]
    Plan --> DAG[LangGraph专业任务图]
    DAG --> Worker[独立Prompt与工具范围的Worker]
    Worker --> Handoff[发现、假设、缺口、来源交接]
    Direct --> Evidence[本轮真实证据]
    Handoff --> Evidence
    Evidence --> Answer[LLM综合与数值、引用校验]
    Answer --> UI
    Worker --> MCP[MCP工具与只读SQL]
    MCP --> DB[(DuckDB)]
```

## 业务流程

1. 应用页面筛选，整理当前问题、已选对象和有界会话摘要。
2. 协调器选择直接查询、澄清，或提交包含目标、能力与依赖的任务图。
3. 宿主验证计划并实际执行。可以并行的节点并行，需要上游证据的节点等依赖就绪。
4. 专业Worker读取真实工具结果及已读依赖，交回发现、假设、缺口和来源。
5. 综合阶段形成业务分析，再核对数字、范围与引用。本轮证据和历史承接上下文分开。

业务任务图的角色与能力统一定义在 `configs/agent_capabilities.json`；角色Prompt在 `configs/agents/`。任务不要求每次启用全部角色。缺失天气等能力登记缺口，其他调查继续。

| 专业方向 | 主要职责 |
| --- | --- |
| 经营 | 指标结构、期间变化、贡献和综合判断 |
| 商品供给 | 成交商品与品类构成、价格和商家供给线索 |
| 顾客 | 买家覆盖、购买频次、复购和群体结构 |
| 履约 | 延迟、发运和运输阶段、地区与商家差异 |
| 评价 | 评分分布、评论原文和样本诉求 |

Hub专项委派入口负责外部仓库资源检索。实际工具目录还保留基础统计、评论、商家等专门委派入口；它们仍被协调器调用，不能仅因为较早实现而删除。公开能力以注册表及实际工具发现为准。

## 模块职责

| 路径 | 职责 |
| --- | --- |
| studio_server / studio_backend | HTTP、看板接口、会话恢复及请求隔离 |
| unified_agent / assistant_* | 主图、上下文、缓存、预算及回答收尾 |
| investigation/ | 计划合同、调度、专业Worker、交接和综合 |
| agent_runtime/ | 基础专业工具循环和任务产物存储 |
| framework_runtime | LangChain模型/工具适配、LangGraph图执行 |
| mcp_bridge / mcp_data_server | MCP stdio；不向数据子进程传模型密钥 |
| data_tools / analysis_tools | SQL边界及确定性分析计算，不含旧版问答Prompt |
| analytics / deep_analytics / workspace / presentation | 数据口径、专题计算、总览指标和Plotly图 |
| conversation_* | 类型化对象记忆、SQLite会话与检查点 |
| dashboard_cache | 可选共享缓存，断线回退 |

缓存链路为浏览器 → Python LRU → Redis → 数据计算。Redis仅缓存公开看板，Key包含模块、完整筛选及数据/代码版本；会话、证据和计费不迁入Redis。
