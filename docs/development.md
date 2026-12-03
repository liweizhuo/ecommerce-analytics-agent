# 开发与脚本

Python3.10、Node.js、PowerShell；默认Windows浏览器验收用Edge。安装命令见根README。

## 入口

| 脚本 | 用途 |
| --- | --- |
| setup_local.py | 创建缺失目录和本地配置，永不覆盖已存在的密钥或额度 |
| start_dashboard.ps1 | 启动或-Restart当前项目服务 |
| start_studio_web.py | 原生Web入口 |
| download_data.py、run_pipeline.py、build_models.sql | 下载、审计及建模 |
| run_all.ps1 | 显式重建流水线，包含报告导出 |
| finalize_reports.py、export_comprehensive.py | 数据准备流水线需要的报告导出 |
| check_project.py | 统一离线检查；--quick只做静态、格式和语法检查 |
| check_studio_e2e.py | 隔离服务的10模块/40专题浏览器检查 |
| check_demo.py | 脚本模型替身的三轮完整调查演示 |
| check_redis.py | 显式检查真实Redis；唯一验证Key，用完删除，不清空其他缓存 |
| check_repository.py | 查看源码提交候选，不提交、不推送 |

## 配置

- `.env`：LLM_API_KEY、LLM_BASE_URL、LLM_MODEL。进程环境变量覆盖文件值。
- llm_budget.example.json：可提交的预算模板；实际llm_budget.json属于本地个人配置。
- agent_limits.json：交互与深度调查的执行阈值。
- agent_capabilities.json与agents/：实际能力注册和角色Prompt。
- conversation_memory.json：会话摘要及记忆约束。
- ai_topics.json：标准分析工具的专题映射。
- redis_cache.json：可选看板缓存；本机6380，默认TTL一小时，断线短路回退。

Redis启动：`docker compose -f compose.redis.yaml -p olist-cache up -d`；关闭用相同命令前缀加`stop`。不启动Redis也能查询。容器限256MiB，数据限128MiB，不持久化可重算缓存。Docker/WSL本身还有额外内存开销。

代码按四空格、120列格式化；说明口径和非显然逻辑，避免大量无意义换行。HTTP、编排、工具和计算分层。新能力必须接入实际注册、执行和证据流程，不能只增加展示文案。

`.github/workflows/checks.yml`仅执行无需业务数据、无需密钥的检查。正式推送前检查暂存清单；不上传.env、数据、SQLite、日志、会话、用量和本地产物。代码许可证尚未指定。
