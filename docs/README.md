# StarForge 文档

启动、API 和项目概览见[项目 README](../README.md)。

## 开发与运行

- [上下文工程](context-engineering.md)说明历史压缩、预算、专家交接和观测事件。
- [记忆系统](memory-system.md)说明知识、画像、主题来源与会话检查点。
- [浏览器会话存储](browser-conversation-storage.md)说明保存恢复与旧版快照退役条件。
- [Redis 缓存与恢复](changes/2026-11-10-Redis缓存与恢复改造.md)记录实例配置、兼容性、恢复和指标口径。
- [原生评测指南](agent-eval-native.md)说明运行、评分、结果归档、重评和配对比较。
- [评测集 v2](agent-eval-v2.md)记录 57 道题的来源与设计。
- [代码注释规范](code-comment-policy.md)说明日常维护约定。

## 设计与实验记录

- [DeepSeek 会话标题与云抓取缓存](2026-11-15-chatbot-feature-comparison.md)
- [天体名称解析与观星能力](changes/2026-10-21-天体名称解析方案.md)
- [APOD 数据源恢复](changes/2026-10-22-apod-source-recovery.md)
- [间接提示词注入防护](changes/2026-10-04-间接提示词注入防护.md)
- [长期记忆时效过滤](changes/2026-09-21-记忆时效闸.md)

带日期的文档记录当时的实验、设计或修复。现行配置、接口和实现以源码及测试为准。
