# 第二轮修复：NASA 响应校验与画像删除一致性

## 基线与范围

用户已确认上一轮两项回归测试通过并完成 Git 提交。开始本轮时工作区干净，HEAD 为 `f605cfa`，前一提交为 `b301982`。

本轮不调整路由、专家任务语义、SSE 协议、JEV 阈值或前端；不调用真实 LLM、NASA、Redis 或 Milvus，不提交或推送 Git。

## NASA 请求和 APOD 响应

### 问题

- APOD 和 NEO 直接使用顶层 `httpx.get`，每次新建连接并继承环境代理，与项目其他直接连接的数据源策略不一致。
- APOD 用下标读取字段，没有校验必填字段、媒体类型、URL 和返回日期是否符合请求。
- HTTP 异常字符串可能带有完整请求 URL，包括查询参数中的 API 密钥。
- 所有 APOD 资源都被标为图片，视频日期展示不准确。

### 修复

- 复用 `trust_env=False` 的客户端，设置连接及读取超时，在应用关闭时释放并清除缓存。
- 使用已有 Pydantic 校验 APOD 的标题、日期、说明、媒体类型及 HTTP(S) URL；日期使用规范日历日期，媒体链接不允许携带凭据。
- 校验请求日期格式、APOD 起始日期及响应日期一致性。
- HTTP、连接和 JSON 错误使用不含密钥及原始响应正文的错误消息；工具失败继续遵守既有失败哨兵，不写入缓存。
- 区分图片、视频和其他媒体，附上对应日期的 APOD 原始页面链接。
- APOD 缓存命名空间最初从 v2 升为 v3，验证反馈后再升为 v4，避免复用结构校验或占位检查前的旧内容；不批量删除旧 Redis 键，旧内容按已有 TTL 自行过期。
- NEO 仅复用同一请求客户端和错误处理；未改变目录接口为实时接近事件接口，也未声称本轮完成 NEO 全字段校验。

### 限制

结构校验不能证明内容事实正确。依据用户提供的多日期异常样本，后续增加了有限的确定性规则：拒绝 NASA Science / Science@NASA 通用站点标题、以 Discover the cosmos! 开头的 APOD 页面模板，以及 NASA 官方站点上的已知 logo 文件。检查不增加网络或模型调用，也不宣称能识别所有语义错误。

不要求 hdurl 或 thumbnail_url 必须存在；正常图片和视频可能不提供这些可选字段。页面模板词出现在正常说明中间的引文，也不据此拒绝。

## 画像删除与后台回写

### 问题

上一轮知识记忆有版本保护，画像却直接调用 `save_profile`。删除一条画像后，已经排队或正在提取画像的旧请求仍可能将它重新保存。

### 修复

- 在同一个 SQLite 数据库新增按用户保存的 `profile_revision` 表，不迁移现有画像内容。
- 每轮开始捕获画像删除版本，后台写入携带该版本；版本获取失败仅跳过本轮画像保存，不中断回答。
- `delete_profile` 在单个 `BEGIN IMMEDIATE` 事务内删除画像并递增用户版本，即使条目尚不存在也能阻止在途首次写入。
- `save_profile` 在同一事务内检查版本再写入，旧版本返回 False；显式管理写入不传版本时保持原有可保存行为。
- 删除版本按用户隔离，且与知识记忆版本分开，删除画像不会让知识检索缓存整体失效。
- 用户在后续新一轮主动重新提供资料时，新版本写入仍可成功；不是永久屏蔽该画像键。
- 画像读取、写入与版本访问显式关闭连接；顺带修正知识版本函数中只提交事务、却没有显式关闭 SQLite 连接的问题。

### 取舍

用户删除任一画像时，会使该用户删除之前的全部画像提取任务失效，包括其他画像键。这是有意采取的保守策略，以一个用户级版本避免增加逐键墓碑表。SQLite 的版本校验与写入在事务内完成，不只依赖进程内锁。

该保护针对持久画像库，不删除聊天历史、对话摘要或已经发送给模型的提示内容。

## 验证反馈后的补充修复

- `_get_profile_db` 从连接创建起使用专用锁串行化同进程首次初始化，迁移在 BEGIN IMMEDIATE 事务内完成。持久化的 PRAGMA user_version 只有两张表均就绪后才写入，热态连接不再执行 CREATE / ALTER。事务内重新检查版本，避免另一进程已完成迁移后重复执行。
- 初始化失败回滚且关闭连接，不留下进程内“已初始化”标记；同一路径的数据库删除重建后仍能重新初始化。没有吞掉只读数据库等真实存储错误，也没有修改权限或盲目重试。
- 并发测试增加同步启动屏障，冷、热两种状态各重复五次；每次都要求八个调用全部返回，且版本为八。另测热态无重复 DDL、旧表迁移、失败回滚及重建。
- NASA 测试桩改为显式序列化 JSON，data=None 现在返回真实 null，而不是 HTTPX 的空响应体。空响应与 JSON null 分别测试各自的解析失败和结构失败分类。
- 对完整字段的站点模板、logo、多个日期回填同一内容、不缓存占位响应、上游恢复后成功和跳过旧缓存分别增加回归测试。
- 新一轮定向测试仍在启动 Python 之前被工具服务的模型不可用错误阻断；冷启动竞态修复在用户报告的 Windows pytest 环境中仍需实际复跑确认。

## 测试

新增：

- `tests/domain/test_nasa.py`：有效图片与视频、缺字段、错误类型、错误日期、不安全 URL、错误对象、HTTP/连接/JSON 错误脱敏、失败不缓存、重试恢复、连接复用、关闭生命周期和 NEO 请求复用。
- `tests/memory/test_profile_revision.py`：删除后旧任务回写、删除尚未出现的键、新轮次再次保存、用户隔离、知识版本隔离、请求捕获版本、版本读取失败降级、真实后台协程等待期间删除、连接关闭及并发递增。
- 修改 `test_begin_turn_resets_jev_fields` 的桩，避免状态重置测试访问真实画像数据库。

定向验证命令（在仓库根目录执行）：

```bash
.venv/Scripts/python.exe -I -B -X utf8 scripts/test_offline.py tests/domain/test_nasa.py tests/memory/test_profile_revision.py tests/memory/test_memory_persist.py tests/domain/test_tool_contract.py tests/domain/test_tool_hardening.py tests/agent/test_jev_fastpath.py --basetemp="D:/claude code project/Agent project/.pytest-tmp/round2" -q
```

全量验证：

```bash
.venv/Scripts/python.exe -I -B -X utf8 scripts/test_offline.py tests --basetemp="D:/claude code project/Agent project/.pytest-tmp/round2-all" -q
```

本次 `git diff --check` 通过；执行 Python 和 IDE diagnostics 被工具环境的模型不可用错误拦截，未启动测试进程。不能将上一轮用户已验证的结果当成本轮通过结果。本轮没有真实服务或吞吐测试结果。
