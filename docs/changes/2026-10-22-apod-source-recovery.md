# APOD 持续失败：恢复可核验的数据链路

## 现场与原因

基线为用户已验证提交的 `e82fa65` / `5510a06`。开始工作时工作区干净。

现场日志中多次 `nasa_apod` 调用都返回“疑似站点模板或占位内容”。较早的日志和用户此前的跨日期验证还显示，API 返回过通用标题 NASA Science、回填日期和复用说明。

本次已确认的直接故障是：**来源返回不合格内容时，程序只拒绝，没有提供可核验的替代来源。** 不能据此断定所有请求都因密钥、代理或 NASA 故障而失败，也不能简单移除校验、将占位内容算成功。

## 修复

### 1. API 与页面后备

- 有 NASA 密钥时优先使用 API，保留字段、实际日期和模板检查；该次 API 请求设置较短连接/读取超时。
- 没有密钥时不发送空密钥请求，直接尝试无需 API 密钥的页面。
- API 不可用时，按顺序尝试 MTU APOD 镜像和 NASA APOD 页面；每个候选最多一次，并设置页面超时和后备尝试预算。
- 指定日期使用 `apYYMMDD.html`；最新可用使用 `astropix.html`。
- 后备复用已有抓取安全边界：逐跳检查、公共地址固定、响应大小限制和 TLS 验证，不启用云抓取、不调用额外模型。
- 下载层新增 `fetch_html`，保留 `fetch_text` 的原有行为。HTML 字符串携带最终页面 URL，避免重定向后相对图片链接解析到错误域名。
- APOD 最终页面必须仍位于受信 HTTPS NASA/MTU 域名，不能把第三方跳转页当成可信 APOD。

### 2. 页面内容必须独立核验

新增只读 HTML 提取器，使用标准库，不执行脚本、不加载子资源、不新增依赖。

接受条件包括：

- 页面正文中有明确可见日期；不能从请求参数、URL 或脚本元数据猜日期。
- 显式查询的日期必须与页面日期一致；导航里出现目标日期不能覆盖正文实际日期。
- 从作品内容取得标题，不使用通用站点 `<title>NASA Science</title>`。
- 有 Explanation 正文及可用图片/视频链接，站点导航和已知 logo 不算作品。
- 所有字段继续经过与 API 相同的数据校验；不把 API 的坏字段与页面好字段拼凑成新结果。

失败时保留各来源的脱敏原因；成功时标明实际日期、实际页面来源和“日期页后备”获取方式。不会伪称 API 已恢复。

### 3. 默认查询与缓存

- 不传日期表示“最新可用”，不再强行把本地/美国当天塞进 API 日期参数。
- 当天尚未发布时，允许返回最新实际发布日期，并明确提示以返回日期为准。
- 最新可用缓存 300 秒，避免将昨日资料锁住 24 小时；指定日期缓存 86400 秒。
- 最新查询不再依赖 America/New_York 时区数据库来生成请求日期。
- 命名空间升为 `nasa:apod:v5`；后备成功结果可缓存，所有来源均失败时不缓存。

## 验证

新增 `tests/domain/test_apod_page.py`，覆盖经典日期页、视频、通用站点标题、错误日期、导航日期、脚本元数据、无 Explanation、logo、API 模板恢复、无密钥后备、候选源切换、重定向媒体解析、非可信来源拒绝、最新发布日期与缓存 TTL。

原 API 错误测试隔离真实页面请求；没有用联网偶然成功掩盖应失败的单元测试。同步更新了默认查询和缓存版本的断言。

离线验证：

```bash
.venv/Scripts/python.exe -I -B -X utf8 scripts/test_offline.py tests/domain/test_apod_page.py tests/domain/test_nasa.py tests/domain/test_tool_hardening.py tests/domain/test_fetch_latency.py tests/domain/test_tool_contract.py -q
```

独立真实数据源验证（不启动 Web，不调用 LLM、搜索或记忆库，不输出密钥）：

```bash
.venv/Scripts/python.exe -I -B -X utf8 scripts/check_apod.py
.venv/Scripts/python.exe -I -B -X utf8 scripts/check_apod.py --date 2026-10-22
```

`git diff --check` 通过。离线测试、公开页面连通性检查和真实数据源检查均已尝试，但被工具服务的模型不可用错误拦截，进程未能启动。因此**没有新的测试通过数量，也没有已证实的在线成功结果**。

## 边界

- 页面解析目前针对包含明确 APOD 日期和 Explanation 的布局；布局未知、日期错误或返回导航页时仍失败，不以猜测补齐。
- 若 API 和两个 HTTPS 页面都不可达，工具仍必须明确失败；代码不能凭空恢复网络或制造当日数据。
- 静态校验和可信来源不能证明每个事实正确；本次解决的是拒绝坏来源后的可用性缺口，不是通用事实核验系统。
- 没有改动用户配置、密钥、Redis 数据或已有记忆，也没有提交/推送 Git。

---

## 后续重查（同日稍晚，用户报「一直失败」后）

上面那套方案实际没能让 APOD 恢复可用。重查后确认真实原因是四条叠加：

| # | 真因 | 证据 |
|---|---|---|
| 1 | `api.nasa.gov` 持续 **HTTP 500** | 带日期/不带日期一致；换假 key 返回 403，说明 key 校验本身正常 |
| 2 | `apod.phy.mtu.edu` **域名已不存在** | `getaddrinfo` 3.46 秒后 `Errno 11001` |
| 3 | `apod.nasa.gov` 整体 **301 → `science.nasa.gov`** | 跟随跳转要再花一次 DNS + 请求，每源 6 秒预算不够 |
| 4 | **错误消息错位** | 日志报「DNS 解析超时」，而 `apod.nasa.gov` 系统解析只要 0.00 秒 |

第 4 条是排查的主要障碍：`fetch_html` 先按 `max(0.01, deadline - now)` 去解析 DNS、再检查预算，
预算耗尽时 DNS 只拿到 0.01 秒，必然超时，于是每条失败都指向 DNS。实际当时 301 响应已经回来了。

### 页面解析这条路为什么放弃

`parse_apod_page` 是按旧站 `apod.nasa.gov` 的 `<center>` + `<b>` 结构写的，而现在的
`science.nasa.gov` 是 WordPress。实测拿真实页面喂进去：

```
title: "Suggested Searches"          ← 导航栏文字
url:   googletagmanager.com/ns.html  ← 埋点 iframe
```

也就是说这条「第三层兜底」在线上要么失败、要么给出错误内容。已连同
`src/starforge/sources/apod_page.py` 与 `tests/domain/test_apod_page.py` 一并删除
（生产代码 -125 行、测试 -16 条）。`nasa.py` 同步去掉 `_APOD_PAGE_ROOTS` /
`_load_apod_page` / 页面尝试循环。

理由：RSS 与页面是同一站点的两个入口，一起挂的概率高；与其保留一个不可靠的兜底，
不如让「API → RSS」两条都经过验证的路径失败时明确报错。

### 现在的链路

```
RSS → 失败

RSS: https://science.nasa.gov/feed/?post_type=image-article
```

**API 已从 APOD 链路中移除**（`_get_json("/planetary/apod")` 不再被 `apod()` 调用）。
它长期 500，留在前面只会每次多等一轮；RSS 字段足够（标题/日期/说明/媒体/原文链接），
且与 API 需经过同一套 `_apod_data` 校验收口。`_get_json` 仍被 NEO 工具使用，未删除。

RSS 有两个坑，都已处理：

1. **XML 声明缺空格**（`xmlns:apod="..."xmlns:media=...`），`ET.fromstring` 直接
   `not well-formed`；改为按 `<item>` 切块用正则取字段。
2. **`description` 是 WordPress 自动摘要**（「The post ... appeared first on NASA Science.」），
   不能当说明用；真正的说明在 `content:encoded` 里以 `Explanation:` 开头的 `<p>`。

### 顺带修掉的 DNS 预算问题

`science.nasa.gov` **冷缓存首次 DNS 解析实测 7.5 秒**，而 `fetch_connect_timeout` 是 3 秒，
所以新进程第一次取 APOD 必然报「DNS 解析超时」。
新增 `fetch_dns_timeout`（默认 10 秒）与连接超时分离——DNS 慢不等于主机不可达；
域名不存在会立即返回 NXDOMAIN，不会拖慢失败路径。两条契约都有测试钉住。

### 本次验证结果

```
2026-10-22  The First Green Star, WD J1330+6435      图片
2026-10-20  An Anticrepuscular Rainbow Fan           图片
2026-10-18  Sonified: Eagle Nebula Pillars           视频（YouTube embed）
```

三个日期三条不同内容，说明不是缓存或占位在冒充。端到端「今天的 NASA 每日天文图是什么」
→ 16.3 秒 / 686 字，标题、图片、来源均正确。全量 **621 passed**。

### 仍然成立的边界

- API 与 RSS 同时不可达时工具明确失败，不猜日期、不拿旧内容顶替。
- RSS 条目自身的正确性仍由 NASA 保证，本地只做结构与占位校验（站点标题、模板开头、logo）。
- `nasa_tools` 的缓存语义未变：不传日期 = 最新可用（300 秒 TTL），指定日期 86400 秒。

### 再调整：APOD 只走 RSS

用户反馈「来源这里我们不用 api，反正也能正常访问获取」。确实如此，而且 API 每次要多等一轮：

```
API 不可用（3s 超时） → RSS 抓取 → 合计 9.62s
直接 RSS                        → 2.17s
```

因此 `apod()` 删掉 API 分支，只保留 RSS：

- `_get_json("/planetary/apod")` 不再被调用（`_get_json` / `_client()` 仍供 NEO 使用）
- 输出文案从「APOD RSS 后备（NASA API 未提供可用资料）」改为「NASA APOD（RSS）」，
  不再出现「API 未返回可用资料」这类让用户困惑的话
- 相应删掉 12 个依赖 API 路径的 APOD 测试；字段与占位校验改为直接测 `_apod_data`
  （RSS 与 API 走同一套校验，测校验本身更稳）；错误脱敏测试改挂 NEO 接口

实测（清空缓存后）：

| 场景 | 工具耗时 | 整轮 |
|---|---|---|
| 冷缓存（走真实 RSS） | **2.17s** | 12.3s |
| 命中预热/缓存 | **0.00s** | 7.2s |

整轮剩下的时间全是 LLM 生成，与 APOD 无关。全量 **617 passed**。
