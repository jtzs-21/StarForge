"""当日历法信息（数据源：接口盒子 apihz.cn 的「万年历[取当日信息]」）。

**只取历法与星宿，不取黄历择日。** 这个接口返回约 88 个字段，其中宜忌、彭祖百忌、
胎神方位、吉神方位、二十八宿吉凶与歌诀等都是择日/命理内容（歌诀里甚至有"家破人亡
不可当"这类句子）。StarForge 是天文科普，把这些喂给模型会和它的输出口径直接冲突 ——
用户问"今晚能看木星吗"，回答里冒出"今日宜祭祀、忌嫁娶"。

所以 `_WANTED` 是**白名单**而非黑名单，且裁剪发生在取数处（`fetch_day_info`）而不是
展示处：厂商将来新增命理字段漏不进来，展示层多读一个字段也拿不到值。

**星宿取 `XIU` 而不是 `xingxiu`**：同一份返回里两个字段给的宿互相矛盾（实测两次
样本，`XIU` 都与 `GONG`/`SHOU` 自洽，`xingxiu` 有一次不自洽 —— 见
`tests/test_calendar.py::test_mansion_matches_palace`）。
"""

import httpx

from starforge.config import settings

_ENDPOINT = "https://cn.apihz.cn/api/time/getday.php"

# 白名单：阳历 / 农历 / 生肖 / 节气 / 值日星宿及其宫与神兽。见模块 docstring。
_WANTED = (
    "ynian", "yyue", "yri", "xingqi",             # 阳历 + 星期
    "nnian", "nyue", "nri", "shengxiao",          # 农历 + 生肖
    "jieqi", "jieqimsg",                          # 节气
    "XIU", "GONG", "SHOU",                        # 值日星宿、四宫、四神兽
)

# 二十八宿 → 四宫。只用于自检（宿名与宫必须相符），不参与输出。
_PALACE = {
    "角": "东", "亢": "东", "氐": "东", "房": "东", "心": "东", "尾": "东", "箕": "东",
    "斗": "北", "牛": "北", "女": "北", "虚": "北", "危": "北", "室": "北", "壁": "北",
    "奎": "西", "娄": "西", "胃": "西", "昴": "西", "毕": "西", "觜": "西", "参": "西",
    "井": "南", "鬼": "南", "柳": "南", "星": "南", "张": "南", "翼": "南", "轸": "南",
}


def fetch_day_info() -> dict:
    """取当日信息，**已裁到白名单字段**。缺 key、网络失败、接口报错都抛异常，由工具层兜底。"""
    if not (settings.apihz_id and settings.apihz_key):
        raise RuntimeError("未配置 APIHZ_ID / APIHZ_KEY（apihz.cn 后台「个人资料」里取）")
    resp = httpx.get(
        _ENDPOINT,
        params={"id": settings.apihz_id, "key": settings.apihz_key},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    # 接口用 code=200 表示成功，其余都是错误（含限流），msg 里是原因
    if str(data.get("code")) != "200":
        raise RuntimeError(f"apihz 返回 {data.get('code')}：{data.get('msg') or data}")
    # 这里就裁掉：白名单得是**边界**，不能只是一句注释。裁在取数处之后，
    # 即使将来有人在 format_day_info 里顺手多读一个字段（比如照着接口文档抄
    # `XIUSONG`），生产路径上也拿不到值 —— 择日内容进不了提示词。
    return {k: v for k, v in data.items() if k in _WANTED}


def format_day_info(data: dict) -> str:
    """把接口返回格式化成给模型看的文本 —— **只输出白名单字段**。

    缺字段就省略那一句，不用默认值编一个（宁缺勿造）。
    """
    def v(key: str) -> str:
        return str(data.get(key) or "").strip()

    out = []

    y, m, d = v("ynian"), v("yyue"), v("yri")
    if y and m and d:
        line = f"今天是 {y}年{int(m):02d}月{int(d):02d}日"
        if v("xingqi"):
            line += f" 星期{v('xingqi')}"
        out.append(line + "。")

    lunar_year, lunar_month, lunar_day = v("nnian"), v("nyue"), v("nri")
    if lunar_month and lunar_day:
        line = f"农历{('' if not lunar_year else lunar_year + '年')}{lunar_month}{lunar_day}"
        if v("shengxiao"):
            line += f"，生肖{v('shengxiao')}"
        out.append(line + "。")

    # jieqimsg 已经含节气名与距下一个的天数，比单独一个 jieqi 信息全
    if v("jieqimsg"):
        out.append(f"节气：{v('jieqimsg')}。")
    elif v("jieqi"):
        out.append(f"当前节气：{v('jieqi')}。")

    mansion = v("XIU")
    if mansion:
        line = f"今日值日星宿：{mansion}宿"
        palace, beast = v("GONG"), v("SHOU")
        if palace and beast:
            line += f"（{palace}方{beast}）"
        out.append(line + "。")

    return "".join(out)
