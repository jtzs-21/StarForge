"""当日历法信息（数据源：接口盒子 apihz.cn 的「万年历[取当日信息]」）。"""

import httpx

from starforge.config import settings

_ENDPOINT = "https://cn.apihz.cn/api/time/getday.php"

_WANTED = (
    "ynian", "yyue", "yri", "xingqi",
    "nnian", "nyue", "nri", "shengxiao",
    "jieqi", "jieqimsg",
    "XIU", "GONG", "SHOU",
)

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
    if str(data.get("code")) != "200":
        raise RuntimeError(f"apihz 返回 {data.get('code')}：{data.get('msg') or data}")
    return {k: v for k, v in data.items() if k in _WANTED}


def format_day_info(data: dict) -> str:
    """把接口返回格式化成给模型看的文本 —— **只输出白名单字段**。"""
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
