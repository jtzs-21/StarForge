"""当日历法信息（全部离线，用抓下来的真实响应做夹具，不联网、不调 LLM）。

**这个接口返回约 88 个字段，我们只取其中 13 个。** 其余的宜忌、彭祖百忌、胎神方位、
吉神方位、二十八宿吉凶与歌诀都是择日/命理内容（歌诀里甚至有"家破人亡不可当"）。
StarForge 是天文科普，用户问"今晚能看木星吗"却收到"今日宜祭祀、忌嫁娶"，会直接
毁掉可信度。所以字段用**白名单**取 —— 厂商将来新增命理字段也漏不进来。

本文件钉四件事：**白名单不泄漏**、**宿名与宫相符**（选 `XIU` 弃 `xingxiu` 的依据）、
**缺字段不编造**、**没配 key 时返回失败哨兵而不是抛异常**。
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from starforge.almanac import _PALACE, format_day_info  # noqa: E402

# 2026-09-14 实测响应（字段值原样抄下来，含我们**不要**的那些）
_TODAY = {
    "code": 200, "id": "20260914",
    "ynian": "2026", "yyue": "9", "yri": "14", "xingqi": "一",
    "nnian": "二零二六", "nyue": "八月", "nri": "初四", "shengxiao": "马",
    "jieqi": "白露", "jieqimsg": "白露 第8天 （距下一个节气“秋分”，还有9天）",
    "XIU": "张", "XIUANIMAL": "鹿", "XIULUCK": "吉",
    "XIUSONG": "张星日好造龙轩，年年并见进庄田，百般顺意自安然。",
    "GONG": "南", "SHOU": "朱雀",
    "xingxiu": "房宿（房日兔）",              # 与 GONG 矛盾的那个字段，弃用
    "yi": "祭祀|沐浴|破屋|坏垣|馀事勿取",
    "ji": "嫁娶|入宅|上梁|出行|安葬",
    "PENGZUGAN": "戊不受田田主不祥", "taishen": "房床栖 外正南",
    "DAYPOSITIONCAI": "坎正北", "DAYNINESTAR": "二黑土天璇",
    "YUEXIANG": "蛾眉新",                     # 月相：交由 observe_sky 用 Skyfield 算，不取
}

# 官方文档里的示例响应（2025-10-26），用来做宿/宫的第二个样本
_DOC_SAMPLE = {
    "ynian": "2025", "yyue": "10", "yri": "26", "xingqi": "日",
    "nnian": "二零二五", "nyue": "九月", "nri": "初六",
    "XIU": "虚", "GONG": "北", "SHOU": "玄武",
    "xingxiu": "斗宿(斗木獬)",
}


# ── 白名单：择日字段一个都不能进输出 ───────────────────────────────────────

def test_almanac_fields_never_leak():
    """宜忌 / 彭祖百忌 / 胎神 / 财神方位 / 九星 都不能进输出。

    白名单是这条的**唯一**防线 —— 黑名单挡不住厂商新增的命理字段。
    """
    out = format_day_info(_TODAY)
    for leaked in ("祭祀", "沐浴", "嫁娶", "入宅", "彭祖", "胎神", "财神",
                   "二黑土", "天璇", "蛾眉"):
        assert leaked not in out, f"择日/非白名单字段漏进输出: {leaked!r}\n{out}"


def test_mansion_line_has_no_fortune_verdict():
    """星宿只给宿名与宫/神兽，**不带**吉凶（`XIULUCK`）与歌诀（`XIUSONG`）。

    歌诀句式是"张星**日**好造龙轩…"——"X星日"就是该宿值日那天，讲的是这天宜嫁娶、
    开门放水招财帛。那是择日，不是天文。
    """
    out = format_day_info(_TODAY)
    assert "今日值日星宿：张宿（南方朱雀）。" in out, out
    assert "吉" not in out and "凶" not in out
    assert "造龙轩" not in out


# ── 宿名可信度：为什么取 XIU 而不是 xingxiu ───────────────────────────────

def test_fetch_trims_to_the_whitelist(monkeypatch):
    """**取数时**就裁到白名单 —— 白名单得是边界，不能只是一句注释。

    裁在展示处（`format_day_info`）是不够的：那里只要有人顺手多写一个 `v("XIUSONG")`，
    择日内容就进了提示词，而没有任何东西会拦。裁在取数处之后，那些字段在生产的
    字典里根本不存在。
    """
    import starforge.almanac as A

    class _Resp:
        @staticmethod
        def raise_for_status():
            pass

        @staticmethod
        def json():
            return {"code": 200, **_TODAY, "XIUSONG": "家破人亡不可当"}

    monkeypatch.setattr(A, "httpx", type("H", (), {"get": staticmethod(lambda *a, **k: _Resp())}))
    monkeypatch.setattr(A.settings, "apihz_id", "1")
    monkeypatch.setattr(A.settings, "apihz_key", "1")

    got = A.fetch_day_info()
    leaked = set(got) - set(A._WANTED)
    assert not leaked, f"取数时没裁干净，这些字段流到了下游: {leaked}"
    assert "XIUSONG" not in got


def test_mansion_matches_palace():
    """宿名必须与接口给的宫相符 —— 这是判定 `XIU` / `xingxiu` 谁可信的依据。

    同一份返回里两个字段给的宿互相矛盾。两次样本里 `XIU` 都与 `GONG` 相符，
    `xingxiu` 有一次不符（今天的房宿属东方青龙，却与"南方朱雀"同框）。
    数据一旦漂移，这条会立刻红。
    """
    for sample in (_TODAY, _DOC_SAMPLE):
        assert _PALACE[sample["XIU"]] == sample["GONG"], \
            f"XIU={sample['XIU']} 与 GONG={sample['GONG']} 不符，宿名的可信前提没了"


# ── 格式化 ─────────────────────────────────────────────────────────────────

def test_formats_a_real_response():
    out = format_day_info(_TODAY)
    assert "今天是 2026年09月14日 星期一。" in out, out
    assert "农历二零二六年八月初四，生肖马。" in out, out
    assert "白露" in out and "秋分" in out, out


def test_missing_fields_are_omitted_not_invented():
    """字段缺了就省略那一句，**不用默认值编一个**（宁缺勿造）。"""
    out = format_day_info({"code": 200, "ynian": "2026", "yyue": "9", "yri": "14"})
    assert "2026年09月14日" in out
    assert "农历" not in out and "节气" not in out and "星宿" not in out, out


# ── 工具层：失败要返回哨兵，不能抛也不能编 ─────────────────────────────────

@pytest.fixture
def tool(monkeypatch):
    """把缓存和网络都摘掉，只测工具本身的兜底行为。"""
    from starforge.tools import calendar_tools as T

    monkeypatch.setattr(T, "cache_get", lambda _k: None)
    monkeypatch.setattr(T, "cache_set", lambda *a, **k: None)
    return T


def test_missing_key_returns_failure_sentinel_not_an_exception(tool, monkeypatch):
    """没配 key 时要回失败哨兵 —— 抛异常会让整个 agent 轨迹失败。

    更糟的是"编一个日期"：用户会照着错的日期行事，所以提示词里明写"不要编造"。
    """
    from starforge.config import settings
    from starforge.tools.contract import is_failure

    monkeypatch.setattr(settings, "apihz_id", "")
    monkeypatch.setattr(settings, "apihz_key", "")
    out = tool.get_date_info.invoke({})
    assert is_failure(out), f"没配 key 却没走失败契约: {out!r}"
    assert "APIHZ" in out, f"失败信息没说清缺什么: {out!r}"


def test_api_error_returns_failure_sentinel(tool, monkeypatch):
    """接口报错（限流/故障）同样走失败契约，不把原始 JSON 混进回答。"""
    from starforge.tools.contract import is_failure

    monkeypatch.setattr(tool, "fetch_day_info",
                        lambda: (_ for _ in ()).throw(RuntimeError("apihz 返回 400：调用频次过快")))
    out = tool.get_date_info.invoke({})
    assert is_failure(out), out


def test_cache_key_carries_the_date(tool, monkeypatch):
    """缓存键必须带日期 —— 否则跨过零点会把昨天的农历喂给今天。

    Redis 没有"到今天 24 点失效"这种 TTL，所以靠 key 里的日期来切。
    """
    seen: list[str] = []
    monkeypatch.setattr(tool, "cache_get", lambda k: (seen.append(k), None)[1])
    monkeypatch.setattr(tool, "cache_set", lambda k, v, ttl=None: seen.append(k))
    monkeypatch.setattr(tool, "fetch_day_info", lambda: dict(_TODAY))

    tool.get_date_info.invoke({})
    assert seen, "既没读缓存也没写缓存"
    assert set(seen) == {f"dayinfo:{date.today():%Y-%m-%d}"}, seen
