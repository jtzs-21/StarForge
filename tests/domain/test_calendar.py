"""当日历法信息（全部离线，用抓下来的真实响应做夹具，不联网、不调 LLM）。"""
from datetime import date

import pytest

from starforge.sources.almanac import _PALACE, format_day_info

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
    """宜忌 / 彭祖百忌 / 胎神 / 财神方位 / 九星 都不能进输出。"""
    out = format_day_info(_TODAY)
    for leaked in ("祭祀", "沐浴", "嫁娶", "入宅", "彭祖", "胎神", "财神",
                   "二黑土", "天璇", "蛾眉"):
        assert leaked not in out, f"择日/非白名单字段漏进输出: {leaked!r}\n{out}"

def test_mansion_line_has_no_fortune_verdict():
    """星宿只给宿名与宫/神兽，**不带**吉凶（`XIULUCK`）与歌诀（`XIUSONG`）。"""
    out = format_day_info(_TODAY)
    assert "今日值日星宿：张宿（南方朱雀）。" in out, out
    assert "吉" not in out and "凶" not in out
    assert "造龙轩" not in out

# ── 宿名可信度：为什么取 XIU 而不是 xingxiu ───────────────────────────────

def test_fetch_trims_to_the_whitelist(monkeypatch):
    """**取数时**就裁到白名单 —— 白名单得是边界，不能只是一句注释。"""
    import starforge.sources.almanac as A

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
    """宿名必须与接口给的宫相符 —— 这是判定 `XIU` / `xingxiu` 谁可信的依据。"""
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
    """没配 key 时要回失败哨兵 —— 抛异常会让整个 agent 轨迹失败。"""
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
    """缓存键必须带日期 —— 否则跨过零点会把昨天的农历喂给今天。"""
    seen: list[str] = []
    monkeypatch.setattr(tool, "cache_get", lambda k: (seen.append(k), None)[1])
    monkeypatch.setattr(tool, "cache_set", lambda k, v, ttl=None: seen.append(k))
    monkeypatch.setattr(tool, "fetch_day_info", lambda: dict(_TODAY))

    tool.get_date_info.invoke({})
    assert seen, "既没读缓存也没写缓存"
    assert set(seen) == {f"dayinfo:{date.today():%Y-%m-%d}"}, seen
