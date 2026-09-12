"""搜索版 / 记忆版 agent 的分工不许模糊（离线，只读提示词常量，不调模型）。

**为什么值得测**：这两个变体是按 memory_high **二选一**的
（见 `multiagent.researcher_node` / `science_teacher_node` / `celebrity_node`）。
所以搜索版只在"长期记忆**没有**充分覆盖"时被使用 —— 它绝不能出现
"若记忆已覆盖就不要搜索"这种出口。那条出口自相矛盾，而且模型会据此误判
记忆够了而一次都不搜。

实测（2026-09-12 重跑）：`v2-person-03` 的 `memory_hits=0`（记忆没覆盖、有搜索工具），
却一次工具都没调，person 路由的 `required_any` 因此不满足。

**只钉分工不变量**（该说的在不在、不该说的在不在），不钉具体措辞 ——
否则改一次文案就要改一次测试，测试会变成维护负担而不是约束。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.agents import (  # noqa: E402
    SEARCH_VARIANT_FORBIDDEN,
    _CELEB_SEARCH_FLOW, _RESEARCH_SEARCH_NOTE, _TEACH_SEARCH_FLOW,
)

SEARCH_TEXTS = {
    "research": _RESEARCH_SEARCH_NOTE,
    "teach": _TEACH_SEARCH_FLOW,
    "person": _CELEB_SEARCH_FLOW,
}


def test_search_variants_have_no_skip_search_escape():
    """搜索版不许留"记忆已覆盖就别搜"的出口。"""
    for name, text in SEARCH_TEXTS.items():
        for bad in SEARCH_VARIANT_FORBIDDEN:
            assert bad not in text, f"{name} 的搜索版仍含出口「{bad}」"


def test_search_variants_demand_searching():
    """搜索版必须明确要求先搜索，并给出工具名。"""
    for name, text in SEARCH_TEXTS.items():
        assert "search_web" in text, f"{name} 的搜索版没提到 search_web"
        assert "必须" in text, f"{name} 的搜索版没有强制性要求"


def test_search_variants_state_why_memory_is_insufficient():
    """搜索版要说清"本次已判定记忆未充分覆盖" —— 这是它被选中的前提。

    不说的话，模型看到的只是"你有搜索工具"和一段可能不完整的记忆，
    它会自己权衡要不要搜（实测就是这么漏掉的）。
    """
    for name, text in SEARCH_TEXTS.items():
        assert "未充分覆盖" in text, f"{name} 的搜索版没说清记忆不足"


def test_first_query_must_be_the_original_question():
    """首搜必须用用户原句 —— 这条同时也是记忆缓存复用的前提（见 L3 语义缓存）。"""
    for name, text in SEARCH_TEXTS.items():
        assert "原始问题" in text, f"{name} 的搜索版丢了「首次用原句」的要求"


def test_forbidden_list_is_not_empty():
    """守卫用的黑名单本身不能是空的（空列表会让上面第一条测试永远通过）。"""
    assert SEARCH_VARIANT_FORBIDDEN, "黑名单为空，第一条测试形同虚设"
