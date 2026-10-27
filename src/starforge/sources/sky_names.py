"""天体名的归一化与别名变体：构建期生成索引、运行期查表共用同一套规则。"""

import re
import unicodedata

_SPACE = re.compile(r"\s+")

def normalize(text: str) -> str:
    """统一大小写、全角、空白与重音，返回查表用的键。"""
    s = unicodedata.normalize("NFKC", text.strip())
    s = _SPACE.sub("", s).lower()
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def strip_star_suffix(key: str) -> str:
    """去掉结尾的「星」（天狼星→天狼）；其余原样返回。"""
    return key[:-1] if key.endswith("星") and len(key) > 1 else key
