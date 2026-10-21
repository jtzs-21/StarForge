"""天体名的归一化与别名变体：构建期生成索引、运行期查表共用同一套规则。"""

import re
import unicodedata

_SPACE = re.compile(r"\s+")

# 希腊字母 → 英文拼写 / SIMBAD 三字母缩写（SIMBAD 的 main_id 用 alf 而非 alpha）。
GREEK = {
    "α": ("alpha", "alf"), "β": ("beta", "bet"), "γ": ("gamma", "gam"),
    "δ": ("delta", "del"), "ε": ("epsilon", "eps"), "ζ": ("zeta", "zet"),
    "η": ("eta", "eta"), "θ": ("theta", "the"), "ι": ("iota", "iot"),
    "κ": ("kappa", "kap"), "λ": ("lambda", "lam"), "μ": ("mu", "mu"),
    "ν": ("nu", "nu"), "ξ": ("xi", "xi"), "ο": ("omicron", "omi"),
    "π": ("pi", "pi"), "ρ": ("rho", "rho"), "σ": ("sigma", "sig"),
    "τ": ("tau", "tau"), "υ": ("upsilon", "ups"), "φ": ("phi", "phi"),
    "χ": ("chi", "chi"), "ψ": ("psi", "psi"), "ω": ("omega", "ome"),
}


def normalize(text: str) -> str:
    """统一大小写、全角、空白与重音，返回查表用的键。"""
    s = unicodedata.normalize("NFKC", text.strip())
    s = _SPACE.sub("", s).lower()
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def strip_star_suffix(key: str) -> str:
    """去掉结尾的「星」（天狼星→天狼）；其余原样返回。"""
    return key[:-1] if key.endswith("星") and len(key) > 1 else key


def bayer_variants(bayer: str, constellation: str) -> list[str]:
    """Bayer 记号的多种写法：αori / alphaori / alfori。"""
    if not bayer or not constellation:
        return []
    con = normalize(constellation)
    out = [normalize(bayer + constellation)]
    for greek, forms in GREEK.items():
        if bayer.startswith(greek):
            rest = bayer[len(greek):]
            out += [normalize(f + rest + constellation) for f in forms]
            break
    return [x for x in out if x]


def pinyin_key(raw: str) -> str:
    """带声调拼音 → 无调小写键（Běijíxing → beijixing）。"""
    return normalize(raw)
