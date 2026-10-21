"""构建内置城市表：GeoNames 城市库 → cities.json（拼音键，离线查表用）。"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "src" / "starforge" / "catalog" / "cities.json"

# 中文名 → GeoNames 键；拼音对不上的（异名、多音字）在这里显式给出。
CITY_ZH = """北京 上海 天津 重庆 广州 深圳 成都 杭州 南京 武汉 西安 苏州 郑州 长沙 东莞
沈阳 青岛 合肥 佛山 宁波 昆明 无锡 福州 厦门 哈尔滨 长春 南昌 济南 大连 贵阳 南宁
温州 石家庄 泉州 太原 金华 珠海 惠州 常州 嘉兴 南通 中山 保定 兰州 台州 徐州 海口
乌鲁木齐 绍兴 烟台 廊坊 汕头 潍坊 咸阳 盐城 扬州 济宁 湖州 赣州 镇江 芜湖 宜昌
连云港 泰州 淮安 江门 漳州 柳州 桂林 三亚 洛阳 唐山 淄博 邯郸 包头 鞍山 抚顺
吉林 大庆 西宁 银川 呼和浩特 拉萨 六盘水 遵义 绵阳 德阳 乐山 泸州 南充 宜宾
襄阳 荆州 株洲 湘潭 衡阳 岳阳 常德 九江 上饶 新余 莆田 宁德 龙岩 揭阳 茂名 湛江
韶关 清远 肇庆 梅州 河源 阳江 云浮 汕尾 潮州 舟山 衢州 丽水 宿迁 泰安 临沂 德州
聊城 滨州 菏泽 许昌 新乡 焦作 安阳 南阳 商丘 信阳 周口 驻马店 平顶山 开封 漯河
三门峡 香港 澳门 台北 高雄 台中 台南 新竹""".split()

CITY_EXONYMS = {
    "乌鲁木齐": "urumqi", "拉萨": "lhasa", "呼和浩特": "hohhot", "香港": "hongkong",
    "澳门": "macau", "台北": "taipei", "高雄": "kaohsiung", "台中": "taichung",
    "哈尔滨": "harbin", "齐齐哈尔": "qiqihar", "喀什": "kashgar", "日喀则": "shigatse",
    "台南": "tainan", "新竹": "hsinchu",
}

# 外国城市：中文名 → GeoNames 键（这些不是拼音，必须显式列出）。
WORLD_ZH = {
    "东京": "tokyo", "大阪": "osaka", "京都": "kyoto", "首尔": "seoul", "釜山": "busan",
    "新加坡": "singapore", "曼谷": "bangkok", "吉隆坡": "kualalumpur", "雅加达": "jakarta",
    "马尼拉": "manila", "河内": "hanoi", "胡志明市": "hochiminhcity", "新德里": "newdelhi",
    "孟买": "mumbai", "迪拜": "dubai", "悉尼": "sydney", "墨尔本": "melbourne",
    "奥克兰": "auckland", "伦敦": "london", "巴黎": "paris", "柏林": "berlin",
    "罗马": "rome", "马德里": "madrid", "阿姆斯特丹": "amsterdam", "苏黎世": "zurich",
    "维也纳": "vienna", "莫斯科": "moscow", "纽约": "newyorkcity", "洛杉矶": "losangeles",
    "旧金山": "sanfrancisco", "西雅图": "seattle", "芝加哥": "chicago", "波士顿": "boston",
    "华盛顿": "washington", "多伦多": "toronto", "温哥华": "vancouver", "圣保罗": "saopaulo",
    "开普敦": "capetown", "开罗": "cairo", "内罗毕": "nairobi", "卡萨布兰卡": "casablanca",
}

MIN_POP_CN = 50_000
MIN_POP_WORLD = 500_000
MIN_POP_LOCAL = 200_000
_KEY = re.compile(r"[^a-z0-9]")

LICENSES = """# 内置城市表

`cities.json` 由 `scripts/build_city_catalog.py` 从 GeoNames 城市库生成（CC-BY 4.0）。

- 只保留国名、坐标、人口、时区，不存任何行政区划层级数据。
- 键是城市英文名的归一化形式；用户输入的中文名由 pypinyin 转拼音后查表。
- 同名城市取人口最多的一个（GeoNames 里同名小地名很多，取错会给出错误观测时间）。
"""


def key_of(name: str) -> str:
    """城市名归一化成查表键：小写、去重音、去符号。"""
    import unicodedata

    plain = "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c))
    return _KEY.sub("", plain.lower())


def build_chinese_index(cities: dict[str, dict], out: Path) -> dict[str, str]:
    """中文名 → 查表键：拼音命中的自动生成，异名走显式表，落空的不收录。"""
    from pypinyin import lazy_pinyin

    index: dict[str, str] = {}
    missing: list[str] = []
    for name in CITY_ZH:
        aliases = [CITY_EXONYMS.get(name), key_of("".join(lazy_pinyin(name)))]
        for key in filter(None, aliases):
            if key in cities:
                index[name] = key
                break
        else:
            missing.append(name)
    for name, key in WORLD_ZH.items():
        if key in cities:
            index[name] = key
        else:
            missing.append(f"{name}({key})")
    out.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    if missing:
        print("  ⚠ 未解析：", "、".join(missing))
    return index


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    try:
        import geonamescache
    except ImportError:
        print("需要 geonamescache（仅构建期）：uv run --with geonamescache python scripts/build_city_catalog.py")
        return 1

    cities = geonamescache.GeonamesCache().get_cities()
    must_keep = set(WORLD_ZH.values()) | set(CITY_EXONYMS.values())

    by_key: dict[str, dict] = {}
    for city in cities.values():
        key = key_of(city["name"])
        if not key:
            continue
        pop = city.get("population") or 0
        current = by_key.get(key)
        if current is None or pop > current["pop"]:
            by_key[key] = {
                "name": city["name"],
                "country": city["countrycode"],
                "lat": round(city["latitude"], 4),
                "lon": round(city["longitude"], 4),
                "tz": "Asia/Shanghai" if city["countrycode"] == "CN"
                      else (city.get("timezone") or "UTC"),
                "pop": pop,
            }

    for key, record in list(by_key.items()):
        short = key.replace("city", "") if key.endswith("city") and len(key) > 6 else ""
        if short and short not in by_key:
            by_key[short] = record

    picked = {
        key: record for key, record in by_key.items()
        if record["pop"] >= (MIN_POP_CN if record["country"] == "CN" else MIN_POP_WORLD)
        or key in must_keep
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"cities": picked}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    (args.out.parent / "CITIES-LICENSES.md").write_text(LICENSES, encoding="utf-8")

    zh = build_chinese_index(picked, args.out.parent / "cities_zh.json")
    print(f"cities_zh.json {len(zh)} 条")
    cn = sum(1 for c in picked.values() if c["country"] == "CN")
    print(f"cities.json {len(picked)} 条（中国 {cn} 条）· {args.out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
