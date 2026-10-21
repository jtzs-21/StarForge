"""构建内置天体目录：Hipparcos 坐标 + 多方名字源 → stars.jsonl / dso.jsonl。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from starforge.sources.sky_names import bayer_variants, normalize, pinyin_key  # noqa: E402

DEFAULT_CACHE = ROOT / "data" / "catalog-src"
DEFAULT_OUT = ROOT / "src" / "starforge" / "catalog"

SOURCES = {
    "hip_main.dat": "https://cdsarc.cds.unistra.fr/ftp/cats/I/239/hip_main.dat",
    "starnames.json": "https://cdn.jsdelivr.net/gh/ofrohn/d3-celestial@master/data/starnames.json",
    "starnames.cn.csv": "https://cdn.jsdelivr.net/gh/dieghernan/celestial_data@main/data/starnames.cn.csv",
    "dsonames.json": "https://cdn.jsdelivr.net/gh/ofrohn/d3-celestial@master/data/dsonames.json",
    "messier.json": "https://cdn.jsdelivr.net/gh/ofrohn/d3-celestial@master/data/messier.json",
}

# hip_main.dat 按 | 分隔，这几列是唯一用到的（对齐 Skyfield 的列名表）。
COL_HIP, COL_VMAG, COL_RA, COL_DEC, COL_PLX, COL_PMRA, COL_PMDE, COL_HD = 1, 5, 8, 9, 11, 12, 13, 71
N_COLS = 78
MAG_LIMIT = 6.5

LICENSES = """# 内置天体目录的数据来源

本目录下的 `stars.jsonl` 与 `dso.jsonl` 由 `scripts/build_sky_catalog.py` 生成，不含手写数据。

| 文件 | 来源 | 许可 |
|---|---|---|
| 恒星坐标 / 自行 / 视差 / V 星等 | Hipparcos 主表（ESA, CDS I/239） | ESA 公开数据，需署名 |
| 恒星专名与多语言名 | d3-celestial `starnames.json`（Olaf Frohn） | BSD 3-Clause |
| 中国传统星官名 | celestial_data `starnames.cn.csv`（源自 Stellarium skycultures） | 见上游仓库 |
| 深空天体名 | d3-celestial `dsonames.json`（Olaf Frohn） | BSD 3-Clause |
| 深空天体坐标 | d3-celestial `messier.json`（源自 Saguaro Astronomy Club DB） | BSD 3-Clause |

运行时另有一条可选的在线兜底：SIMBAD TAP（CDS），其数据为 ODbL。**本目录不打包任何 SIMBAD 数据**，
只在其不可达时降级返回候选，不写入产品数据。

恒星坐标历元为 J1991.25（Hipparcos），按 J2000 处理，对输出取整到 1° 的观测建议无影响。
"""


def fetch(cache: Path, name: str, refresh: bool) -> Path:
    """确保缓存里有这个源文件，缺了才下载。"""
    path = cache / name
    if path.exists() and not refresh:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    url = SOURCES[name]
    tmp = path.with_suffix(path.suffix + ".part")
    with httpx.stream("GET", url, timeout=300, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(1 << 16):
                fh.write(chunk)
    tmp.replace(path)
    print(f"  下载 {name}  {path.stat().st_size / 1024 / 1024:.1f} MB")
    return path


def read_hipparcos(path: Path) -> dict[int, dict]:
    """hip_main.dat → {HIP: 坐标字段}。"""
    out: dict[int, dict] = {}
    with path.open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) != N_COLS:
                continue
            try:
                hip = int(parts[COL_HIP])
                ra = float(parts[COL_RA])
                dec = float(parts[COL_DEC])
            except ValueError:
                continue
            out[hip] = {
                "ra": ra,
                "dec": dec,
                "pmra": _num(parts[COL_PMRA]),
                "pmdec": _num(parts[COL_PMDE]),
                "plx": _num(parts[COL_PLX]),
                "vmag": _num(parts[COL_VMAG]),
                "hd": _int(parts[COL_HD]),
            }
    return out


def _num(raw: str) -> float | None:
    try:
        return round(float(raw), 2)
    except ValueError:
        return None


def _int(raw: str) -> int | None:
    try:
        return int(float(raw))
    except ValueError:
        return None


def read_proper_names(path: Path) -> tuple[dict[int, dict], list[str]]:
    """starnames.json → ({HIP: 专名/Bayer/星座}, 多语言键名)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, dict] = {}
    lang_keys: set[str] = set()
    for entry in data.values():
        raw = (entry.get("hip") or "").replace("\u200e", "").strip()
        if not raw.upper().startswith("HIP"):
            continue
        try:
            hip = int(raw[3:].strip())
        except ValueError:
            continue
        lang_keys.update(k for k in entry if len(k) == 2)
        if entry.get("name"):
            out[hip] = {
                "iau": entry["name"],
                "bayer": (entry.get("bayer") or "").strip(),
                "flam": (entry.get("flam") or "").strip(),
                "con": (entry.get("c") or "").strip(),
                "zh": (entry.get("zh") or "").strip() or None,
            }
    return out, sorted(lang_keys)


def read_chinese_names(path: Path) -> dict[int, dict]:
    """starnames.cn.csv → {HIP: 星官名/拼音}。"""
    out: dict[int, dict] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                hip = int(row["id"])
            except (KeyError, ValueError):
                continue
            name = (row.get("name") or "").strip()
            pin = pinyin_key(row.get("pinyin") or "")
            if name:
                out.setdefault(hip, {})["zh_gan"] = name
                if pin:
                    out[hip]["pinyin"] = pin
    return out


def star_aliases(star: dict) -> list[str]:
    """一颗星的全部可命中写法。"""
    keys: list[str] = []
    if star.get("iau"):
        keys.append(normalize(star["iau"]))
    if star.get("zh"):
        keys.append(normalize(star["zh"]))
    if star.get("zh_gan"):
        keys.append(normalize(star["zh_gan"]))
    if star.get("pinyin"):
        keys.append(star["pinyin"])
    keys += bayer_variants(star.get("bayer", ""), star.get("con", ""))
    if star.get("flam") and star.get("con"):
        keys.append(normalize(star["flam"] + star["con"]))
    keys.append(f"hip{star['hip']}")
    if star.get("hd"):
        keys.append(f"hd{star['hd']}")
    return [k for k in dict.fromkeys(keys) if k]


def build_stars(cache: Path, refresh: bool) -> list[dict]:
    """合并三个源，按「肉眼可见 或 有名字」筛选出恒星记录。"""
    hip = read_hipparcos(fetch(cache, "hip_main.dat", refresh))
    proper, langs = read_proper_names(fetch(cache, "starnames.json", refresh))
    chinese = read_chinese_names(fetch(cache, "starnames.cn.csv", refresh))
    print(f"  Hipparcos {len(hip)} 行 · 专名 {len(proper)} 条 · 星官名 {len(chinese)} 条"
          f" · 多语言键 {','.join(langs)}")

    rows: list[dict] = []
    for hip_id, pos in hip.items():
        p = proper.get(hip_id, {})
        c = chinese.get(hip_id, {})
        iau = p.get("iau")
        zh = p.get("zh") or c.get("zh_gan")
        vmag = pos["vmag"]
        if not (iau or zh or (vmag is not None and vmag <= MAG_LIMIT)):
            continue
        star = {
            "hip": hip_id,
            "iau": iau,
            "zh": zh,
            "zh_gan": c.get("zh_gan"),
            "pinyin": c.get("pinyin"),
            "bayer": p.get("bayer"),
            "flam": p.get("flam"),
            "con": p.get("con"),
            **pos,
        }
        star["aliases"] = star_aliases(star)
        star.pop("zh_gan")
        rows.append(star)
    rows.sort(key=lambda s: s["hip"])
    return rows


def build_dso(cache: Path, refresh: bool) -> list[dict]:
    """Messier 110 → 深空天体记录（中文名按 NGC 编号 join）。"""
    messier = json.loads(fetch(cache, "messier.json", refresh).read_text(encoding="utf-8"))
    names = json.loads(fetch(cache, "dsonames.json", refresh).read_text(encoding="utf-8"))
    rows: list[dict] = []
    for feat in messier["features"]:
        prop = feat["properties"]
        fid = str(feat["id"])
        desig = (prop.get("desig") or "").strip()
        alt = (prop.get("alt") or "").strip()
        entry = names.get(desig) or names.get(f"M {fid[1:]}") or {}
        zh = entry.get("zh") or None
        ra, dec = feat["geometry"]["coordinates"][:2]
        ra = float(ra) % 360.0  # GeoJSON 经度在 [-180,180]，赤经必须归到 [0,360)
        aliases = [normalize(fid), normalize(fid.replace(" ", ""))]
        if desig:
            aliases.append(normalize(desig))
        if alt:
            aliases.append(normalize(alt))
        if zh:
            aliases.append(normalize(zh))
        rows.append({
            "id": fid,
            "desig": desig or None,
            "alt": alt or None,
            "zh": zh,
            "type": prop.get("type"),
            "vmag": prop.get("mag"),
            "dim": prop.get("dim"),
            "ra": round(ra, 5),
            "dec": round(float(dec), 5),
            "aliases": [a for a in dict.fromkeys(aliases) if a],
        })
    rows.sort(key=lambda d: int(d["id"][1:]))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> tuple[int, int]:
    """写 JSONL，返回 (条数, 字节数)。"""
    text = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return len(rows), len(raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--refresh", action="store_true", help="忽略缓存重新下载源文件")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print("构建恒星目录…")
    stars = build_stars(args.cache, args.refresh)
    print("构建深空天体目录…")
    dsos = build_dso(args.cache, args.refresh)

    n_star, b_star = write_jsonl(args.out / "stars.jsonl", stars)
    n_dso, b_dso = write_jsonl(args.out / "dso.jsonl", dsos)
    (args.out / "LICENSES.md").write_text(LICENSES, encoding="utf-8")

    named = sum(1 for s in stars if s["zh"])
    print(f"\nstars.jsonl {n_star} 条 · {b_star / 1024:.0f} KB（gzip 见同名 .gz）· 其中有中文名 {named}")
    print(f"dso.jsonl   {n_dso} 条 · {b_dso / 1024:.0f} KB")
    print(f"输出目录：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
