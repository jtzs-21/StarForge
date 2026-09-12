#!/usr/bin/env python
"""把 hero 的原始素材压成可以直接进仓库的自托管资产。

**为什么要有这个脚本**：原始素材合计约 57 MB（视频 7.4–9.0 MB/个、静帧 5.2 MB/张、
切图 6.6 MB/张），且全部托管在第三方 CloudFront 上。直接引用的话首屏要拉 9 MB 以上，
而且断网/慢网就退化成黑屏；仓库里也没法复现"这些图是怎么来的"。

**产物**（默认写到 web/public/hero/，随构建进 dist/）：
  <planet>.mp4        720p / CRF28 / 无音轨 / +faststart   —— 背景视频
  <planet>-still.webp 宽 1920 / q80                        —— video 的 poster，也是 reduce 下唯一可见的画面
  <planet>-cut.webp   384px / **无损**                      —— 侧位切图
  fonts/*.woff2       latin 子集                            —— Prata / Hanken Grotesk / Poppins

**两个不能改的细节**：

1. 切图必须**无损**。有损 WebP 编码器会丢弃全透明像素下的 RGB，浏览器解码反预乘后
   会在行星边缘留一圈**暗边**；而切图正是叠在视频上的，那圈暗边一眼能看见。

2. 切图只用 384px。不是保守 —— spec 里切图宽 `calc(143 * var(--u))`，而 `--u` 的
   上限被 `min(.72px, …)` 锁死，所以切图在任何视口下都**不超过 103 CSS px**；
   384 已经覆盖到 3.7× DPR。再大纯属浪费。

用法：
    python web/scripts/prepare-hero-assets.py --src <原始素材目录> [--out web/public/hero]
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
from pathlib import Path

PLANETS = ("earth", "venus", "mars")

# 字体：Google Fonts 在国内网络下经常不可达（实测 fonts.googleapis.com 直接 curl 000），
# 所以走 jsDelivr 的 @fontsource 镜像取同一批字体，自托管。
FONTS = (
    ("prata", 400, "prata-400.woff2"),
    ("hanken-grotesk", 400, "hanken-grotesk-400.woff2"),
    ("hanken-grotesk", 500, "hanken-grotesk-500.woff2"),
    ("hanken-grotesk", 600, "hanken-grotesk-600.woff2"),
    ("hanken-grotesk", 700, "hanken-grotesk-700.woff2"),
    ("poppins", 500, "poppins-500.woff2"),
    ("poppins", 600, "poppins-600.woff2"),
)
FONTS_BASE = "https://cdn.jsdelivr.net/npm/@fontsource"

STILL_W = 1920      # 背景静帧宽度；源是 2688，视频只有 1276，1920 已比视频更锐
STILL_Q = 80
CUT_PX = 384
VIDEO_CRF = "28"
VIDEO_PRESET = "slow"


def kb(path: Path) -> str:
    return f"{path.stat().st_size / 1024:,.0f} KB"


def fetch(url: str, dest: Path) -> None:
    """用标准库下载，省得再引一个 HTTP 依赖。"""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "starforge-asset-prep"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dest.write_bytes(r.read())


def pick_resample():
    """Pillow 10 起 LANCZOS 挪进了 Image.Resampling；两种写法都兼容一下。"""
    from PIL import Image
    return getattr(Image, "Resampling", Image).LANCZOS


def do_videos(src: Path, out: Path) -> list[Path]:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    made = []
    for p in PLANETS:
        s, d = src / f"{p}.mp4", out / f"{p}.mp4"
        # -an 必须加：源就是无声的，留着音轨只会白白占体积。
        # +faststart 把 moov 挪到文件头，否则浏览器要下完整个文件才能起播。
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(s),
             "-c:v", "libx264", "-crf", VIDEO_CRF, "-preset", VIDEO_PRESET,
             "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(d)],
            check=True,
        )
        made.append(d)
    return made


def do_stills(src: Path, out: Path) -> list[Path]:
    from PIL import Image
    resample = pick_resample()
    made = []
    for p in PLANETS:
        with Image.open(src / f"{p}-poster.png") as im:
            im = im.convert("RGB")
            if im.width > STILL_W:
                im = im.resize((STILL_W, round(im.height * STILL_W / im.width)), resample)
            d = out / f"{p}-still.webp"
            im.save(d, "WEBP", quality=STILL_Q, method=6)
            made.append(d)
    return made


def do_cuts(src: Path, out: Path) -> list[Path]:
    from PIL import Image
    resample = pick_resample()
    made = []
    for p in PLANETS:
        with Image.open(src / f"{p}-cut.png") as im:
            im = im.convert("RGBA").resize((CUT_PX, CUT_PX), resample)
            d = out / f"{p}-cut.webp"
            # exact=True 让编码器保留透明像素下的 RGB —— 这是不产生暗边的一半原因
            # （另一半是 lossless 本身）。
            im.save(d, "WEBP", lossless=True, quality=100, method=6, exact=True)
            made.append(d)
    return made


def do_fonts(out: Path) -> list[Path]:
    fdir = out / "fonts"
    fdir.mkdir(parents=True, exist_ok=True)
    made = []
    for fam, wght, name in FONTS:
        d = fdir / name
        if d.exists():
            made.append(d)
            continue
        fetch(f"{FONTS_BASE}/{fam}/files/{fam}-latin-{wght}-normal.woff2", d)
        made.append(d)
    return made


def main() -> int:
    ap = argparse.ArgumentParser(description="压缩 hero 素材")
    ap.add_argument("--src", required=True, type=Path, help="原始素材目录")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "public" / "hero")
    args = ap.parse_args()

    src, out = args.src, args.out
    if not src.is_dir():
        print(f"源目录不存在：{src}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    groups = [
        ("视频 720p/CRF28", do_videos(src, out)),
        ("静帧 webp", do_stills(src, out)),
        ("切图 webp(无损)", do_cuts(src, out)),
        ("字体 woff2", do_fonts(out)),
    ]

    total = 0
    for label, paths in groups:
        sub = sum(p.stat().st_size for p in paths)
        total += sub
        print(f"\n── {label} ── 共 {sub / 1024:,.0f} KB")
        for p in paths:
            print(f"   {p.name:28s} {kb(p)}")

    raw = sum(f.stat().st_size for f in src.iterdir() if f.is_file())
    print(f"\n原始 {raw / 1048576:.1f} MB  →  产物 {total / 1048576:.2f} MB"
          f"  （{100 * total / raw:.1f}%）")
    print(f"输出目录：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
