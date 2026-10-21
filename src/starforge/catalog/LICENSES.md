# 内置天体目录的数据来源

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
