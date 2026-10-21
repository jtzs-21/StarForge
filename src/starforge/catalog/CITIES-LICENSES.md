# 内置城市表

`cities.json` 由 `scripts/build_city_catalog.py` 从 GeoNames 城市库生成（CC-BY 4.0）。

- 只保留国名、坐标、人口、时区，不存任何行政区划层级数据。
- 键是城市英文名的归一化形式；用户输入的中文名由 pypinyin 转拼音后查表。
- 同名城市取人口最多的一个（GeoNames 里同名小地名很多，取错会给出错误观测时间）。
