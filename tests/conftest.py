"""pytest 全局配置：把 src/ 放进 import 路径。

**为什么集中在这里**：原先 22 个测试文件各自复制了一行
`sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))`，
每行都按"测试文件就躺在 tests/ 下"硬算层级。测试一旦分进子目录，这些层级
就全错 —— 而且是**静默错**：Python 会去别处找 starforge，或者干脆 ImportError，
报错信息还指向不到真正的原因。放在这里只有一处要维护，加多少子目录都不受影响。

conftest.py 由 pytest 在收集测试**之前**加载，所以这个 insert 早于任何测试模块
的 import 生效。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
