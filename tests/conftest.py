"""pytest 根配置：把项目根加入 sys.path，让测试能 import rag.*。

不加 tests/__init__.py：避免 pytest 在 unit/ 与 integration/ 出现同名模块时
导入冲突。路径注入放在这里，一次生效。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
