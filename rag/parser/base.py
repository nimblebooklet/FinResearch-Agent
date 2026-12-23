"""Parser 接口：把任意格式的文件变成 (Document, Block 流)。

为什么返回两样东西：
  - Document 承载「纯文本」，是偏移量的基准，也是检索结果的最终出处；
  - Block 承载「版面」，记录每行的字号与位置，供 chunker 识别标题层级。
    PDF 里没有标题标记，结构必须从版面里推断。

实现方：pdf.py（本阶段）、markdown.py（后续）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from rag.schema import Block, Document

__all__ = ["Parser"]


@runtime_checkable
class Parser(Protocol):
    """所有解析器的统一入口。"""

    def parse(self, path: str | Path) -> tuple[Document, list[Block]]:
        """解析单个文件。

        Returns:
            (doc, blocks)，其中每个 block.start/end 都指向 doc.text 的切片。
        """
        ...
