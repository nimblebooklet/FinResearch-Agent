"""tables.py（表格 → markdown）的单元测试。"""

from __future__ import annotations

from rag.parser.tables import TableRegion, to_markdown


def test_to_markdown_basic() -> None:
    md = to_markdown([["科目", "2024年"], ["营业收入", "170,899"]])
    lines = md.splitlines()
    assert lines[0] == "| 科目 | 2024年 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 营业收入 | 170,899 |"


def test_to_markdown_escapes_pipe() -> None:
    md = to_markdown([["a|b", "c"], ["1", "2"]])
    assert "a\\|b" in md


def test_to_markdown_collapses_newlines() -> None:
    md = to_markdown([["本期比\n上年同", "x"], ["1", "2"]])
    # 换行先变空格，再按「中文间空格折叠」去掉 —— 还原成原文「本期比上年同」
    assert md.splitlines()[0] == "| 本期比上年同 | x |"


def test_to_markdown_single_row_returns_empty() -> None:
    assert to_markdown([["只有一行"]]) == ""
    assert to_markdown([]) == ""


def test_to_markdown_pads_ragged_rows() -> None:
    md = to_markdown([["a", "b", "c"], ["1"]])
    assert md.splitlines()[2] == "| 1 |  |  |"


def test_to_markdown_drops_empty_rows() -> None:
    md = to_markdown([["a", "b"], ["", ""], ["1", "2"]])
    assert len(md.splitlines()) == 3


def test_drops_all_empty_columns() -> None:
    rows = [
        ["项目", "", "2019年度", "2018年度"],
        ["硅片", "", "204,207.22", "172,804.94"],
    ]
    md = to_markdown(rows)
    assert md.splitlines()[0] == "| 项目 | 2019年度 | 2018年度 |"
    assert md.splitlines()[2] == "| 硅片 | 204,207.22 | 172,804.94 |"


def test_collapses_spaces_between_cjk() -> None:
    md = to_markdown([["名称", "值"], ["成 都 开 发", "10"], ["B J C a y m a n", "20"]])
    assert "成都开发" in md
    # 非中文之间的空格不动
    assert "B J C a y m a n" in md


def test_numbers_keep_their_spaces() -> None:
    md = to_markdown([["科目", "值"], ["合计", "1 234"]])
    assert "1 234" in md


def test_region_contains() -> None:
    region = TableRegion(page=1, x0=100.0, top=100.0, x1=500.0, bottom=300.0, markdown="x")
    assert region.contains(200.0, 300.0)
    assert not region.contains(50.0, 300.0)    # 表格上方
    assert not region.contains(400.0, 300.0)   # 表格下方
    assert not region.contains(200.0, 50.0)    # 左侧
    assert not region.contains(200.0, 600.0)   # 右侧
