"""patterns.level_of 的单元测试：不依赖 PDF、不依赖图、不依赖网络。

用例里的正样本全部取自 茅台年报 / 中芯招股书 的真实行。
"""

from __future__ import annotations

from rag.chunker.patterns import level_of, normalize, number_of


def test_level1_section() -> None:
    assert level_of("第一节 释义") == 1
    assert level_of("第一节释义") == 1          # PDF 抽取时空格会丢
    assert level_of("第四节 公司治理") == 1
    assert level_of("第十二章 附则") == 1
    assert level_of("第一部分 释义") == 1
    assert level_of("第三节") == 1              # 标题被拆行，只剩编号


def test_level1_appendix() -> None:
    assert level_of("附录一 补充资料") == 1
    assert level_of("附件") == 1


def test_level2_chinese_number() -> None:
    assert level_of("一、一般释义") == 2
    assert level_of("十、其他重要事项") == 2
    assert level_of("一、") == 2


def test_level3_fullwidth_and_halfwidth_paren() -> None:
    assert level_of("（一）公司基本情况") == 3
    assert level_of("(二) 主要财务指标") == 3
    assert level_of("（二）归属于少数股东的其他综合收益的税后净额") == 3


def test_level4_digit_list() -> None:
    assert level_of("1、货币资金") == 4
    assert level_of("12．重要会计政策") == 4
    assert level_of("1. 公司简介") == 4


def test_level5_digit_in_paren() -> None:
    assert level_of("（1）研发投入") == 5
    assert level_of("(1) 营业收入") == 5


def test_decimal_is_not_heading() -> None:
    # 「1.5 亿元」不是标题；句点后紧跟数字必须排除
    assert level_of("1.5 亿元") is None
    assert level_of("3.10 融资租赁") is None


def test_plain_text_is_not_heading() -> None:
    assert level_of("2024 年年度报告") is None
    assert level_of("贵州茅台酒股份有限公司") is None
    assert level_of("公司坚持以品质为本，持续提升核心竞争力。") is None
    assert level_of("") is None
    assert level_of("   ") is None


def test_normalize_whitespace() -> None:
    assert normalize("\u3000一、一般释义\u3000") == "一、一般释义"
    assert level_of("\u3000一、一般释义") == 2


def test_number_of() -> None:
    assert number_of("一、一般释义") == 1
    assert number_of("十二、其他重要事项") == 12
    assert number_of("二十一、其他") == 21
    assert number_of("（三）小项") == 3
    assert number_of("4、货币资金") == 4
    assert number_of("(2) 子项") == 2
    assert number_of("第四节 公司治理") == 4
    assert number_of("公司坚持以品质为本") is None
    assert number_of("") is None


def test_quarter_is_not_section() -> None:
    # 「第四季度」不是「第四节」
    assert level_of("第四季度经营情况分析") is None
    assert level_of("第三方审计机构") is None
