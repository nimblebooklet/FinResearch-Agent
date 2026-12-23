"""工具声明与运行时参数校验共享同一份 schema。"""

from pydantic import BaseModel, ConfigDict, Field


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Search(Empty):
    hint: str = Field(default="", max_length=80, description="首次留空，补检时填关键词")


class Evidence(Empty):
    evidence_id: str = Field(pattern=r"^E[1-9][0-9]{0,3}$")


TOOLS = {
    "list_documents": (Empty, "查看当前范围内的文档目录"),
    "search_documents": (Search, "按用户原问题检索财报，补检将替换当前证据集"),
    "get_evidence": (Evidence, "展开当前检索结果中指定编号的原文"),
    "calculate_financial": (Empty, "按原问题从当前证据提取操作数并计算，完成后结束"),
    "search_memory": (Empty, "读取当前用户相关的研究背景，不能作为财务证据"),
}


def schemas(names: list[str]) -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": name, "description": TOOLS[name][1],
            "parameters": TOOLS[name][0].model_json_schema(),
        }} for name in names
    ]
