from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass
class RouteDecision:
    routed_mode: str
    reason: str
    keywords: list[str] = field(default_factory=list)


class QueryRouter:
    """轻量级 Query Planner。

    先用规则实现，优点是稳定、可解释、面试容易讲。
    后续如果要上 LangGraph/ReAct，可以把这个 decision 作为初始路由节点。
    """

    GRAPH_HINTS = ["关系", "影响", "导致", "关联", "链路", "路径", "作用", "约束", "干扰", "SINR", "QoS"]
    HYBRID_HINTS = ["对比", "区别", "相比", "优缺点", "为什么", "如何", "怎么", "方法", "方案", "设计"]
    VECTOR_HINTS = ["是什么", "定义", "解释", "含义", "概念"]

    def route(self, question: str) -> RouteDecision:
        q = question.lower()
        if self._contains_any(q, self.HYBRID_HINTS):
            return RouteDecision("hybrid", "问题包含对比/方法/原因/设计类意图，需要向量+关键词+图谱综合召回", self._extract_keywords(question))
        if self._contains_any(q, [x.lower() for x in self.GRAPH_HINTS]):
            return RouteDecision("graph", "问题包含关系/影响/约束/干扰等意图，优先查图谱证据", self._extract_keywords(question))
        if self._contains_any(q, self.VECTOR_HINTS):
            return RouteDecision("vector", "问题偏术语定义，优先使用向量召回相关文档片段", self._extract_keywords(question))
        return RouteDecision("hybrid", "未命中明确规则，默认使用 hybrid 提高召回稳健性", self._extract_keywords(question))

    @staticmethod
    def _contains_any(text: str, hints: list[str]) -> bool:
        return any(h.lower() in text for h in hints)

    @staticmethod
    def _extract_keywords(question: str) -> list[str]:
        # 通信术语中英文混合，保留英文缩写和长度>=2的中文片段。
        terms = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[\u4e00-\u9fff]{2,}", question)
        stop = {"什么", "怎么", "如何", "为什么", "之间", "关系", "区别", "影响", "作用", "解释", "定义"}
        keywords = []
        for t in terms:
            if t not in stop and t.lower() not in {"and", "or", "the", "with"}:
                keywords.append(t)
        return keywords[:8]
