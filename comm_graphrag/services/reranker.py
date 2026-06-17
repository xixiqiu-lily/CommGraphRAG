from __future__ import annotations

import re
from typing import Any


DOMAIN_TERMS = [
    "干扰",
    "资源",
    "分配",
    "资源分配",
    "目标函数",
    "功率控制",
    "信道",
    "频谱",
    "频谱效率",
    "吞吐量",
    "速率",
    "容量",
    "时延",
    "约束",
    "优化",
    "噪声",
    "信号",
    "sinr",
    "qos",
    "mimo",
    "gcn",
    "gat",
    "ppo",
]

STOPWORDS = {
    "什么",
    "之间",
    "关系",
    "一个",
    "这个",
    "如何",
    "为什么",
    "以及",
    "和",
    "与",
}


def _tokenize(text: str) -> list[str]:
    normalized = (text or "").lower()
    tokens: list[str] = []

    for match in re.finditer(r"[A-Za-z][A-Za-z0-9_\-]{1,}", normalized):
        tokens.append(match.group(0))

    chinese_text = normalized
    for stopword in STOPWORDS:
        chinese_text = chinese_text.replace(stopword, " ")

    for segment in re.findall(r"[\u4e00-\u9fff]+", chinese_text):
        for n in (2, 3):
            if len(segment) >= n:
                tokens.extend(segment[i:i + n] for i in range(len(segment) - n + 1))

    for term in DOMAIN_TERMS:
        if term in normalized:
            tokens.append(term)

    return _dedupe([token for token in tokens if token and token not in STOPWORDS])


class BaseReranker:
    enabled: bool = True

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        raise NotImplementedError


class NoopReranker(BaseReranker):
    enabled = False

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        return hits[:top_k]


class KeywordReranker(BaseReranker):
    def __init__(self, weight: float = 0.5):
        self.weight = _clamp(weight)

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        scored = []
        base_score_norms = _base_score_norms(hits)
        for hit, base_score_norm in zip(hits, base_score_norms):
            item = dict(hit)
            rerank_score = _keyword_overlap(query, item.get("text", ""))
            item["base_score_norm"] = base_score_norm
            item["rerank_score"] = rerank_score
            item["score"] = _blend_score(base_score_norm, rerank_score, self.weight)
            scored.append(item)
        scored.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str, weight: float = 0.5):
        self.model_name = model_name or "BAAI/bge-reranker-base"
        self.weight = _clamp(weight)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not hits:
            return []
        pairs = [(query, h.get("text", "")) for h in hits]
        raw_scores = [float(score) for score in self.model.predict(pairs, show_progress_bar=False)]
        normalized_scores = _minmax(raw_scores)
        scored = []
        base_score_norms = _base_score_norms(hits)
        for hit, rerank_score, base_score_norm in zip(hits, normalized_scores, base_score_norms):
            item = dict(hit)
            item["base_score_norm"] = base_score_norm
            item["rerank_score"] = rerank_score
            item["score"] = _blend_score(base_score_norm, rerank_score, self.weight)
            scored.append(item)
        scored.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return scored[:top_k]


def get_reranker(provider: str, model_name: str = "", weight: float = 0.5) -> BaseReranker:
    normalized_provider = (provider or "none").lower().strip()
    if normalized_provider in {"none", "noop", "off", "disabled"}:
        return NoopReranker()
    if normalized_provider == "keyword":
        return KeywordReranker(weight=weight)
    if normalized_provider in {"cross-encoder", "cross_encoder", "crossencoder"}:
        return CrossEncoderReranker(model_name=model_name, weight=weight)
    raise ValueError(f"Unknown RERANK_PROVIDER={provider}")


def _keyword_overlap(query: str, text: str) -> float:
    q_terms = _tokenize(query)
    if not q_terms:
        return 0.0
    text_terms = set(_tokenize(text))
    hits = sum(1 for term in q_terms if term in text_terms)
    return round(hits / len(q_terms), 4)


def _blend_score(base_score_norm: float, rerank_score: float, weight: float) -> float:
    return round((1.0 - weight) * base_score_norm + weight * rerank_score, 4)


def _base_score_norms(hits: list[dict[str, Any]]) -> list[float]:
    return _minmax([_base_score(hit) for hit in hits])


def _base_score(hit: dict[str, Any]) -> float:
    return float(hit.get("final_score", hit.get("score", 0.0)) or 0.0)


def _dedupe(tokens: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _minmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [1.0 for _ in scores]
    return [round((score - min_score) / (max_score - min_score), 4) for score in scores]
