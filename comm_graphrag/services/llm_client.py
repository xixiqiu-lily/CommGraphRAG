import json
import re
from typing import Any

from openai import OpenAI

from comm_graphrag.core.config import get_settings


class LLMClient:
    def __init__(self):
        self.settings = get_settings()
        self.enabled = bool(self.settings.openai_api_key)
        self.client = None
        if self.enabled:
            self.client = OpenAI(api_key=self.settings.openai_api_key, base_url=self.settings.openai_base_url)

    def answer(self, question: str, context: str) -> str:
        if not self.enabled or self.client is None:
            return (
                "未配置 OPENAI_API_KEY，因此这里返回检索上下文摘要。\n\n"
                f"问题：{question}\n\n"
                f"检索上下文：\n{context[:2500]}"
            )
        system_prompt = (
            "你是无线通信领域问答助手。请只基于给定上下文回答。"
            "如果上下文不足，要明确说明不足。回答应包含关键术语解释、逻辑关系和可追溯依据。"
        )
        response = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"问题：{question}\n\n上下文：\n{context}"},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

    def extract_triples(self, text: str, max_triples: int = 8) -> list[dict[str, Any]]:
        """LLM-assisted entity-relation triple extraction.

        Returns a list of JSON-like triples:
        {source, source_type, relation, target, target_type, evidence}
        If no API key or parsing fails, returns [].
        """
        if not self.enabled or self.client is None:
            return []
        system_prompt = (
            "你是无线通信知识图谱三元组抽取器。"
            "只从用户给出的文本中抽取事实，不要编造。"
            "实体类型限定为 METRIC、RESOURCE、NETWORK_ENTITY、TECHNOLOGY、ALGORITHM、CHANNEL_MODEL、STANDARD、CONSTRAINT、OBJECTIVE。"
            "关系名使用英文 snake_case，例如 affects、computed_from、allocated_to、interferes_with、part_of、optimized_by、constrained_by。"
            "只输出 JSON 数组，不要输出解释。"
        )
        user_prompt = f"""
请从以下文本抽取最多 {max_triples} 个通信领域知识图谱三元组。
字段：source, source_type, relation, target, target_type, evidence。
evidence 必须是原文中的短证据片段。

文本：
{text[:3200]}
""".strip()
        try:
            response = self.client.chat.completions.create(
                model=self.settings.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            content = response.choices[0].message.content or "[]"
            return self._parse_json_array(content)[:max_triples]
        except Exception:
            return []

    @staticmethod
    def _parse_json_array(content: str) -> list[dict[str, Any]]:
        content = content.strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        match = re.search(r"\[.*\]", content, flags=re.S)
        if match:
            content = match.group(0)
        data = json.loads(content)
        if not isinstance(data, list):
            return []
        return [x for x in data if isinstance(x, dict)]
