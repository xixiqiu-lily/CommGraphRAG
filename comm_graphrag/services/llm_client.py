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
