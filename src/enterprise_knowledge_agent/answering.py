from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


class AnswerGenerator:
    def __init__(self, model: BaseChatModel | None) -> None:
        self.model = model

    async def answer(
        self, question: str, context: str, conversation_context: str = ""
    ) -> str:
        if self.model is None:
            excerpt = context[:900].strip()
            return (
                "当前运行在无 API Key 的演示模式。根据检索到的企业资料：\n\n"
                f"{excerpt}\n\n请结合上方资料处理；如仍无法解决，可让我创建IT工单。"
            )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是企业内部知识助手。只能依据给定资料回答；资料不足时明确说明。"
                    "回答要简洁、可执行，并使用[资料1]这样的编号标注依据。"
                    "对话历史只能用于理解指代和连续意图，不能作为企业事实依据。"
                    "不得索要或输出密码、验证码、令牌等敏感信息。",
                ),
                (
                    "human",
                    "相关对话历史：\n{conversation_context}\n\n"
                    "问题：{question}\n\n企业资料：\n{context}",
                ),
            ]
        )
        chain = prompt | self.model | StrOutputParser()
        return await chain.ainvoke(
            {
                "question": question,
                "context": context,
                "conversation_context": conversation_context or "无",
            },
            config={
                "run_name": "knowledge_answer_model",
                "tags": ["agent:knowledge", "provider:deepseek", "rag"],
            },
        )
