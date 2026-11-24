"""保留 DeepSeek 原生会话标题；其余消息、工具与用量处理沿用 SDK。"""

from langchain_deepseek import ChatDeepSeek


def session_title(message) -> str:
    value = (getattr(message, "additional_kwargs", None) or {}).get("session_title")
    return value.strip() if isinstance(value, str) and len(value) <= 80 else ""


class ChatbotDeepSeek(ChatDeepSeek):
    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        result = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if result and choices:
            title = (choices[0].get("delta") or {}).get("title")
            if isinstance(title, str):
                result.message.additional_kwargs["session_title"] = title
        return result

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, data.get("choices") or []):
            title = (choice.get("message") or {}).get("title")
            if isinstance(title, str):
                generation.message.additional_kwargs["session_title"] = title
        return result


def with_session_title(model, enabled: bool, *, has_tools: bool = False):
    """复制客户端配置，不修改共享实例；只用于文本输出的兼容路径。"""
    if not enabled or not isinstance(model, ChatbotDeepSeek) or model.model_name != "deepseek-flash":
        return model
    if has_tools and (model.extra_body or {}).get("thinking", {}).get("type") == "disabled":
        return model
    return model.model_copy(update={"extra_body": {
        **(model.extra_body or {}), "title": {"enabled": True},
    }})
