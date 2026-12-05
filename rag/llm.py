"""LLM 客户端：OpenAI 兼容接口
通过环境变量配置，可对接任何 OpenAI 兼容的服务：
  - 智谱 glm: LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4  LLM_MODEL=glm-4-flash
  - 本地 Ollama: OLLAMA_BASE_URL=http://localhost:11434/v1  OLLAMA_MODEL=qwen3:8b
LLM_* 保持向后兼容并优先于 OLLAMA_*。
"""
import ipaddress
import os
import platform
import subprocess

from openai import OpenAI

SYSTEM_PROMPT = """你是一个基于知识库的问答助手。请只根据下面提供的参考资料回答问题：
- 如果资料中没有答案，就直说"资料中没有相关信息"，不要编造。
- 回答末尾标注引用了哪个来源文件。"""


def _default_ollama_base_url() -> str:
    """在 WSL2 NAT 中动态取 Windows 网关，其他环境仍使用 localhost。"""
    if "microsoft" not in platform.release().lower():
        return "http://localhost:11434/v1"
    try:
        route = subprocess.run(
            ["ip", "-4", "route", "show", "default"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.split()
        gateway = route[route.index("via") + 1]
        ipaddress.ip_address(gateway)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return "http://localhost:11434/v1"
    return f"http://{gateway}:11434/v1"


class LLMClient:
    def __init__(self):
        api_key = (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("OLLAMA_API_KEY")
            or "ollama"
        )
        base_url = (
            os.environ.get("LLM_BASE_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or _default_ollama_base_url()
        )
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model = os.environ.get("LLM_MODEL") or os.environ.get("OLLAMA_MODEL") or "qwen3:8b"

    def answer(self, question: str, contexts: list[str]) -> str:
        context_block = "\n\n---\n\n".join(contexts) if contexts else "（未检索到相关资料）"
        user_msg = f"参考资料：\n{context_block}\n\n问题：{question}"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content
