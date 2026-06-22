"""
classifier.py — 请求分类器
调用本地 Ollama qwen2.5-14b，分析用户输入的复杂度、意图和隐私敏感度，
返回路由决策所需的结构化数据。
"""

import json
import logging
import httpx
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ── 分类结果数据结构 ──────────────────────────────────────────────────────────

@dataclass
class ClassifyResult:
    complexity: int          # 1-10，越高越复杂
    intent: str              # 意图类型
    is_private: bool         # 是否含隐私/敏感信息
    route: str               # "local" 或 "cloud"
    reason: str              # 路由原因（简短说明，20字内）
    raw_response: str        # 原始分类响应，供调试用


# ── 分类提示词 ────────────────────────────────────────────────────────────────

CLASSIFY_SYSTEM_PROMPT = """你是一个请求路由分析器。分析用户输入，输出 JSON，不要输出任何其他内容。

分析维度：
1. complexity（复杂度）：1-10 的整数
   - 1-4：简单（日常问候、简单问答、基础知识查询、简单翻译）
   - 5-7：中等（多步骤分析、代码解释、内容总结）
   - 8-10：复杂（代码生成、深度推理、多轮逻辑、专业报告撰写）

2. intent（意图）：从以下选择一个
   - chat（日常闲聊/问候）
   - qa（问答/知识查询）
   - code（代码生成/调试/解释）
   - analysis（分析/总结/对比）
   - reasoning（推理/规划/决策）
   - writing（创作/报告/文案）

3. is_private（隐私敏感）：true/false
   - true：含姓名+联系方式、身份证/护照号、银行卡/密码、公司内部数据、医疗信息、地址等
   - false：不含上述信息

路由规则（最终输出 route 字段）：
- is_private=true → 强制 "local"（数据不出本地）
- complexity 1-4 → "local"
- complexity 5-10 → "cloud"
- 例外：code 和 reasoning 意图，complexity >= 5 时强制 "cloud"

输出格式（严格 JSON，不要 markdown）：
{"complexity":数字,"intent":"意图","is_private":布尔值,"route":"local或cloud","reason":"路由原因"}"""


# ── 分类器主类 ────────────────────────────────────────────────────────────────

class Classifier:
    def __init__(self, ollama_base_url: str, model: str = "qwen2.5:14b", timeout: float = 15.0):
        """
        ollama_base_url: Ollama 服务地址，容器内用 http://host.docker.internal:11434
                         或经 frp 隧道的 http://172.17.0.1:11434
        model: 用于分类的本地模型，推荐 qwen2.5:14b（轻量快速）
        timeout: 分类超时秒数，超时后降级为默认路由
        """
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def classify(self, user_input: str) -> ClassifyResult:
        """
        分析用户输入，返回路由决策。
        若 Ollama 超时或解析失败，降级返回 complexity=5（云端路由），保证可用性。
        """
        prompt = f"用户输入：{user_input}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.ollama_base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                            {"role": "user",   "content": prompt},
                        ],
                        "stream": False,
                        "options": {"temperature": 0.0},  # 分类任务不需要随机性
                    },
                )
                resp.raise_for_status()
                raw = resp.json()["message"]["content"].strip()
                return self._parse(raw)

        except httpx.TimeoutException:
            logger.warning("Classifier timeout (%.1fs), falling back to cloud route", self.timeout)
            return self._fallback(user_input, reason="分类超时，默认云端")

        except Exception as exc:
            logger.error("Classifier error: %s", exc, exc_info=True)
            return self._fallback(user_input, reason=f"分类异常：{type(exc).__name__}")

    def _parse(self, raw: str) -> ClassifyResult:
        """解析分类器返回的 JSON，容错处理各种格式问题"""
        # 去除可能的 markdown 代码块包裹
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        data = json.loads(cleaned)

        complexity  = int(data.get("complexity", 5))
        intent      = str(data.get("intent", "qa"))
        is_private  = bool(data.get("is_private", False))
        route       = str(data.get("route", "cloud"))
        reason      = str(data.get("reason", ""))

        # 安全校验：隐私信息强制本地，无论分类器怎么说
        if is_private and route != "local":
            route  = "local"
            reason = "含隐私信息，强制本地路由"

        return ClassifyResult(
            complexity=complexity,
            intent=intent,
            is_private=is_private,
            route=route,
            reason=reason,
            raw_response=raw,
        )

    @staticmethod
    def _fallback(user_input: str, reason: str) -> ClassifyResult:
        """分类失败时的降级策略：给云端，保证响应质量"""
        return ClassifyResult(
            complexity=5,
            intent="qa",
            is_private=False,
            route="cloud",
            reason=reason,
            raw_response="",
        )
