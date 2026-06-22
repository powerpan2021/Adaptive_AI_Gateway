"""
router.py — 路由决策引擎 + PostgreSQL 日志记录
根据 Classifier 的结果，选择具体模型，转发到 LiteLLM，并将完整决策写入数据库。
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import asyncpg
import httpx

from classifier import ClassifyResult

logger = logging.getLogger(__name__)


# ── 模型映射表 ────────────────────────────────────────────────────────────────
# key: (route, intent)，找不到时 fallback 到 (route, "_default")
# 模型名称需与 litellm_config.yaml 中的 model_name 完全一致

MODEL_MAP: dict[tuple[str, str], str] = {
    # 本地模型
    ("local", "chat"):      "local/qwen2.5-14b",
    ("local", "qa"):        "local/qwen2.5-14b",
    ("local", "analysis"):  "local/qwen2.5-14b",
    ("local", "writing"):   "local/qwen2.5-14b",
    ("local", "code"):      "local/qwen2.5-14b",    # 隐私代码留本地
    ("local", "reasoning"): "local/qwen2.5-14b",
    ("local", "_default"):  "local/qwen2.5-14b",

    # 云端模型（按意图选最合适的）
    ("cloud", "chat"):      "cloud/deepseek-v3",
    ("cloud", "qa"):        "cloud/deepseek-v3",
    ("cloud", "analysis"):  "cloud/deepseek-v3",
    ("cloud", "writing"):   "cloud/deepseek-v3",
    ("cloud", "code"):      "cloud/deepseek-v3",    # 代码能力最强
    ("cloud", "reasoning"): "cloud/deepseek-r1",    # 推理用 R1
    ("cloud", "_default"):  "cloud/deepseek-v3",
}


# ── 数据库建表 SQL ────────────────────────────────────────────────────────────

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS router_logs (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id      TEXT        NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- 用户输入（截断存储，避免超大字段）
    user_query      TEXT        NOT NULL,
    query_length    INT         NOT NULL,

    -- 分类结果
    complexity      SMALLINT    NOT NULL,
    intent          TEXT        NOT NULL,
    is_private      BOOLEAN     NOT NULL,

    -- 路由决策
    route           TEXT        NOT NULL,   -- "local" 或 "cloud"
    model_selected  TEXT        NOT NULL,
    route_reason    TEXT,

    -- 性能数据（毫秒）
    classify_ms     INT,        -- 分类耗时
    llm_ms          INT,        -- LLM 响应耗时
    total_ms        INT,        -- 全程耗时

    -- 响应状态
    status          TEXT        NOT NULL DEFAULT 'ok',   -- ok / error / timeout
    error_msg       TEXT,

    -- Token 用量（从 LiteLLM 响应中提取，流式时为 NULL）
    prompt_tokens   INT,
    completion_tokens INT,

    -- 调试用
    classifier_raw  TEXT        -- 分类器原始输出
);

CREATE INDEX IF NOT EXISTS idx_router_logs_created_at   ON router_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_router_logs_route        ON router_logs (route);
CREATE INDEX IF NOT EXISTS idx_router_logs_model        ON router_logs (model_selected);
CREATE INDEX IF NOT EXISTS idx_router_logs_intent       ON router_logs (intent);
"""


# ── 路由器主类 ────────────────────────────────────────────────────────────────

class Router:
    def __init__(
        self,
        classifier,
        litellm_base_url: str,
        litellm_api_key: str,
        pg_dsn: str,
        llm_timeout: float = 120.0,
    ):
        """
        classifier:       Classifier 实例
        litellm_base_url: LiteLLM 代理地址，如 http://litellm:4000
        litellm_api_key:  LiteLLM Master Key
        pg_dsn:           PostgreSQL DSN，如 postgresql://user:pass@host:5432/db
        llm_timeout:      等待 LLM 响应的超时秒数
        """
        self.classifier       = classifier
        self.litellm_base_url = litellm_base_url.rstrip("/")
        self.litellm_api_key  = litellm_api_key
        self.pg_dsn           = pg_dsn
        self.llm_timeout      = llm_timeout
        self._pool: asyncpg.Pool | None = None

    # ── 初始化 / 关闭 ─────────────────────────────────────────────────────────

    async def startup(self):
        """在 FastAPI lifespan 中调用，建立 PG 连接池并确保表存在"""
        self._pool = await asyncpg.create_pool(self.pg_dsn, min_size=2, max_size=10)
        async with self._pool.acquire() as conn:
            await conn.execute(CREATE_TABLE_SQL)
        logger.info("Router started. DB pool ready, table ensured.")

    async def shutdown(self):
        if self._pool:
            await self._pool.close()
            logger.info("Router DB pool closed.")

    # ── 核心路由方法（非流式）────────────────────────────────────────────────

    async def route(self, messages: list[dict], request_id: str | None = None) -> dict:
        """
        接收 OpenAI 格式的 messages，返回 OpenAI 格式的响应 dict。
        同时将路由决策写入 PostgreSQL。

        messages 格式：[{"role": "user", "content": "..."}, ...]
        """
        if not request_id:
            request_id = str(uuid.uuid4())

        t_start = time.monotonic()

        # 取最后一条 user 消息作为分类依据
        user_query = _extract_last_user_content(messages)

        # ── 第一步：分类 ──────────────────────────────────────────────────────
        t_classify_start = time.monotonic()
        classify_result: ClassifyResult = await self.classifier.classify(user_query)
        classify_ms = int((time.monotonic() - t_classify_start) * 1000)

        # ── 第二步：选模型 ────────────────────────────────────────────────────
        model = _pick_model(classify_result)
        logger.info(
            "[%s] route=%s model=%s complexity=%d intent=%s private=%s reason=%s",
            request_id, classify_result.route, model,
            classify_result.complexity, classify_result.intent,
            classify_result.is_private, classify_result.reason,
        )

        # ── 第三步：调用 LiteLLM ──────────────────────────────────────────────
        t_llm_start = time.monotonic()
        status = "ok"
        error_msg = None
        llm_response = {}
        prompt_tokens = completion_tokens = None

        try:
            async with httpx.AsyncClient(timeout=self.llm_timeout) as client:
                resp = await client.post(
                    f"{self.litellm_base_url}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.litellm_api_key}"},
                    json={"model": model, "messages": messages},
                )
                resp.raise_for_status()
                llm_response = resp.json()
                usage = llm_response.get("usage", {})
                prompt_tokens     = usage.get("prompt_tokens")
                completion_tokens = usage.get("completion_tokens")

        except httpx.TimeoutException as exc:
            status    = "timeout"
            error_msg = f"LLM timeout after {self.llm_timeout}s"
            logger.error("[%s] LLM timeout: %s", request_id, exc)
            llm_response = _error_response(request_id, "请求超时，请稍后重试")

        except Exception as exc:
            status    = "error"
            error_msg = str(exc)
            logger.error("[%s] LLM error: %s", request_id, exc, exc_info=True)
            llm_response = _error_response(request_id, "服务异常，请稍后重试")

        llm_ms    = int((time.monotonic() - t_llm_start) * 1000)
        total_ms  = int((time.monotonic() - t_start) * 1000)

        # ── 第四步：写日志到 PostgreSQL ───────────────────────────────────────
        asyncio.create_task(
            self._log_to_db(
                request_id=request_id,
                user_query=user_query,
                classify_result=classify_result,
                model=model,
                classify_ms=classify_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
                status=status,
                error_msg=error_msg,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )

        return llm_response

    # ── 数据库写入 ────────────────────────────────────────────────────────────

    async def _log_to_db(
        self, *, request_id, user_query, classify_result: ClassifyResult,
        model, classify_ms, llm_ms, total_ms, status, error_msg,
        prompt_tokens, completion_tokens,
    ):
        """异步写入路由日志，失败只记录 warning，不影响主流程"""
        if not self._pool:
            return
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO router_logs (
                        request_id, user_query, query_length,
                        complexity, intent, is_private,
                        route, model_selected, route_reason,
                        classify_ms, llm_ms, total_ms,
                        status, error_msg,
                        prompt_tokens, completion_tokens,
                        classifier_raw
                    ) VALUES (
                        $1,  $2,  $3,
                        $4,  $5,  $6,
                        $7,  $8,  $9,
                        $10, $11, $12,
                        $13, $14,
                        $15, $16,
                        $17
                    )
                    """,
                    request_id,
                    user_query[:2000],          # 截断超长输入
                    len(user_query),
                    classify_result.complexity,
                    classify_result.intent,
                    classify_result.is_private,
                    classify_result.route,
                    model,
                    classify_result.reason,
                    classify_ms,
                    llm_ms,
                    total_ms,
                    status,
                    error_msg,
                    prompt_tokens,
                    completion_tokens,
                    classify_result.raw_response[:500] if classify_result.raw_response else None,
                )
        except Exception as exc:
            logger.warning("Failed to write router log to DB: %s", exc)

    # ── 查询日志（供管理接口使用）────────────────────────────────────────────

    async def get_logs(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """获取最近的路由日志，用于后台管理接口"""
        if not self._pool:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, request_id, created_at,
                       user_query, complexity, intent, is_private,
                       route, model_selected, route_reason,
                       classify_ms, llm_ms, total_ms,
                       status, error_msg,
                       prompt_tokens, completion_tokens
                FROM router_logs
                ORDER BY created_at DESC
                LIMIT $1 OFFSET $2
                """,
                limit, offset,
            )
        return [dict(r) for r in rows]

    async def get_stats(self) -> dict:
        """统计数据，用于后台仪表盘"""
        if not self._pool:
            return {}
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    COUNT(*)                                            AS total,
                    COUNT(*) FILTER (WHERE route = 'local')            AS local_count,
                    COUNT(*) FILTER (WHERE route = 'cloud')            AS cloud_count,
                    ROUND(AVG(total_ms))                               AS avg_total_ms,
                    ROUND(AVG(classify_ms))                            AS avg_classify_ms,
                    COUNT(*) FILTER (WHERE status != 'ok')             AS error_count,
                    COUNT(*) FILTER (WHERE is_private = true)          AS private_count
                FROM router_logs
                WHERE created_at > NOW() - INTERVAL '24 hours'
                """
            )
        return dict(row)


# ── 内部辅助函数 ──────────────────────────────────────────────────────────────

def _pick_model(result: ClassifyResult) -> str:
    """按 (route, intent) 查 MODEL_MAP，找不到 intent 则用 _default"""
    key = (result.route, result.intent)
    if key in MODEL_MAP:
        return MODEL_MAP[key]
    fallback_key = (result.route, "_default")
    return MODEL_MAP.get(fallback_key, "local/qwen2.5-14b")


def _extract_last_user_content(messages: list[dict]) -> str:
    """从 messages 列表中提取最后一条 user 消息的文本内容"""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            # 处理多模态 content（列表格式）
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if p.get("type") == "text"]
                return " ".join(parts)
    return ""


def _error_response(request_id: str, message: str) -> dict:
    """构造 OpenAI 格式的错误响应，让上层无需特殊处理"""
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "router-error",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": message},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
