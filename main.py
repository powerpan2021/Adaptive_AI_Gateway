"""
main.py — FastAPI 智能路由层入口
兼容 OpenAI /v1/chat/completions 接口格式，支持流式和非流式。
"""

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from classifier import Classifier
from router import Router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("gateway")

OLLAMA_BASE_URL  = os.environ.get("OLLAMA_BASE_URL",  "http://host.docker.internal:11434")
CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "qwen2.5:14b")
LITELLM_BASE_URL = os.environ.get("LITELLM_BASE_URL", "http://litellm:4000")
LITELLM_API_KEY  = os.environ.get("LITELLM_API_KEY",  "sk-admin-gateway-2024")
POSTGRES_DSN     = os.environ.get("POSTGRES_DSN",     "postgresql://postgres:postgres@postgres:5432/postgres")
ADMIN_TOKEN      = os.environ.get("ADMIN_TOKEN",      "admin-secret-change-me")
ROUTER_PORT      = int(os.environ.get("ROUTER_PORT",  "5000"))
CLASSIFY_TIMEOUT = float(os.environ.get("CLASSIFY_TIMEOUT", "15"))
LLM_TIMEOUT      = float(os.environ.get("LLM_TIMEOUT",      "120"))

classifier: Classifier | None = None
router: Router | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier, router
    classifier = Classifier(
        ollama_base_url=OLLAMA_BASE_URL,
        model=CLASSIFIER_MODEL,
        timeout=CLASSIFY_TIMEOUT,
    )
    router = Router(
        classifier=classifier,
        litellm_base_url=LITELLM_BASE_URL,
        litellm_api_key=LITELLM_API_KEY,
        pg_dsn=POSTGRES_DSN,
        llm_timeout=LLM_TIMEOUT,
    )
    await router.startup()
    logger.info("Adaptive AI Gateway started | Ollama=%s | LiteLLM=%s", OLLAMA_BASE_URL, LITELLM_BASE_URL)
    yield
    await router.shutdown()
    logger.info("Adaptive AI Gateway stopped.")


app = FastAPI(
    title="Adaptive AI Gateway",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: Any

class ChatRequest(BaseModel):
    model: str = Field(default="auto")
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


async def require_admin(request: Request):
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or auth[7:] != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Adaptive AI Gateway", "version": "1.0.0"}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "auto",
            "object": "model",
            "created": 1700000000,
            "owned_by": "adaptive-gateway",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    if router is None:
        raise HTTPException(status_code=503, detail="Router not initialized")

    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    messages   = [m.model_dump() for m in req.messages]

    # ── 第一步：分类，决定用哪个模型 ──────────────────────────────────────────
    from classifier import ClassifyResult
    from router import _pick_model, _extract_last_user_content

    user_query = _extract_last_user_content(messages)
    t0 = time.monotonic()
    classify_result: ClassifyResult = await classifier.classify(user_query)
    classify_ms = int((time.monotonic() - t0) * 1000)

    # model override：客户端指定了具体模型则跳过路由
    if req.model and req.model != "auto":
        model = req.model
        logger.info("[%s] Model override: %s", request_id, model)
    else:
        model = _pick_model(classify_result)
        logger.info("[%s] route=%s model=%s complexity=%d intent=%s",
                    request_id, classify_result.route, model,
                    classify_result.complexity, classify_result.intent)

    payload = {"model": model, "messages": messages}
    if req.temperature is not None:
        payload["temperature"] = req.temperature
    if req.max_tokens is not None:
        payload["max_tokens"] = req.max_tokens

    headers = {"Authorization": f"Bearer {LITELLM_API_KEY}"}

    # ── 流式模式：透传 SSE 流给客户端，同时异步记日志 ────────────────────────
    if req.stream:
        payload["stream"] = True

        async def stream_generator() -> AsyncIterator[bytes]:
            t_llm = time.monotonic()
            status = "ok"
            try:
                async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
                    async with client.stream(
                        "POST",
                        f"{LITELLM_BASE_URL}/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
            except Exception as exc:
                status = "error"
                logger.error("[%s] Stream error: %s", request_id, exc)
                yield b"data: [DONE]\n\n"
            finally:
                llm_ms   = int((time.monotonic() - t_llm) * 1000)
                total_ms = int((time.monotonic() - t0) * 1000)
                asyncio.create_task(router._log_to_db(
                    request_id=request_id,
                    user_query=user_query,
                    classify_result=classify_result,
                    model=model,
                    classify_ms=classify_ms,
                    llm_ms=llm_ms,
                    total_ms=total_ms,
                    status=status,
                    error_msg=None,
                    prompt_tokens=None,
                    completion_tokens=None,
                ))

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    # ── 非流式模式 ────────────────────────────────────────────────────────────
    payload["stream"] = False
    t_llm = time.monotonic()
    status = "ok"
    error_msg = None
    llm_response = {}
    prompt_tokens = completion_tokens = None

    try:
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
            resp = await client.post(
                f"{LITELLM_BASE_URL}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            llm_response = resp.json()
            usage = llm_response.get("usage", {})
            prompt_tokens     = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
    except Exception as exc:
        status    = "error"
        error_msg = str(exc)
        logger.error("[%s] LLM error: %s", request_id, exc)
        llm_response = {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "auto",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "服务异常，请稍后重试。"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    llm_ms   = int((time.monotonic() - t_llm) * 1000)
    total_ms = int((time.monotonic() - t0) * 1000)

    asyncio.create_task(router._log_to_db(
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
    ))

    if "model" in llm_response:
        llm_response["model"] = "auto"

    return JSONResponse(content=llm_response)


@app.get("/admin/stats", dependencies=[Depends(require_admin)])
async def admin_stats():
    return await router.get_stats()


@app.get("/admin/logs", dependencies=[Depends(require_admin)])
async def admin_logs(limit: int = 50, offset: int = 0):
    if limit > 200:
        limit = 200
    logs = await router.get_logs(limit=limit, offset=offset)
    serialized = []
    for log in logs:
        entry = {}
        for k, v in log.items():
            if hasattr(v, "isoformat"):
                entry[k] = v.isoformat()
            elif isinstance(v, uuid.UUID):
                entry[k] = str(v)
            else:
                entry[k] = v
        serialized.append(entry)
    return {"total": len(serialized), "logs": serialized}


@app.get("/admin/logs/{request_id}", dependencies=[Depends(require_admin)])
async def admin_log_detail(request_id: str):
    if not router._pool:
        raise HTTPException(status_code=503, detail="DB not ready")
    async with router._pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM router_logs WHERE request_id = $1", request_id)
    if not row:
        raise HTTPException(status_code=404, detail="Log not found")
    entry = {}
    for k, v in dict(row).items():
        if hasattr(v, "isoformat"):
            entry[k] = v.isoformat()
        elif isinstance(v, uuid.UUID):
            entry[k] = str(v)
        else:
            entry[k] = v
    return entry


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=ROUTER_PORT, log_level="info")
