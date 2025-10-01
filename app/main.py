import json
import os
import re
from typing import Dict, Optional, AsyncGenerator

import httpx
from fastapi import FastAPI, Request, Response, Header, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv

load_dotenv()

APP = FastAPI(title="LLM Gateway", version="1.0")

MODEL_API_KEY = os.getenv("MODEL_API_KEY", "").strip()
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "").strip()
UPSTREAM_API_KEY = os.getenv("UPSTREAM_API_KEY", "").strip()

# parse MODEL_MAP "name=url,name=url"
def parse_model_map(s: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not s:
        return out
    for pair in s.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        out[k.strip().lower()] = v.strip().rstrip("/")
    return out

MODEL_MAP = parse_model_map(os.getenv("MODEL_MAP", ""))

# нормализуем название модели: убираем пробелы/регистр
def norm_model_name(name: str) -> str:
    n = name.strip()
    n = re.sub(r"\s+", "", n)
    return n.lower()

def pick_model_from_request(body: dict, x_model: Optional[str]) -> str:
    # приоритет: заголовок X-Model, затем body.model, иначе DEFAULT_MODEL
    if x_model and x_model.strip():
        return x_model
    m = body.get("model")
    if isinstance(m, str) and m.strip():
        return m
    if DEFAULT_MODEL:
        return DEFAULT_MODEL
    raise HTTPException(status_code=400, detail="Model not specified and DEFAULT_MODEL is empty")

def auth_check(auth_header: Optional[str]):
    if not MODEL_API_KEY:
        return  # без защиты (не рекомендуется, но допустимо)
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization")
    token = auth_header[len("Bearer "):].strip()
    if token != MODEL_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

def resolve_upstream(model_name: str) -> str:
    key = norm_model_name(model_name)
    if key in MODEL_MAP:
        return MODEL_MAP[key]
    # пробуем убирать дефисы/точки как fallback
    key2 = key.replace("-", "").replace(".", "")
    for k in MODEL_MAP:
        k2 = k.replace("-", "").replace(".", "")
        if k2 == key2:
            return MODEL_MAP[k]
    raise HTTPException(status_code=404, detail=f"Model '{model_name}' is not configured")

def upstream_headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    return headers

async def proxy_json(request: Request, upstream_url: str) -> Response:
    body = await request.body()
    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(upstream_url, headers=upstream_headers(), content=body)
    return JSONResponse(status_code=r.status_code, content=r.json() if r.content else {})

async def proxy_stream(request: Request, upstream_url: str) -> StreamingResponse:
    body = await request.body()
    async def gen() -> AsyncGenerator[bytes, None]:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", upstream_url, headers=upstream_headers(), content=body) as r:
                r.raise_for_status()
                async for chunk in r.aiter_bytes():
                    # просто пробрасываем, это уже SSE от vLLM
                    yield chunk
    return StreamingResponse(gen(), media_type="text/event-stream")

# ----- OpenAI совместимые ручки -----

@APP.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)):
    auth_check(authorization)
    # отдадим список алиасов, который понимает шлюз
    data = {
        "object": "list",
        "data": [
            {"id": k, "object": "model", "owned_by": "local-gateway"}
            for k in MODEL_MAP.keys()
        ],
    }
    return JSONResponse(content=data)

@APP.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_model: Optional[str] = Header(default=None),
):
    auth_check(authorization)
    body = await request.json()
    model = pick_model_from_request(body, x_model)
    upstream_base = resolve_upstream(model)
    upstream_url = f"{upstream_base}/chat/completions"

    # если клиент указал stream=True — стримим
    if bool(body.get("stream")):
        return await proxy_stream(request, upstream_url)
    return await proxy_json(request, upstream_url)

@APP.post("/v1/completions")
async def completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_model: Optional[str] = Header(default=None),
):
    auth_check(authorization)
    body = await request.json()
    model = pick_model_from_request(body, x_model)
    upstream_base = resolve_upstream(model)
    upstream_url = f"{upstream_base}/completions"

    if bool(body.get("stream")):
        return await proxy_stream(request, upstream_url)
    return await proxy_json(request, upstream_url)

@APP.get("/health")
async def health():
    return {"status": "ok", "configured_models": list(MODEL_MAP.keys())}
