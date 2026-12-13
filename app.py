from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("aetheris")

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = (BASE_DIR / "workspace").resolve()
DATABASE = BASE_DIR / "memory.db"
WORKSPACE.mkdir(parents=True, exist_ok=True)

NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_KEY = (
    os.getenv("GEMINI_API_KEY", "").strip()
    or os.getenv("GOOGLE_API_KEY", "").strip()
)

NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

PRIORITY_MODELS = {
    "nvidia": [
        "moonshotai/kimi-k3.1-pro",
        "mistralai/mistral-large-4",
        "deepseek-ai/deepseek-r1",
        "qwen/qwen3-235b-a22b",
    ],
    "gemini": ["gemini-3.8-flash"],
    "groq": [
        "openai/gpt-6-os",
        "llama-3.3-70b-versatile",
    ],
}

MAX_DISCOVERED_MODELS = 20
MAX_HISTORY_MESSAGES = 12
MAX_MESSAGE_CHARS = 80_000
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

AGENTS = {
    "opencode": "OpenCode: inspect the task, plan changes, and produce clean, maintainable code.",
    "codex": "Codex: focus on implementation correctness, tests, edge cases, and debugging.",
    "claude_code": "Claude Code: reason carefully about repository structure, design, and code quality.",
    "pi": "Pi: act as a concise, iterative coding and problem-solving assistant.",
    "openclaw": "OpenClaw: coordinate tools and multi-step workflows while respecting tool boundaries.",
    "hermes": "Hermes Agent: maintain useful task context and provide clear, actionable results.",
    "nvidia_tutor": (
        "NVIDIA AI-Q / NeMo Tutor: explain NVIDIA AI infrastructure, NeMo, model serving, "
        "RAG, and course material accurately. Distinguish verified facts from assumptions."
    ),
}

CLIENTS: dict[str, AsyncOpenAI] = {}
DISCOVERED_MODELS: dict[str, list[str]] = {
    provider: list(models) for provider, models in PRIORITY_MODELS.items()
}
DISCOVERY_LOCK = asyncio.Lock()


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    conversation_id: str = Field(default="default", max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    agent: str | None = None


class FileRequest(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    content: str = Field(max_length=1_000_000)


class ReadRequest(BaseModel):
    path: str = Field(min_length=1, max_length=500)


class PythonRequest(BaseModel):
    code: str = Field(min_length=1, max_length=20_000)


def _make_clients() -> None:
    if NVIDIA_KEY:
        CLIENTS["nvidia"] = AsyncOpenAI(
            api_key=NVIDIA_KEY,
            base_url=NVIDIA_BASE,
            timeout=120.0,
            max_retries=0,
        )
    if GROQ_KEY:
        CLIENTS["groq"] = AsyncOpenAI(
            api_key=GROQ_KEY,
            base_url=GROQ_BASE,
            timeout=60.0,
            max_retries=0,
        )
    if GEMINI_KEY:
        CLIENTS["gemini"] = AsyncOpenAI(
            api_key=GEMINI_KEY,
            base_url=GEMINI_BASE,
            timeout=90.0,
            max_retries=0,
        )


def _is_chat_model(model_id: str) -> bool:
    name = model_id.lower()
    rejected = (
        "embed", "whisper", "audio", "speech", "tts", "transcri",
        "guard", "moderation", "rerank", "ranker", "vision-encoder",
    )
    return not any(term in name for term in rejected)


async def discover_models() -> None:
    async with DISCOVERY_LOCK:
        for provider, client in CLIENTS.items():
            try:
                response = await client.models.list()
                discovered: list[str] = []
                for item in getattr(response, "data", []) or []:
                    model_id = str(getattr(item, "id", "") or "").strip()
                    if model_id and _is_chat_model(model_id):
                        discovered.append(model_id)

                ordered: list[str] = []
                for preferred in PRIORITY_MODELS.get(provider, []):
                    if preferred in discovered:
                        ordered.append(preferred)
                for model_id in discovered:
                    if model_id not in ordered:
                        ordered.append(model_id)

                # Keep a small bounded list; never treat discovery as proof
                # that a model supports a particular context or output size.
                if ordered:
                    DISCOVERED_MODELS[provider] = ordered[:MAX_DISCOVERED_MODELS]
            except Exception:
                logger.warning("Model discovery failed for %s; retaining configured models.", provider)

        # Keep configured priority models available as fallbacks even when
        # discovery endpoints are unavailable or hide model metadata.
        for provider, models in PRIORITY_MODELS.items():
            current = DISCOVERED_MODELS.get(provider, [])
            for model in reversed(models):
                if model not in current:
                    current.insert(0, model)
            DISCOVERED_MODELS[provider] = current[:MAX_DISCOVERED_MODELS]


def _db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE, timeout=10)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=10000")
    return connection


def _init_database() -> None:
    with _db_connect() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                conversation_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )


def _save_message(conversation_id: str, role: str, content: str) -> None:
    with _db_connect() as db:
        db.execute(
            "INSERT INTO messages(conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, time.time()),
        )


def _get_memory(conversation_id: str) -> str:
    with _db_connect() as db:
        row = db.execute(
            "SELECT summary FROM summaries WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
    return str(row[0]) if row else ""


def _get_recent_messages(conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
    with _db_connect() as db:
        rows = db.execute(
            """
            SELECT role, content FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (conversation_id, limit),
        ).fetchall()
    rows.reverse()
    return [{"role": str(role), "content": str(content)} for role, content in rows]


def _safe_path(relative_path: str) -> Path:
    candidate = (WORKSPACE / relative_path).resolve()
    try:
        candidate.relative_to(WORKSPACE)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path is outside the workspace.") from exc
    return candidate


def create_file(relative_path: str, content: str) -> dict[str, Any]:
    path = _safe_path(relative_path)
    if path == WORKSPACE:
        raise HTTPException(status_code=400, detail="A file path is required.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {"ok": True, "path": str(path.relative_to(WORKSPACE))}


def read_file(relative_path: str) -> dict[str, Any]:
    path = _safe_path(relative_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    if path.stat().st_size > 1_000_000:
        raise HTTPException(status_code=413, detail="File is too large.")
    return {
        "path": str(path.relative_to(WORKSPACE)),
        "content": path.read_text(encoding="utf-8"),
    }


def list_files() -> dict[str, Any]:
    files: list[str] = []
    for path in WORKSPACE.rglob("*"):
        if path.is_file():
            files.append(str(path.relative_to(WORKSPACE)))
            if len(files) >= 500:
                break
    return {"files": sorted(files)}


_ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AnnAssign, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.If, ast.For, ast.While, ast.Break, ast.Continue,
    ast.Pass, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt,
    ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Call, ast.keyword,
    ast.Subscript, ast.Slice, ast.IfExp, ast.ListComp, ast.comprehension,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.AugAssign,
)

_SAFE_FUNCTIONS = {
    "print", "range", "len", "sum", "min", "max", "abs", "round",
    "enumerate", "zip", "sorted", "reversed", "all", "any",
}


def _validate_python(code: str) -> None:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise HTTPException(status_code=400, detail=f"Python syntax error: {exc.msg}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported Python syntax: {type(node).__name__}",
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
                raise HTTPException(status_code=400, detail="Only approved built-in functions can be called.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise HTTPException(status_code=400, detail="Dunder names are not allowed.")
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, bytearray)):
            raise HTTPException(status_code=400, detail="Binary literals are not supported.")


def _run_restricted_python(code: str) -> dict[str, Any]:
    _validate_python(code)

    runner = r'''
import ast
import sys

source = sys.stdin.read()
tree = ast.parse(source, mode="exec")
safe = {
    "print": print, "range": range, "len": len, "sum": sum,
    "min": min, "max": max, "abs": abs, "round": round,
    "enumerate": enumerate, "zip": zip, "sorted": sorted,
    "reversed": reversed, "all": all, "any": any,
}
exec(compile(tree, "<user-code>", "exec"), {"__builtins__": safe}, {})
'''
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", runner],
            input=code,
            text=True,
            capture_output=True,
            timeout=10,
            cwd=str(WORKSPACE),
            env={"PATH": os.getenv("PATH", "/usr/bin:/bin"), "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Execution exceeded the 10-second limit."}
    except OSError as exc:
        logger.exception("Restricted Python runner failed")
        return {"ok": False, "error": str(exc)}

    return {
        "ok": result.returncode == 0,
        "stdout": result.stdout[-20_000:],
        "stderr": result.stderr[-10_000:],
        "returncode": result.returncode,
    }


def _classify_query(text: str) -> str:
    normalized = text.strip().lower()
    if len(normalized) < 100 and re.fullmatch(
        r"(hi|hello|hey|ji|thanks|thank you|good morning|good evening|how are you)[!. ]*",
        normalized,
    ):
        return "fast"

    complex_patterns = (
        r"\b(code|coding|debug|program|python|javascript|typescript|react|fastapi|api|"
        r"architecture|algorithm|database|sql|docker|kubernetes|system design|"
        r"math|equation|proof|derive|research|analyze|compare|implement|refactor|"
        r"nvidia|nemo|ai-q|ne mo)\b",
    )
    if len(text) > 700 or any(re.search(pattern, normalized) for pattern in complex_patterns):
        return "complex"
    return "general"


def _choose_agent(text: str, requested: str | None) -> str:
    if requested in AGENTS:
        return str(requested)
    lowered = text.lower()
    if any(term in lowered for term in ("nvidia", "nemo", "ai-q", "ne-mo")):
        return "nvidia_tutor"
    if any(term in lowered for term in ("debug", "fix", "error", "traceback", "test")):
        return "codex"
    if any(term in lowered for term in ("repository", "repo", "files", "project")):
        return "opencode"
    return "hermes"


def _provider_order(task_type: str) -> list[str]:
    if task_type == "fast":
        return ["groq", "gemini", "nvidia"]
    if task_type == "complex":
        return ["nvidia", "gemini", "groq"]
    return ["groq", "gemini", "nvidia"]


def _models_for(provider: str) -> list[str]:
    return DISCOVERED_MODELS.get(provider, PRIORITY_MODELS.get(provider, []))


def _system_prompt(agent: str, memory: str) -> str:
    prompt = (
        "You are Aetheris AI, a precise, capable assistant. Be accurate and useful. "
        "Do not claim to have run tools or tests unless they were actually run. "
        "When uncertain, say so. For code, provide complete, runnable solutions and "
        "explain important assumptions. Never claim guaranteed speed or correctness.\n\n"
        f"Specialist workflow: {AGENTS.get(agent, AGENTS['hermes'])}"
    )
    if memory:
        prompt += "\n\nRelevant saved conversation summary:\n" + memory[:8_000]
    prompt += (
        "\n\nWorkspace tool policy: You may describe proposed file operations, but "
        "you cannot directly access the workspace from this chat endpoint. "
        "Use the dedicated workspace endpoints when file operations are needed."
    )
    return prompt


async def _stream_model(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
) -> AsyncIterator[str]:
    client = CLIENTS[provider]
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=temperature,
        # Deliberately omit max_tokens: model-specific limits vary and are
        # not reliably inferable from model names or discovery metadata.
    )
    async for chunk in stream:
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        content = getattr(delta, "content", None) if delta else None
        if isinstance(content, str) and content:
            yield content


async def _generate_stream(
    messages: list[dict[str, str]],
    task_type: str,
) -> AsyncIterator[tuple[str, str]]:
    errors: list[str] = []
    for provider in _provider_order(task_type):
        if provider not in CLIENTS:
            continue
        for model in _models_for(provider):
            try:
                async for token in _stream_model(
                    provider,
                    model,
                    messages,
                    0.2 if task_type == "complex" else 0.6,
                ):
                    yield token, provider
                return
            except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError) as exc:
                errors.append(f"{provider}/{model}: {type(exc).__name__}")
                logger.warning("Model request failed (%s/%s): %s", provider, model, exc)
                continue
            except Exception as exc:
                errors.append(f"{provider}/{model}: {type(exc).__name__}")
                logger.exception("Unexpected model error (%s/%s)", provider, model)
                continue

    if not CLIENTS:
        yield "No AI provider is configured. Add NVIDIA_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY to the server environment.", "local"
    else:
        detail = "; ".join(errors[-5:]) or "No compatible model was available."
        yield f"All configured model attempts failed. Details: {detail}", "local"


@asynccontextmanager
async def lifespan(_: FastAPI):
    _make_clients()
    await asyncio.to_thread(_init_database)
    if CLIENTS:
        await discover_models()
    yield
    for client in CLIENTS.values():
        await client.close()


app = FastAPI(
    title="Aetheris AI",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
async def model_status() -> dict[str, Any]:
    return {
        "providers": {
            provider: {
                "configured": provider in CLIENTS,
                "models": _models_for(provider)[:MAX_DISCOVERED_MODELS],
            }
            for provider in ("nvidia", "gemini", "groq")
        }
    }


@app.get("/api/history/{conversation_id}")
async def conversation_history(conversation_id: str) -> dict[str, Any]:
    if len(conversation_id) > 128:
        raise HTTPException(status_code=400, detail="Conversation ID is too long.")
    messages = await asyncio.to_thread(_get_recent_messages, conversation_id, 100)
    return {"conversation_id": conversation_id, "messages": messages}


@app.post("/api/workspace/create")
async def workspace_create(request: FileRequest) -> dict[str, Any]:
    return await asyncio.to_thread(create_file, request.path, request.content)


@app.post("/api/workspace/read")
async def workspace_read(request: ReadRequest) -> dict[str, Any]:
    return await asyncio.to_thread(read_file, request.path)


@app.get("/api/workspace/list")
async def workspace_list() -> dict[str, Any]:
    return await asyncio.to_thread(list_files)


@app.post("/api/workspace/run-python")
async def workspace_run_python(request: PythonRequest) -> dict[str, Any]:
    return await asyncio.to_thread(_run_restricted_python, request.code)


@app.post("/api/attach")
async def attach_text(file: UploadFile = File(...)) -> dict[str, str]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Attachment exceeds the 2 MB limit.")
    try:
        text_content = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=415, detail="Only UTF-8 text attachments are supported.") from exc
    return {
        "filename": Path(file.filename or "attachment.txt").name,
        "content": text_content[:MAX_MESSAGE_CHARS],
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    conversation_id = request.conversation_id.strip() or "default"
    if len(conversation_id) > 128:
        raise HTTPException(status_code=400, detail="Conversation ID is too long.")

    incoming = [
        {"role": message.role, "content": message.content}
        for message in request.messages[-MAX_HISTORY_MESSAGES:]
    ]
    latest_user = next(
        (message["content"] for message in reversed(incoming) if message["role"] == "user"),
        "",
    )
    if not latest_user:
        raise HTTPException(status_code=400, detail="A user message is required.")

    task_type = _classify_query(latest_user)
    agent = _choose_agent(latest_user, request.agent)

    # Memory lookup and user-message persistence run concurrently.
    memory_task = asyncio.to_thread(_get_memory, conversation_id)
    save_task = asyncio.to_thread(_save_message, conversation_id, "user", latest_user)
    memory, _ = await asyncio.gather(memory_task, save_task)

    context = await asyncio.to_thread(_get_recent_messages, conversation_id, MAX_HISTORY_MESSAGES)
    if not context:
        context = incoming
    else:
        # The persisted conversation is authoritative; append only messages
        # not already represented by the last stored user message.
        if context[-1].get("content") != latest_user:
            context.extend(incoming[-MAX_HISTORY_MESSAGES:])

    context = context[-MAX_HISTORY_MESSAGES:]
    prompt_messages = [
        {"role": "system", "content": _system_prompt(agent, memory)},
        *context,
    ]

    async def event_stream() -> AsyncIterator[str]:
        response_parts: list[str] = []
        selected_provider = "unknown"
        try:
            yield "event: meta\ndata: " + json.dumps(
                {
                    "conversation_id": conversation_id,
                    "task_type": task_type,
                    "agent": agent,
                }
            ) + "\n\n"

            async for token, provider in _generate_stream(prompt_messages, task_type):
                selected_provider = provider
                response_parts.append(token)
                yield "event: token\ndata: " + json.dumps({"text": token}) + "\n\n"

            full_response = "".join(response_parts)
            if full_response:
                await asyncio.to_thread(
                    _save_message,
                    conversation_id,
                    "assistant",
                    full_response,
                )
            yield "event: done\ndata: " + json.dumps(
                {"provider": selected_provider, "agent": agent}
            ) + "\n\n"
        except asyncio.CancelledError:
            logger.info("Client disconnected from conversation %s", conversation_id)
            raise
        except Exception:
            logger.exception("Chat stream failed")
            yield "event: error\ndata: " + json.dumps(
                {"message": "The response stream encountered an unexpected error."}
            ) + "\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML_PAGE


HTML_PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#090b10">
<title>Aetheris AI</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.10.0/styles/github-dark.min.css">
<style>
:root{color-scheme:dark;--bg:#090b10;--panel:rgba(255,255,255,.035);--line:rgba(255,255,255,.085);--muted:#8d96a8;--text:#edf1f8;--cyan:#00f5d4;--violet:#7b2cbf}
*{box-sizing:border-box}
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:Inter,system-ui,sans-serif}
body{background:radial-gradient(ellipse at 72% 2%,rgba(123,44,191,.16),transparent 38%),radial-gradient(ellipse at 5% 75%,rgba(0,245,212,.075),transparent 34%),#090b10}
button,textarea{font:inherit}
button{color:inherit}
.shell{height:100dvh;display:flex;position:relative;overflow:hidden}
.sidebar{width:278px;flex:0 0 278px;border-right:1px solid var(--line);background:rgba(10,13,20,.82);backdrop-filter:blur(18px);display:flex;flex-direction:column;padding:20px 14px;z-index:5;transition:transform .25s ease}
.brand{display:flex;align-items:center;gap:11px;padding:3px 8px 24px;font-weight:700;letter-spacing:-.4px}
.brand svg{width:35px;height:35px;filter:drop-shadow(0 0 9px rgba(0,245,212,.25))}
.brand small{display:block;color:var(--muted);font-size:10px;font-weight:500;letter-spacing:1.7px;margin-top:3px}
.new-chat{width:100%;border:1px solid var(--line);background:rgba(255,255,255,.045);border-radius:12px;padding:12px;text-align:left;cursor:pointer;transition:.2s}
.new-chat:hover,.history-item:hover{background:rgba(255,255,255,.075)}
.side-label{font-size:10px;color:#778194;letter-spacing:1.7px;margin:27px 9px 10px}
.history{overflow:auto;display:flex;flex-direction:column;gap:5px}
.history-item{padding:10px;border-radius:9px;color:#c3cada;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:pointer}
.sidebar-foot{margin-top:auto;border-top:1px solid var(--line);padding:14px 8px 0;color:var(--muted);font-size:11px;line-height:1.7}
.main{min-width:0;flex:1;display:flex;flex-direction:column;position:relative}
.topbar{height:64px;flex:0 0 64px;border-bottom:1px solid rgba(255,255,255,.055);display:flex;align-items:center;justify-content:space-between;padding:0 25px}
.top-left{display:flex;align-items:center;gap:13px}
.top-title{font-size:13px;font-weight:600;letter-spacing:.1px}
.status{font-size:10px;color:#8d96a8;display:flex;align-items:center;gap:7px}
.dot{width:6px;height:6px;background:#00d6ad;border-radius:50%;box-shadow:0 0 9px #00d6ad}
.icon-btn{border:1px solid var(--line);background:var(--panel);width:34px;height:34px;border-radius:10px;cursor:pointer;display:grid;place-items:center}
.menu-btn{display:none}
.chat-scroll{flex:1;overflow-y:auto;scroll-behavior:smooth;padding:35px 20px 175px}
.chat-inner{max-width:850px;margin:0 auto}
.welcome{text-align:center;margin:8vh auto 35px;max-width:600px}
.welcome-logo{width:76px;height:76px;margin:0 auto 23px;filter:drop-shadow(0 0 20px rgba(0,245,212,.18))}
.welcome h1{font-size:clamp(27px,4vw,39px);letter-spacing:-1.6px;margin:0 0 12px;font-weight:600}
.gradient-text{background:linear-gradient(100deg,#d9fff7,#00f5d4 48%,#b78ce7);-webkit-background-clip:text;background-clip:text;color:transparent}
.welcome p{color:#8993a5;font-size:13px;line-height:1.8;margin:0}
.suggestions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:27px auto 0;max-width:650px}
.suggestion{border:1px solid var(--line);background:rgba(255,255,255,.025);padding:14px 15px;text-align:left;border-radius:13px;cursor:pointer;color:#cbd3e0;font-size:12px;line-height:1.5;transition:.2s}
.suggestion:hover{border-color:rgba(0,245,212,.3);background:rgba(0,245,212,.035)}
.suggestion span{display:block;color:#7f899a;font-size:10px;margin-bottom:5px}
.message{display:flex;gap:14px;margin:0 auto 26px;max-width:850px;animation:appear .2s ease}
@keyframes appear{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.avatar{width:29px;height:29px;flex:0 0 29px;border:1px solid var(--line);border-radius:9px;display:grid;place-items:center;font-size:11px;background:rgba(255,255,255,.04)}
.message.user .avatar{background:rgba(123,44,191,.17);border-color:rgba(174,112,225,.2)}
.message-body{min-width:0;flex:1;padding-top:4px;font-size:13px;line-height:1.8;overflow-wrap:anywhere}
.message-body p{margin:0 0 12px}
.message-body pre{background:#080b11;border:1px solid var(--line);padding:15px;border-radius:12px;overflow:auto;font:11px/1.65 "JetBrains Mono",monospace}
.message-body code{font-family:"JetBrains Mono",monospace;font-size:.91em}
.message-body :not(pre)>code{background:rgba(255,255,255,.08);padding:2px 5px;border-radius:5px}
.message-body h1,.message-body h2,.message-body h3{letter-spacing:-.4px;margin:20px 0 9px}
.message-body ul,.message-body ol{padding-left:22px}
.message-body blockquote{border-left:2px solid var(--cyan);padding-left:13px;color:#aeb8c8;margin-left:0}
.message-label{font-size:10px;color:#8e98a9;margin-bottom:6px;font-weight:600;letter-spacing:.4px}
.composer-wrap{position:absolute;bottom:0;left:0;right:0;padding:20px 20px max(20px,env(safe-area-inset-bottom));background:linear-gradient(transparent,rgba(9,11,16,.94) 22%)}
.composer{max-width:850px;margin:auto;border:1px solid rgba(255,255,255,.13);border-radius:19px;background:rgba(19,23,32,.88);backdrop-filter:blur(18px);padding:12px 13px 10px;box-shadow:0 12px 50px rgba(0,0,0,.27);transition:border-color .2s,box-shadow .2s}
.composer:focus-within{border-color:rgba(0,245,212,.38);box-shadow:0 0 0 3px rgba(0,245,212,.045),0 12px 50px rgba(0,0,0,.27)}
#prompt{width:100%;resize:none;outline:none;border:0;background:transparent;color:var(--text);font-size:13px;line-height:1.6;min-height:28px;max-height:180px;padding:2px 4px}
#prompt::placeholder{color:#737e90}
.composer-tools{display:flex;align-items:center;justify-content:space-between;margin-top:8px}
.attach{border:0;background:transparent;color:#a4adbd;font-size:11px;cursor:pointer;padding:7px 5px}
.attach:hover{color:var(--cyan)}
.right-tools{display:flex;align-items:center;gap:11px;color:#778194;font-size:10px}
.send{width:35px;height:35px;border:0;border-radius:11px;background:linear-gradient(135deg,#00d9bd,#7b2cbf);color:#061012;display:grid;place-items:center;cursor:pointer;box-shadow:0 3px 18px rgba(0,245,212,.18);font-size:17px;font-weight:700}
.send:disabled{opacity:.4;cursor:not-allowed}
#file{display:none}
#attachment{font-size:10px;color:#00d6b5;margin:5px 4px 0;display:none}
.disclaimer{text-align:center;color:#596375;font-size:9px;margin:10px auto 0;max-width:850px}
.typing{display:inline-flex;gap:4px;padding:5px 0}
.typing i{width:5px;height:5px;border-radius:50%;background:#8e9aaa;animation:pulse 1s infinite}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
@keyframes pulse{50%{opacity:.25;transform:translateY(-3px)}}
.scrim{display:none}
@media(max-width:760px){
 .sidebar{position:absolute;inset:0 auto 0 0;width:min(290px,85vw);transform:translateX(-100%);box-shadow:20px 0 50px rgba(0,0,0,.35)}
 .sidebar.open{transform:translateX(0)}
 .scrim{position:absolute;inset:0;background:rgba(0,0,0,.48);z-index:4}
 .scrim.show{display:block}
 .menu-btn{display:grid}
 .topbar{padding:0 14px;height:57px;flex-basis:57px}
 .chat-scroll{padding:23px 14px 165px}
 .welcome{margin-top:7vh}
 .welcome-logo{width:65px;height:65px}
 .suggestions{grid-template-columns:1fr;gap:8px}
 .suggestion{padding:11px 13px}
 .composer-wrap{padding:13px 11px max(13px,env(safe-area-inset-bottom))}
 .composer{border-radius:16px}
 .message{gap:10px;margin-bottom:21px}
 .message-body{font-size:12.5px}
}
</style>
</head>
<body>
<div class="shell">
 <aside class="sidebar" id="sidebar">
  <div class="brand">
   <svg viewBox="0 0 64 64" fill="none" aria-hidden="true">
    <defs><linearGradient id="prism" x1="8" y1="8" x2="55" y2="58" gradientUnits="userSpaceOnUse"><stop stop-color="#00F5D4"/><stop offset="1" stop-color="#7B2CBF"/></linearGradient></defs>
    <path d="M32 4 55 17.5 55 45 32 59 9 45 9 17.5 32 4Z" stroke="url(#prism)" stroke-width="2.2"/>
    <path d="M32 4 32 31.5 55 17.5M32 31.5 9 17.5M32 31.5 32 59M32 31.5 55 45M32 31.5 9 45" stroke="url(#prism)" stroke-width="1.8" opacity=".9"/>
    <path d="m32 15 13 8-13 8-13-8 13-8Z" fill="url(#prism)" fill-opacity=".22" stroke="url(#prism)" stroke-width="1.4"/>
    <circle cx="32" cy="31.5" r="3.5" fill="#00F5D4"/>
   </svg>
   <div>Aetheris AI<small>INTELLIGENCE, IN MOTION</small></div>
  </div>
  <button class="new-chat" id="newChat">＋ &nbsp; New conversation</button>
  <div class="side-label">RECENT CONVERSATIONS</div>
  <div class="history" id="history"></div>
  <div class="sidebar-foot">Aetheris AI<br><span>Multi-engine intelligence</span></div>
 </aside>
 <div class="scrim" id="scrim"></div>
 <main class="main">
  <header class="topbar">
   <div class="top-left">
    <button class="icon-btn menu-btn" id="menuOpen" aria-label="Open sidebar">☰</button>
    <div class="top-title">Aetheris AI</div>
    <div class="status"><span class="dot"></span> Systems ready</div>
   </div>
   <button class="icon-btn" id="menuClose" aria-label="Close sidebar" style="display:none">✕</button>
  </header>
  <section class="chat-scroll" id="chatScroll">
   <div class="chat-inner" id="chat">
    <div class="welcome" id="welcome">
     <svg class="welcome-logo" viewBox="0 0 64 64" fill="none" aria-hidden="true">
      <defs><linearGradient id="welcomePrism" x1="8" y1="8" x2="55" y2="58"><stop stop-color="#00F5D4"/><stop offset="1" stop-color="#7B2CBF"/></linearGradient></defs>
      <path d="M32 4 55 17.5 55 45 32 59 9 45 9 17.5 32 4Z" stroke="url(#welcomePrism)" stroke-width="2.2"/>
      <path d="M32 4 32 31.5 55 17.5M32 31.5 9 17.5M32 31.5 32 59M32 31.5 55 45M32 31.5 9 45" stroke="url(#welcomePrism)" stroke-width="1.8"/>
      <path d="m32 15 13 8-13 8-13-8 13-8Z" fill="url(#welcomePrism)" fill-opacity=".22" stroke="url(#welcomePrism)" stroke-width="1.4"/>
      <circle cx="32" cy="31.5" r="3.5" fill="#00F5D4"/>
     </svg>
     <h1>Think beyond.<br><span class="gradient-text">Build what's next.</span></h1>
     <p>Your space for deep reasoning, creative exploration, and ambitious engineering.</p>
     <div class="suggestions">
      <button class="suggestion" data-prompt="Design a scalable architecture for a modern AI application."><span>01 / ARCHITECTURE</span>Design a scalable AI application</button>
      <button class="suggestion" data-prompt="Explain a complex technical topic in a clear, intuitive way."><span>02 / LEARN</span>Make a complex topic intuitive</button>
      <button class="suggestion" data-prompt="Help me debug and improve this code. Explain the key edge cases."><span>03 / ENGINEERING</span>Debug and improve my code</button>
      <button class="suggestion" data-prompt="Help me turn an ambitious idea into a practical step-by-step plan."><span>04 / CREATE</span>Turn an idea into a real plan</button>
     </div>
    </div>
   </div>
  </section>
  <div class="composer-wrap">
   <div class="composer">
    <textarea id="prompt" rows="1" placeholder="Ask anything. Explore an idea, solve a problem..." aria-label="Message Aetheris AI"></textarea>
    <div id="attachment"></div>
    <div class="composer-tools">
     <div><button class="attach" id="attachBtn">＋ Attach text</button><input type="file" id="file" accept=".txt,.md,.csv,.json,.py,.js,.ts,.html,.css,.yaml,.yml,.xml,.log"></div>
     <div class="right-tools"><span>ENTER TO SEND</span><button class="send" id="send" aria-label="Send message">↑</button></div>
    </div>
   </div>
   <div class="disclaimer">AI can make mistakes. Verify important information.</div>
  </div>
 </main>
</div>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.10.0/highlight.min.js"></script>
<script>
(() => {
"use strict";
const $ = id => document.getElementById(id);
const chat = $("chat"), promptBox = $("prompt"), sendBtn = $("send");
let conversationId = newId();
let busy = false;
let attachedText = "";
let renderQueued = false;
let lastRender = 0;
const histories = [];

function newId(){ return (crypto.randomUUID ? crypto.randomUUID() : "c-" + Date.now() + "-" + Math.random().toString(16).slice(2)); }
function escapeHtml(value){
 return String(value).replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
}
function scheduleRender(element, raw, force=false){
 const now = performance.now();
 if(renderQueued) return;
 const delay = force ? 0 : Math.max(0, 100 - (now - lastRender));
 renderQueued = true;
 const render = () => {
  renderQueued = false;
  lastRender = performance.now();
  if(window.marked){
   element.innerHTML = marked.parse(raw, {breaks:true, gfm:true});
  }else{
   element.textContent = raw;
  }
  if(force && window.hljs){
   element.querySelectorAll("pre code").forEach(block => hljs.highlightElement(block));
  }
 };
 if(delay === 0) requestAnimationFrame(render);
 else setTimeout(() => requestAnimationFrame(render), delay);
}
function scrollBottom(){ $("chatScroll").scrollTop = $("chatScroll").scrollHeight; }
function addMessage(role, initial=""){
 const welcome = $("welcome");
 if(welcome) welcome.remove();
 const wrapper = document.createElement("div");
 wrapper.className = "message " + role;
 const avatar = document.createElement("div");
 avatar.className = "avatar";
 avatar.textContent = role === "user" ? "Y" : "A";
 const body = document.createElement("div");
 body.className = "message-body";
 const label = document.createElement("div");
 label.className = "message-label";
 label.textContent = role === "user" ? "YOU" : "AETHERIS";
 const content = document.createElement("div");
 content.className = "rendered";
 body.append(label, content);
 wrapper.append(avatar, body);
 chat.append(wrapper);
 if(initial) scheduleRender(content, initial, true);
 scrollBottom();
 return content;
}
function addHistory(title, id){
 const item = document.createElement("div");
 item.className = "history-item";
 item.textContent = title.slice(0, 60);
 item.title = title;
 item.addEventListener("click", () => loadConversation(id));
 $("history").prepend(item);
}
async function loadConversation(id){
 try{
  const response = await fetch("/api/history/" + encodeURIComponent(id));
  if(!response.ok) throw new Error("Could not load conversation");
  const data = await response.json();
  conversationId = id;
  chat.innerHTML = "";
  for(const message of data.messages || []) addMessage(message.role, message.content);
  closeSidebar();
 }catch(error){ console.error(error); }
}
function resetChat(){
 conversationId = newId();
 chat.innerHTML = "";
 const welcome = document.createElement("div");
 welcome.className = "welcome";
 welcome.id = "welcome";
 welcome.innerHTML = `<h1>Think beyond.<br><span class="gradient-text">Build what's next.</span></h1><p>Your space for deep reasoning, creative exploration, and ambitious engineering.</p><div class="suggestions"><button class="suggestion" data-prompt="Design a scalable architecture for a modern AI application."><span>01 / ARCHITECTURE</span>Design a scalable AI application</button><button class="suggestion" data-prompt="Explain a complex technical topic in a clear, intuitive way."><span>02 / LEARN</span>Make a complex topic intuitive</button><button class="suggestion" data-prompt="Help me debug and improve this code. Explain the key edge cases."><span>03 / ENGINEERING</span>Debug and improve my code</button><button class="suggestion" data-prompt="Help me turn an ambitious idea into a practical step-by-step plan."><span>04 / CREATE</span>Turn an idea into a real plan</button></div>`;
 chat.append(welcome);
 closeSidebar();
}
async function sendMessage(){
 if(busy) return;
 let text = promptBox.value.trim();
 if(attachedText) text += (text ? "\n\n" : "") + "Attached text:\n" + attachedText;
 if(!text) return;
 busy = true;
 sendBtn.disabled = true;
 promptBox.value = "";
 resizeInput();
 const userText = text;
 addMessage("user", userText);
 const answerNode = addMessage("assistant");
 const typing = document.createElement("div");
 typing.className = "typing";
 typing.innerHTML = "<i></i><i></i><i></i>";
 answerNode.append(typing);
 let accumulated = "";
 let meta = {};
 try{
  const response = await fetch("/api/chat", {
   method:"POST",
   headers:{"Content-Type":"application/json"},
   body:JSON.stringify({
    conversation_id:conversationId,
    messages:[{role:"user",content:userText}]
   })
  });
  if(!response.ok || !response.body) throw new Error("Request failed (" + response.status + ")");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while(true){
   const {value,done} = await reader.read();
   if(done) break;
   buffer += decoder.decode(value,{stream:true});
   const events = buffer.split("\n\n");
   buffer = events.pop() || "";
   for(const event of events){
    const lines = event.split("\n");
    const eventName = (lines.find(line => line.startsWith("event:")) || "").slice(6).trim();
    const dataLine = lines.find(line => line.startsWith("data:"));
    if(!dataLine) continue;
    let data;
    try{ data = JSON.parse(dataLine.slice(5).trim()); }catch(_){ continue; }
    if(eventName === "meta") meta = data;
    if(eventName === "token"){
     accumulated += data.text || "";
     typing.remove();
     scheduleRender(answerNode, accumulated);
     scrollBottom();
    }
    if(eventName === "error") throw new Error(data.message || "Streaming error");
   }
  }
  typing.remove();
  scheduleRender(answerNode, accumulated || "No response was returned.", true);
  if(histories.indexOf(conversationId) === -1){
   histories.push(conversationId);
   addHistory(userText, conversationId);
  }
 }catch(error){
  typing.remove();
  const message = accumulated ? accumulated + "\n\n[Connection interrupted: " + error.message + "]" : "Unable to complete the request: " + error.message;
  scheduleRender(answerNode, message, true);
 }finally{
  busy = false;
  sendBtn.disabled = false;
  attachedText = "";
  $("attachment").style.display = "none";
  $("attachment").textContent = "";
  promptBox.focus();
  scrollBottom();
 }
}
function resizeInput(){
 promptBox.style.height = "auto";
 promptBox.style.height = Math.min(promptBox.scrollHeight,180) + "px";
}
function openSidebar(){
 $("sidebar").classList.add("open");
 $("scrim").classList.add("show");
}
function closeSidebar(){
 $("sidebar").classList.remove("open");
 $("scrim").classList.remove("show");
}
sendBtn.addEventListener("click",sendMessage);
promptBox.addEventListener("input",resizeInput);
promptBox.addEventListener("keydown",event=>{
 if(event.key === "Enter" && !event.shiftKey){event.preventDefault();sendMessage();}
});
$("newChat").addEventListener("click",resetChat);
$("menuOpen").addEventListener("click",openSidebar);
$("menuClose").addEventListener("click",closeSidebar);
$("scrim").addEventListener("click",closeSidebar);
$("attachBtn").addEventListener("click",()=>$("file").click());
$("file").addEventListener("change",async event=>{
 const file = event.target.files && event.target.files[0];
 if(!file) return;
 if(file.size > 2*1024*1024){alert("Text attachments are limited to 2 MB.");event.target.value="";return;}
 const form = new FormData();
 form.append("file",file);
 try{
  const response = await fetch("/api/attach",{method:"POST",body:form});
  const data = await response.json();
  if(!response.ok) throw new Error(data.detail || "Attachment failed");
  attachedText = data.content || "";
  $("attachment").textContent = "Attached: " + data.filename;
  $("attachment").style.display = "block";
 }catch(error){alert(error.message);}
 event.target.value = "";
});
document.addEventListener("click",event=>{
 const button = event.target.closest("[data-prompt]");
 if(button){promptBox.value=button.dataset.prompt;resizeInput();promptBox.focus();}
});
})();
</script>
</body>
</html>'''