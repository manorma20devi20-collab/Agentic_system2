from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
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
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("multi-agent")

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = (BASE_DIR / "workspace").resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

DATABASE = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "memory.db")))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CONTEXT_MESSAGES = 12
MODEL_CACHE_LIMIT = 20
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
CODE_TIMEOUT = 10

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_KEY = (
    os.getenv("GEMINI_API_KEY", "").strip()
    or os.getenv("GOOGLE_API_KEY", "").strip()
)

PRIORITY_MODELS = {
    "nvidia": [
        "moonshotai/kimi-k3.1-pro",
        "mistralai/mistral-large-4",
    ],
    "gemini": [
        "gemini-3.8-flash",
    ],
    "groq": [
        "openai/gpt-6-os",
        "llama-3.3-70b-versatile",
    ],
}

PROVIDER_CONFIG = {
    "nvidia": {
        "key": NVIDIA_KEY,
        "base_url": NVIDIA_BASE_URL,
        "max_tokens": 16384,
    },
    "groq": {
        "key": GROQ_KEY,
        "base_url": GROQ_BASE_URL,
        "max_tokens": 8192,
    },
    "gemini": {
        "key": GEMINI_KEY,
        "base_url": GEMINI_BASE_URL,
        "max_tokens": 16384,
    },
}

clients: dict[str, AsyncOpenAI] = {}
model_cache: dict[str, list[str]] = {
    provider: [] for provider in PROVIDER_CONFIG
}
model_cache_updated: dict[str, float] = {
    provider: 0.0 for provider in PROVIDER_CONFIG
}
discovery_lock = asyncio.Lock()

# These are orchestration profiles, not claims that external CLI applications
# such as Codex or Claude Code are installed on the server.
AGENT_PROFILES = {
    "opencode": (
        "You are an OpenCode-style software engineering agent. "
        "Inspect requirements, plan changes, write maintainable code, "
        "and explain tests and tradeoffs."
    ),
    "codex": (
        "You are a Codex-style coding agent. Prioritize precise implementation, "
        "small diffs, correctness, tests, and clear technical reasoning."
    ),
    "claude_code": (
        "You are a Claude Code-style repository agent. Understand the project "
        "structure, reason about dependencies, and produce coherent changes."
    ),
    "pi": (
        "You are a Pi-style minimal coding agent. Be direct, efficient, "
        "and focused on the requested task."
    ),
    "openclaw": (
        "You are an OpenClaw-style tool orchestration agent. Break work into "
        "safe, verifiable steps and report tool limitations."
    ),
    "hermes": (
        "You are a Hermes-style persistent-memory agent. Use relevant memory "
        "when available, avoid unsupported assumptions, and retain useful "
        "project context."
    ),
    "nvidia_research": (
        "You are an NVIDIA AI-Q and NeMo research tutor. Explain AI platforms, "
        "model architectures, training concepts, and research workflows "
        "accurately. Distinguish verified facts from assumptions."
    ),
}


def db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(str(DATABASE), timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with db_connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_created
            ON memory(created_at)
        """)
        db.commit()


async def db_call(function, *args):
    return await asyncio.to_thread(function, *args)


def _save_message(
    conversation_id: str,
    role: str,
    content: str,
) -> None:
    now = time.time()
    with db_connect() as db:
        db.execute(
            """
            INSERT OR IGNORE INTO conversations
                (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, content[:80], now, now),
        )
        db.execute(
            """
            INSERT INTO messages
                (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, role, content, now),
        )
        db.execute(
            "UPDATE conversations SET updated_at=? WHERE id=?",
            (now, conversation_id),
        )
        db.commit()


def _get_messages(conversation_id: str) -> list[dict[str, str]]:
    with db_connect() as db:
        rows = db.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id=?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, MAX_CONTEXT_MESSAGES),
        ).fetchall()

    return [
        {"role": row["role"], "content": row["content"]}
        for row in reversed(rows)
    ]


def _save_memory(category: str, content: str) -> None:
    with db_connect() as db:
        db.execute(
            "INSERT INTO memory(category, content, created_at) VALUES (?, ?, ?)",
            (category[:80], content[:4000], time.time()),
        )
        db.commit()


def _get_memory() -> list[str]:
    with db_connect() as db:
        rows = db.execute(
            """
            SELECT category, content
            FROM memory
            ORDER BY created_at DESC
            LIMIT 20
            """
        ).fetchall()

    return [f"{row['category']}: {row['content']}" for row in rows]


def _get_memory_summary() -> str:
    return "\n".join(_get_memory())


def _delete_conversation(conversation_id: str) -> None:
    with db_connect() as db:
        db.execute(
            "DELETE FROM messages WHERE conversation_id=?",
            (conversation_id,),
        )
        db.execute(
            "DELETE FROM conversations WHERE id=?",
            (conversation_id,),
        )
        db.commit()


def _safe_workspace_path(relative_path: str) -> Path:
    if not relative_path or "\x00" in relative_path:
        raise ValueError("A valid relative path is required.")

    candidate = (WORKSPACE / relative_path).resolve()

    if candidate != WORKSPACE and WORKSPACE not in candidate.parents:
        raise ValueError("Path is outside the workspace.")

    return candidate


def create_file(relative_path: str, content: str) -> dict[str, Any]:
    target = _safe_workspace_path(relative_path)
    if len(content.encode("utf-8")) > 1_000_000:
        raise ValueError("File exceeds the 1 MB limit.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return {
        "success": True,
        "path": str(target.relative_to(WORKSPACE)),
        "bytes": target.stat().st_size,
    }


def read_file(relative_path: str) -> dict[str, Any]:
    target = _safe_workspace_path(relative_path)

    if not target.is_file():
        raise FileNotFoundError("File does not exist.")

    if target.stat().st_size > 1_000_000:
        raise ValueError("File exceeds the 1 MB read limit.")

    return {
        "path": str(target.relative_to(WORKSPACE)),
        "content": target.read_text(encoding="utf-8"),
    }


def list_files(relative_path: str = ".") -> dict[str, Any]:
    target = _safe_workspace_path(relative_path)

    if not target.is_dir():
        raise NotADirectoryError("Directory does not exist.")

    files = []
    for item in target.rglob("*"):
        if item.is_file():
            try:
                files.append(str(item.relative_to(WORKSPACE)))
            except ValueError:
                continue

        if len(files) >= 500:
            break

    return {"files": files, "count": len(files)}


def _execute_python(code: str) -> dict[str, Any]:
    """
    Runs Python with a timeout and restricted environment.

    IMPORTANT: subprocess isolation and a timeout are not a security sandbox.
    For untrusted code, run this application in a separate hardened container
    or microVM with no network, a non-root user, seccomp/AppArmor, and resource
    limits. Do not expose arbitrary code execution to untrusted users.
    """
    if len(code.encode("utf-8")) > 50_000:
        raise ValueError("Code exceeds the 50 KB limit.")

    with tempfile.TemporaryDirectory(prefix="agent-code-") as temp_dir:
        script = Path(temp_dir) / "main.py"
        script.write_text(code, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }

        try:
            result = __import__("subprocess").run(
                [sys.executable, "-I", str(script)],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=CODE_TIMEOUT,
                check=False,
            )
        except __import__("subprocess").TimeoutExpired:
            return {
                "success": False,
                "error": f"Execution exceeded {CODE_TIMEOUT} seconds.",
            }

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout[-12000:],
            "stderr": result.stderr[-12000:],
            "returncode": result.returncode,
        }


def run_python_code(code: str) -> dict[str, Any]:
    return _execute_python(code)


def _make_clients() -> None:
    for provider, config in PROVIDER_CONFIG.items():
        if config["key"]:
            clients[provider] = AsyncOpenAI(
                api_key=config["key"],
                base_url=config["base_url"],
                timeout=REQUEST_TIMEOUT,
                max_retries=0,
            )


async def discover_models(provider: str, force: bool = False) -> list[str]:
    if provider not in clients:
        return []

    now = time.time()
    if (
        not force
        and model_cache[provider]
        and now - model_cache_updated[provider] < 900
    ):
        return model_cache[provider]

    async with discovery_lock:
        now = time.time()
        if (
            not force
            and model_cache[provider]
            and now - model_cache_updated[provider] < 900
        ):
            return model_cache[provider]

        try:
            response = await clients[provider].models.list()
            discovered = [
                str(model.id)
                for model in response.data
                if getattr(model, "id", None)
            ]

            # Keep priority models first, then discovered models.
            ordered = list(dict.fromkeys(
                PRIORITY_MODELS.get(provider, []) + discovered
            ))

            model_cache[provider] = ordered[:MODEL_CACHE_LIMIT]
            model_cache_updated[provider] = time.time()

        except Exception as exc:
            log.warning("%s model discovery failed: %s", provider, exc)

        return model_cache[provider]


async def discover_all_models() -> dict[str, list[str]]:
    providers = list(PROVIDER_CONFIG)
    results = await asyncio.gather(
        *(discover_models(provider) for provider in providers),
        return_exceptions=True,
    )

    output = {}
    for provider, result in zip(providers, results):
        output[provider] = (
            result if isinstance(result, list) else []
        )

    return output


def is_complex_question(text: str) -> bool:
    value = text.lower()

    patterns = [
        r"\b(architecture|system design|distributed|microservice)\b",
        r"\b(debug|refactor|implement|build|write code|programming)\b",
        r"\b(prove|derive|equation|calculus|algorithm|complexity)\b",
        r"\b(nvidia|nim|nemo|ai-q|model training|fine.?tuning)\b",
        r"\b(database schema|concurrency|asyncio|fastapi)\b",
    ]

    return any(re.search(pattern, value) for pattern in patterns)


def contains_attachment_content(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "input_image",
                ):
                    return True
    return False


def choose_provider(
    user_text: str,
    messages: list[dict[str, Any]],
) -> str:
    if contains_attachment_content(messages):
        return "gemini"

    if is_complex_question(user_text):
        return "nvidia" if NVIDIA_KEY else (
            "gemini" if GEMINI_KEY else "groq"
        )

    return "groq" if GROQ_KEY else (
        "gemini" if GEMINI_KEY else "nvidia"
    )


def choose_temperature(text: str) -> float:
    return 0.2 if is_complex_question(text) else 0.6


def model_candidates(provider: str) -> list[str]:
    priority = PRIORITY_MODELS.get(provider, [])
    discovered = model_cache.get(provider, [])
    return list(dict.fromkeys(priority + discovered))[:MODEL_CACHE_LIMIT]


def is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)

    if status in (400, 401, 403):
        return False

    if status in (404, 408, 409, 413, 429, 500, 502, 503, 504):
        return True

    return any(
        word in str(exc).lower()
        for word in (
            "timeout",
            "rate limit",
            "temporarily unavailable",
            "connection",
            "not found",
            "overloaded",
        )
    )


def make_system_prompt(
    agent: str,
    memory_summary: str,
) -> str:
    profile = AGENT_PROFILES.get(agent, AGENT_PROFILES["codex"])

    memory_text = (
        f"\n\nRelevant persistent memory:\n{memory_summary}"
        if memory_summary
        else ""
    )

    tools_description = """
Available workspace tools are exposed through the backend:
- create_file(path, content)
- read_file(path)
- list_files(path)
- run_python_code(code)

Do not claim to have used a tool unless the backend actually executed it.
Do not claim that code was tested unless execution results are available.
Do not request secrets or expose environment variables.
"""

    return (
        "You are a helpful, accurate AI assistant operating in a multi-agent "
        "FastAPI application. Follow the user's request, be transparent about "
        "uncertainty, and never invent tool results.\n\n"
        f"{profile}\n\n"
        f"{tools_description}"
        f"{memory_text}"
    )


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str | list[dict[str, Any]]


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=50000)
    history: list[ChatMessage] = Field(default_factory=list)
    agent: str = "codex"
    remember: bool = False


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
        return "\n".join(chunks)

    return ""


def normalize_history(
    request: ChatRequest,
    stored_messages: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if stored_messages:
        history = stored_messages
    else:
        history = [
            {"role": message.role, "content": message.content}
            for message in request.history[-MAX_CONTEXT_MESSAGES:]
        ]

    history = history[-MAX_CONTEXT_MESSAGES:]

    # Keep only user/assistant messages and avoid empty entries.
    return [
        item
        for item in history
        if item.get("role") in ("user", "assistant")
        and item.get("content")
    ]


async def stream_from_provider(
    provider: str,
    user_text: str,
    messages: list[dict[str, Any]],
    agent: str,
) -> AsyncIterator[str]:
    if provider not in clients:
        raise RuntimeError(f"{provider} provider is not configured.")

    candidates = model_candidates(provider)
    if not candidates:
        candidates = PRIORITY_MODELS.get(provider, [])

    if not candidates:
        raise RuntimeError(f"No models are available for {provider}.")

    memory_summary = await db_call(_get_memory_summary)
    system_prompt = make_system_prompt(agent, memory_summary)

    payload = [
        {"role": "system", "content": system_prompt},
        *messages,
    ]

    last_error: Exception | None = None

    for model in candidates:
        try:
            config = PROVIDER_CONFIG[provider]

            response = await clients[provider].chat.completions.create(
                model=model,
                messages=payload,
                temperature=choose_temperature(user_text),
                max_tokens=config["max_tokens"],
                stream=True,
            )

            yield json.dumps(
                {
                    "type": "meta",
                    "provider": provider,
                    "model": model,
                }
            ) + "\n"

            async for chunk in response:
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)

                if isinstance(content, str) and content:
                    yield json.dumps(
                        {"type": "token", "content": content}
                    ) + "\n"

            yield json.dumps({"type": "done"}) + "\n"
            return

        except Exception as exc:
            last_error = exc
            log.warning(
                "Provider %s model %s failed: %s",
                provider,
                model,
                exc,
            )

            if not is_retryable_error(exc):
                break

    if last_error:
        raise last_error

    raise RuntimeError("No model completed the request.")


async def create_chat_stream(
    request: ChatRequest,
) -> AsyncIterator[str]:
    conversation_id = (
        request.conversation_id or str(uuid.uuid4())
    )

    try:
        stored = await db_call(_get_messages, conversation_id)
        messages = normalize_history(request, stored)

        user_content: Any = request.message

        messages.append({
            "role": "user",
            "content": user_content,
        })

        # Store the user's message before generation.
        await db_call(
            _save_message,
            conversation_id,
            "user",
            request.message,
        )

        provider = choose_provider(request.message, messages)

        yield json.dumps({
            "type": "conversation",
            "conversation_id": conversation_id,
        }) + "\n"

        # The router is heuristic and local; model generation is streamed.
        # Provider/model fallback occurs if a candidate fails.
        async for event in stream_from_provider(
            provider=provider,
            user_text=request.message,
            messages=messages,
            agent=request.agent,
        ):
            parsed = json.loads(event)

            if parsed.get("type") == "token":
                # Collect the response for persistent conversation history.
                response_parts.append(parsed["content"])

            yield event

        answer = "".join(response_parts)

        if answer:
            await db_call(
                _save_message,
                conversation_id,
                "assistant",
                answer,
            )

        if request.remember and answer:
            await db_call(
                _save_memory,
                "conversation",
                f"User request: {request.message}\nAssistant response: {answer[:2500]}",
            )

    except Exception as exc:
        log.exception("Chat request failed")
        yield json.dumps({
            "type": "error",
            "message": str(exc)[:500],
        }) + "\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    _make_clients()

    # Discovery is best-effort and does not prevent startup.
    try:
        await discover_all_models()
    except Exception:
        log.exception("Initial model discovery failed")

    yield

    for client in clients.values():
        try:
            await client.close()
        except Exception:
            pass


app = FastAPI(
    title="Multi-Agent AI",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "providers": {
            provider: {
                "configured": bool(config["key"]),
                "models_discovered": len(model_cache[provider]),
            }
            for provider, config in PROVIDER_CONFIG.items()
        },
        "workspace": str(WORKSPACE),
    }


@app.get("/api/models")
async def get_models():
    models = await discover_all_models()
    return {
        "models": models,
        "note": (
            "Provider model listings do not establish that every model "
            "is free or available to this API key."
        ),
    }


@app.post("/api/models/refresh")
async def refresh_models():
    results = await asyncio.gather(
        *(
            discover_models(provider, force=True)
            for provider in PROVIDER_CONFIG
        ),
        return_exceptions=True,
    )

    return {
        provider: (
            result if isinstance(result, list) else []
        )
        for provider, result in zip(PROVIDER_CONFIG, results)
    }


@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not any(config["key"] for config in PROVIDER_CONFIG.values()):
        raise HTTPException(
            status_code=503,
            detail="Configure at least one provider API key.",
        )

    if request.agent not in AGENT_PROFILES:
        request.agent = "codex"

    response_parts: list[str] = []

    return StreamingResponse(
        create_chat_stream(request),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    messages = await db_call(_get_messages, conversation_id)
    return {
        "conversation_id": conversation_id,
        "messages": messages,
    }


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    await db_call(_delete_conversation, conversation_id)
    return {"success": True}


@app.get("/api/memory")
async def get_memory():
    return {"memory": await db_call(_get_memory)}


@app.post("/api/memory")
async def add_memory(payload: dict[str, str]):
    category = payload.get("category", "note").strip()
    content = payload.get("content", "").strip()

    if not content:
        raise HTTPException(status_code=400, detail="Content is required.")

    await db_call(_save_memory, category, content)
    return {"success": True}


@app.post("/api/tools/create-file")
async def api_create_file(payload: dict[str, str]):
    try:
        result = await db_call(
            create_file,
            payload.get("path", ""),
            payload.get("content", ""),
        )
        return result
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tools/read-file")
async def api_read_file(payload: dict[str, str]):
    try:
        return await db_call(read_file, payload.get("path", ""))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tools/list-files")
async def api_list_files(path: str = "."):
    try:
        return await db_call(list_files, path)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tools/run-python")
async def api_run_python(payload: dict[str, str]):
    code = payload.get("code", "")
    if not code.strip():
        raise HTTPException(status_code=400, detail="Code is required.")

    result = await db_call(run_python_code, code)
    return result


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = Path(file.filename or "upload").name
    content = await file.read(MAX_UPLOAD_BYTES + 1)

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB.",
        )

    allowed_extensions = {
        ".txt", ".md", ".csv", ".json", ".py", ".js",
        ".ts", ".html", ".css", ".xml", ".yaml", ".yml",
    }

    extension = Path(filename).suffix.lower()
    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type.",
        )

    try:
        text_content = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=415,
            detail="Only UTF-8 text files are supported.",
        )

    return {
        "filename": filename,
        "content": text_content[:100000],
        "truncated": len(text_content) > 100000,
    }


HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<meta name="theme-color" content="#212121">
<title>Multi-Agent AI</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/lib/common.min.js"></script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/styles/github-dark.min.css">
<script src="https://cdn.tailwindcss.com"></script>
<style>
*{box-sizing:border-box}
body{margin:0;background:#212121;color:#ececec;font-family:Inter,ui-sans-serif,system-ui,sans-serif}
button,textarea{font:inherit}
#sidebar{transition:transform .2s ease}
.message{max-width:850px;width:100%;margin:0 auto;padding:22px 22px;line-height:1.7}
.message.user{background:#2b2b2b;border-radius:18px;margin:18px auto;width:fit-content;max-width:min(85%,850px)}
.message.assistant{padding-top:26px;padding-bottom:26px}
#chat{scroll-behavior:smooth}
#composer{background:#303030;border:1px solid #494949;border-radius:24px}
#prompt{resize:none;max-height:200px;outline:none;background:transparent}
pre{overflow-x:auto;padding:16px;border-radius:12px;background:#111!important}
code{font-family:ui-monospace,SFMono-Regular,monospace}
.markdown-content{overflow-wrap:anywhere}
.markdown-content p{margin:10px 0}
.markdown-content ul,.markdown-content ol{padding-left:24px;margin:10px 0}
.markdown-content h1,.markdown-content h2,.markdown-content h3{font-weight:650;margin:20px 0 10px}
.markdown-content table{display:block;overflow-x:auto;border-collapse:collapse}
.markdown-content td,.markdown-content th{border:1px solid #555;padding:8px}
.markdown-content a{color:#8ab4f8;text-decoration:underline}
@media(max-width:640px){
 .message{padding:16px 14px}
 .message.user{max-width:92%}
 #composer-wrap{padding:8px}
}
</style>
</head>
<body class="h-screen overflow-hidden">
<div class="flex h-full">
<aside id="sidebar" class="fixed md:relative z-30 h-full w-72 bg-[#171717] -translate-x-full md:translate-x-0 flex flex-col">
 <div class="p-4 flex justify-between items-center">
  <span class="font-semibold">Multi-Agent AI</span>
  <button id="closeSidebar" class="md:hidden p-2" aria-label="Close sidebar">✕</button>
 </div>
 <div class="px-3">
  <button id="newChat" class="w-full border border-[#444] rounded-xl px-3 py-3 text-left hover:bg-[#292929]">＋ New chat</button>
 </div>
 <div class="p-4 text-xs text-gray-400">Your conversations are stored locally on this server.</div>
 <div class="mt-auto p-4 text-xs text-gray-500">FastAPI · Multi-provider</div>
</aside>
<div id="overlay" class="hidden fixed inset-0 bg-black/60 z-20 md:hidden"></div>
<main class="flex-1 min-w-0 flex flex-col h-full">
 <header class="h-14 shrink-0 flex items-center px-3 gap-3 border-b border-[#333]">
  <button id="openSidebar" class="p-2 rounded-lg hover:bg-[#333]" aria-label="Open sidebar">☰</button>
  <div class="font-medium">AI Assistant</div>
  <div id="status" class="ml-auto text-xs text-gray-400">Connecting…</div>
 </header>
 <section id="chat" class="flex-1 overflow-y-auto">
  <div id="welcome" class="h-full flex flex-col justify-center items-center text-center px-5">
   <div class="text-3xl font-semibold mb-3">What can I help with?</div>
   <p class="text-gray-400 text-sm">Ask a question, explore an idea, or build something.</p>
  </div>
  <div id="messages"></div>
 </section>
 <footer id="composer-wrap" class="shrink-0 w-full max-w-4xl mx-auto p-4">
  <form id="form" class="w-full">
   <div id="composer" class="p-3">
    <textarea id="prompt" rows="1" class="w-full px-2 py-2 text-[15px]" placeholder="Message…" required></textarea>
    <div class="flex justify-between items-center mt-2">
     <div class="flex gap-2 items-center">
      <label class="cursor-pointer text-gray-400 hover:text-white text-sm px-2 py-1">
       ＋ Attach text
       <input id="file" type="file" class="hidden" accept=".txt,.md,.csv,.json,.py,.js,.ts,.html,.css,.xml,.yaml,.yml">
      </label>
      <span id="fileName" class="text-xs text-gray-400"></span>
     </div>
     <button id="send" type="submit" class="bg-white text-black rounded-full w-9 h-9 font-semibold disabled:opacity-40" aria-label="Send">↑</button>
    </div>
   </div>
  </form>
  <p class="text-center text-[11px] text-gray-500 mt-3">AI can make mistakes. Verify important information.</p>
 </footer>
</main>
</div>
<script>
(() => {
"use strict";

const $ = id => document.getElementById(id);
const chat = $("chat");
const messages = $("messages");
const prompt = $("prompt");
const send = $("send");
const status = $("status");

let conversationId = null;
let busy = false;
let attachedText = "";
let renderFrame = 0;
let pendingRender = false;

marked.setOptions({
  gfm: true,
  breaks: true,
  headerIds: false,
  mangle: false
});

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
  })[char]);
}

function renderMarkdown(target, text, completed = false) {
  const html = marked.parse(text || "");
  target.innerHTML = DOMPurify.sanitize(html);

  if (completed) {
    target.querySelectorAll("pre code").forEach(block => {
      try { hljs.highlightElement(block); } catch (_) {}
    });
  }
}

function scheduleRender(target, text, completed = false) {
  if (pendingRender) return;
  pendingRender = true;

  const run = () => {
    pendingRender = false;
    renderMarkdown(target, text, completed);
  };

  if (completed) {
    requestAnimationFrame(run);
  } else {
    clearTimeout(renderFrame);
    renderFrame = setTimeout(() => requestAnimationFrame(run), 100);
  }
}

function addMessage(role, content = "") {
  $("welcome").classList.add("hidden");

  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  if (role === "user") {
    wrapper.textContent = content;
  } else {
    const body = document.createElement("div");
    body.className = "markdown-content";
    wrapper.appendChild(body);
    renderMarkdown(body, content);
  }

  messages.appendChild(wrapper);
  chat.scrollTop = chat.scrollHeight;

  return wrapper;
}

function setBusy(value) {
  busy = value;
  send.disabled = value;
  prompt.disabled = value;
  send.textContent = value ? "…" : "↑";
  status.textContent = value ? "Thinking…" : "Ready";
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    status.textContent = data.status === "ok" ? "Online" : "Unavailable";
  } catch (_) {
    status.textContent = "Offline";
  }
}

async function sendMessage(text) {
  if (busy || !text.trim()) return;

  setBusy(true);
  addMessage("user", text);

  const assistant = addMessage("assistant");
  const body = assistant.querySelector(".markdown-content");

  let answer = "";
  let buffer = "";
  let decoder = new TextDecoder();

  try {
    const history = [];

    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({
        conversation_id: conversationId,
        message: text,
        history,
        agent: "codex"
      })
    });

    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || `HTTP ${response.status}`);
    }

    if (!response.body) throw new Error("Streaming is unavailable.");

    const reader = response.body.getReader();

    while (true) {
      const {value, done} = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, {stream:true});
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;

        let event;
        try { event = JSON.parse(line); }
        catch (_) { continue; }

        if (event.type === "conversation") {
          conversationId = event.conversation_id;
        } else if (event.type === "meta") {
          status.textContent = `${event.provider} · ${event.model}`;
        } else if (event.type === "token") {
          answer += event.content;
          scheduleRender(body, answer, false);
          chat.scrollTop = chat.scrollHeight;
        } else if (event.type === "error") {
          throw new Error(event.message);
        }
      }
    }

    if (buffer.trim()) {
      try {
        const event = JSON.parse(buffer);
        if (event.type === "token") answer += event.content;
        if (event.type === "error") throw new Error(event.message);
      } catch (error) {
        if (error instanceof Error && error.message !== "Unexpected end of JSON input") {
          throw error;
        }
      }
    }

    scheduleRender(body, answer, true);
    status.textContent = "Ready";

  } catch (error) {
    const message = answer
      ? `\n\n**Connection interrupted:** ${error.message}`
      : `**Error:** ${error.message}`;
    answer += message;
    scheduleRender(body, answer, true);
    status.textContent = "Error";
  } finally {
    setBusy(false);
    prompt.focus();
  }
}

$("form").addEventListener("submit", async event => {
  event.preventDefault();

  let text = prompt.value.trim();
  if (attachedText) {
    text += `\n\nAttached file content:\n${attachedText}`;
  }

  if (!text) return;

  prompt.value = "";
  prompt.style.height = "auto";
  attachedText = "";
  $("fileName").textContent = "";

  await sendMessage(text);
});

prompt.addEventListener("input", () => {
  prompt.style.height = "auto";
  prompt.style.height = Math.min(prompt.scrollHeight, 200) + "px";
});

prompt.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !busy) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

$("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;

  $("fileName").textContent = file.name;

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/api/upload", {
      method: "POST",
      body: formData
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Upload failed.");

    attachedText = `Filename: ${data.filename}\n${data.content}`;
    if (data.truncated) attachedText += "\n[File content truncated.]";
  } catch (error) {
    $("fileName").textContent = error.message;
    attachedText = "";
  }
});

function toggleSidebar(open) {
  $("sidebar").classList.toggle("-translate-x-full", !open);
  $("overlay").classList.toggle("hidden", !open);
}

$("openSidebar").addEventListener("click", () => toggleSidebar(true));
$("closeSidebar").addEventListener("click", () => toggleSidebar(false));
$("overlay").addEventListener("click", () => toggleSidebar(false));

$("newChat").addEventListener("click", () => {
  conversationId = null;
  messages.replaceChildren();
  $("welcome").classList.remove("hidden");
  toggleSidebar(false);
  prompt.focus();
});

checkHealth();
setInterval(checkHealth, 30000);

})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(HTML)