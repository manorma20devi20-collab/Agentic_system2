from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("aetheris")

ROOT = Path(__file__).resolve().parent
WORKSPACE = (ROOT / "workspace").resolve()
DATABASE = Path(os.getenv("DATABASE_PATH", str(ROOT / "memory.db")))

WORKSPACE.mkdir(parents=True, exist_ok=True)

MAX_CONTEXT_MESSAGES = 12
MAX_MODELS_PER_PROVIDER = 20
MAX_FILE_BYTES = 1_000_000
MAX_CODE_BYTES = 20_000
MAX_UPLOAD_TEXT = 100_000
MODEL_CACHE_TTL = 900
REQUEST_TIMEOUT = 120.0

PROVIDERS = {
    "nvidia": {
        "key": os.getenv("NVIDIA_API_KEY", "").strip(),
        "base_url": "https://integrate.api.nvidia.com/v1",
        "max_tokens": 16384,
        "priority": [
            "moonshotai/kimi-k3.1-pro",
            "mistralai/mistral-large-4",
        ],
    },
    "gemini": {
        "key": (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        ),
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "max_tokens": 16384,
        "priority": ["gemini-3.8-flash"],
    },
    "groq": {
        "key": os.getenv("GROQ_API_KEY", "").strip(),
        "base_url": "https://api.groq.com/openai/v1",
        "max_tokens": 8192,
        "priority": [
            "openai/gpt-6-os",
            "llama-3.3-70b-versatile",
        ],
    },
}

AGENT_PROFILES = {
    "opencode": (
        "Act as an OpenCode-style software engineering agent. "
        "Plan carefully, inspect requirements, implement maintainable code, "
        "and identify tests."
    ),
    "codex": (
        "Act as a Codex-style coding agent. Prioritize correctness, "
        "precise implementation, small changes, and verifiable tests."
    ),
    "claude_code": (
        "Act as a Claude Code-style repository agent. Reason about project "
        "structure, dependencies, and coherent implementation."
    ),
    "pi": (
        "Act as a concise Pi-style coding agent. Focus on the task and "
        "avoid unnecessary complexity."
    ),
    "openclaw": (
        "Act as an OpenClaw-style orchestration agent. Break work into "
        "safe, verifiable steps and report tool limitations."
    ),
    "hermes": (
        "Act as a Hermes-style persistent-memory agent. Use relevant "
        "conversation memory and avoid unsupported assumptions."
    ),
    "nvidia_research": (
        "Act as an NVIDIA AI-Q and NeMo research tutor. Explain AI platforms, "
        "model architectures, training concepts, and research workflows. "
        "Distinguish established facts from assumptions."
    ),
}

clients: dict[str, AsyncOpenAI] = {}
model_cache: dict[str, list[str]] = {
    name: [] for name in PROVIDERS
}
model_cache_time: dict[str, float] = {
    name: 0.0 for name in PROVIDERS
}
discovery_lock = asyncio.Lock()


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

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
        db.commit()


def save_message_sync(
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


def get_messages_sync(conversation_id: str) -> list[dict[str, str]]:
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


def save_memory_sync(category: str, content: str) -> None:
    with db_connect() as db:
        db.execute(
            """
            INSERT INTO memory(category, content, created_at)
            VALUES (?, ?, ?)
            """,
            (category[:80], content[:4000], time.time()),
        )
        db.commit()


def get_memory_sync() -> list[str]:
    with db_connect() as db:
        rows = db.execute(
            """
            SELECT category, content
            FROM memory
            ORDER BY created_at DESC
            LIMIT 20
            """
        ).fetchall()

    return [
        f"{row['category']}: {row['content']}"
        for row in rows
    ]


def delete_conversation_sync(conversation_id: str) -> None:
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


# ---------------------------------------------------------------------------
# Workspace tools
# ---------------------------------------------------------------------------

def safe_workspace_path(relative_path: str) -> Path:
    if not relative_path or "\x00" in relative_path:
        raise ValueError("A valid relative path is required.")

    candidate = (WORKSPACE / relative_path).resolve()

    if candidate != WORKSPACE and WORKSPACE not in candidate.parents:
        raise ValueError("Path is outside the workspace.")

    return candidate


def create_file(relative_path: str, content: str) -> dict[str, Any]:
    target = safe_workspace_path(relative_path)

    if len(content.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 1 MB limit.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return {
        "success": True,
        "path": str(target.relative_to(WORKSPACE)),
        "bytes": target.stat().st_size,
    }


def read_file(relative_path: str) -> dict[str, Any]:
    target = safe_workspace_path(relative_path)

    if not target.is_file():
        raise FileNotFoundError("File does not exist.")

    if target.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 1 MB read limit.")

    return {
        "path": str(target.relative_to(WORKSPACE)),
        "content": target.read_text(encoding="utf-8"),
    }


def list_files(relative_path: str = ".") -> dict[str, Any]:
    target = safe_workspace_path(relative_path)

    if not target.is_dir():
        raise NotADirectoryError("Directory does not exist.")

    results: list[str] = []

    for item in target.rglob("*"):
        if item.is_file():
            results.append(str(item.relative_to(WORKSPACE)))

        if len(results) >= 500:
            break

    return {"files": results, "count": len(results)}


# A deliberately limited interpreter, not unrestricted Python execution.
# It supports simple calculations, assignments, print(), if, and bounded for
# loops. Imports, attributes, file access, network access, and arbitrary
# function calls are not supported.
class SafePythonInterpreter:
    BINOPS = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }

    CMPOPS = {
        ast.Eq: lambda a, b: a == b,
        ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b,
    }

    FUNCTIONS = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "int": int,
        "float": float,
        "str": str,
        "range": range,
    }

    def __init__(self) -> None:
        self.variables: dict[str, Any] = {}
        self.output: list[str] = []
        self.steps = 0
        self.max_steps = 5000

    def step(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise ValueError("Execution exceeded the step limit.")

    def expression(self, node: ast.AST) -> Any:
        self.step()

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, int, float, bool, type(None))):
                return node.value
            raise ValueError("Unsupported constant.")

        if isinstance(node, ast.Name):
            if node.id not in self.variables:
                raise ValueError(f"Unknown variable: {node.id}")
            return self.variables[node.id]

        if isinstance(node, ast.List):
            return [self.expression(item) for item in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self.expression(item) for item in node.elts)

        if isinstance(node, ast.BinOp):
            operation = self.BINOPS.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported operator.")

            left = self.expression(node.left)
            right = self.expression(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent is too large.")

            result = operation(left, right)

            if isinstance(result, (int, float)) and (
                not math.isfinite(result) or abs(result) > 10**100
            ):
                raise ValueError("Numeric result exceeds the limit.")

            return result

        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand)

            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return +value
            if isinstance(node.op, ast.Not):
                return not value

            raise ValueError("Unsupported unary operator.")

        if isinstance(node, ast.Compare):
            left = self.expression(node.left)

            for operation_node, comparator in zip(
                node.ops,
                node.comparators,
            ):
                operation = self.CMPOPS.get(type(operation_node))
                if operation is None:
                    raise ValueError("Unsupported comparison.")

                right = self.expression(comparator)
                if not operation(left, right):
                    return False
                left = right

            return True

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only approved built-in functions are allowed.")

            function = self.FUNCTIONS.get(node.func.id)
            if function is None and node.func.id != "print":
                raise ValueError("Function is not permitted.")

            args = [self.expression(arg) for arg in node.args]

            if node.func.id == "print":
                self.output.append(" ".join(map(str, args)))
                return None

            return function(*args)

        raise ValueError(
            f"Unsupported expression: {type(node).__name__}"
        )

    def execute_statement(self, node: ast.stmt) -> None:
        self.step()

        if isinstance(node, ast.Assign):
            value = self.expression(node.value)

            for target in node.targets:
                if not isinstance(target, ast.Name):
                    raise ValueError("Only simple variable assignment is allowed.")
                self.variables[target.id] = value
            return

        if isinstance(node, ast.AnnAssign):
            if not isinstance(node.target, ast.Name) or node.value is None:
                raise ValueError("Unsupported annotated assignment.")
            self.variables[node.target.id] = self.expression(node.value)
            return

        if isinstance(node, ast.Expr):
            self.expression(node.value)
            return

        if isinstance(node, ast.If):
            branch = node.body if self.expression(node.test) else node.orelse
            for statement in branch:
                self.execute_statement(statement)
            return

        if isinstance(node, ast.For):
            if not isinstance(node.target, ast.Name):
                raise ValueError("Only simple for-loop variables are allowed.")

            iterable = self.expression(node.iter)

            if not isinstance(iterable, (range, list, tuple, str)):
                raise ValueError("Unsupported loop iterable.")

            if len(iterable) > 1000:
                raise ValueError("Loop exceeds the iteration limit.")

            for value in iterable:
                self.variables[node.target.id] = value
                for statement in node.body:
                    self.execute_statement(statement)

            for statement in node.orelse:
                self.execute_statement(statement)
            return

        if isinstance(node, ast.Pass):
            return

        raise ValueError(
            f"Unsupported statement: {type(node).__name__}"
        )

    def run(self, source: str) -> dict[str, Any]:
        if len(source.encode("utf-8")) > MAX_CODE_BYTES:
            raise ValueError("Code exceeds the 20 KB limit.")

        tree = ast.parse(source, mode="exec")

        for statement in tree.body:
            self.execute_statement(statement)

        return {
            "success": True,
            "stdout": "\n".join(self.output),
            "variables": self.variables,
            "steps": self.steps,
        }


def run_python_code(source: str) -> dict[str, Any]:
    interpreter = SafePythonInterpreter()
    return interpreter.run(source)


# ---------------------------------------------------------------------------
# Provider clients and model discovery
# ---------------------------------------------------------------------------

def initialize_clients() -> None:
    for provider, config in PROVIDERS.items():
        if config["key"]:
            clients[provider] = AsyncOpenAI(
                api_key=config["key"],
                base_url=config["base_url"],
                timeout=REQUEST_TIMEOUT,
                max_retries=0,
            )


async def discover_models(
    provider: str,
    force: bool = False,
) -> list[str]:
    if provider not in clients:
        return []

    now = time.time()

    if (
        not force
        and model_cache[provider]
        and now - model_cache_time[provider] < MODEL_CACHE_TTL
    ):
        return model_cache[provider]

    async with discovery_lock:
        now = time.time()

        if (
            not force
            and model_cache[provider]
            and now - model_cache_time[provider] < MODEL_CACHE_TTL
        ):
            return model_cache[provider]

        try:
            response = await clients[provider].models.list()
            discovered = [
                str(model.id)
                for model in response.data
                if getattr(model, "id", None)
            ]

            priority = PROVIDERS[provider]["priority"]
            ordered = list(dict.fromkeys(priority + discovered))

            model_cache[provider] = ordered[:MAX_MODELS_PER_PROVIDER]
            model_cache_time[provider] = time.time()

        except Exception as exc:
            logger.warning(
                "Model discovery failed for %s: %s",
                provider,
                exc,
            )

        return model_cache[provider]


async def discover_all_models() -> dict[str, list[str]]:
    provider_names = list(PROVIDERS)

    results = await asyncio.gather(
        *(discover_models(name) for name in provider_names),
        return_exceptions=True,
    )

    output: dict[str, list[str]] = {}

    for name, result in zip(provider_names, results):
        output[name] = result if isinstance(result, list) else []

    return output


def get_model_candidates(provider: str) -> list[str]:
    priority = PROVIDERS[provider]["priority"]
    discovered = model_cache.get(provider, [])

    return list(dict.fromkeys(priority + discovered))[:MAX_MODELS_PER_PROVIDER]


def retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)

    if status in (400, 401, 403):
        return False

    if status in (404, 408, 409, 413, 429, 500, 502, 503, 504):
        return True

    text = str(exc).lower()

    return any(
        marker in text
        for marker in (
            "timeout",
            "rate limit",
            "temporarily unavailable",
            "connection",
            "not found",
            "overloaded",
        )
    )


# ---------------------------------------------------------------------------
# AI judge and agent selection
# ---------------------------------------------------------------------------

COMPLEX_PATTERNS = [
    r"\b(architecture|system design|distributed system)\b",
    r"\b(debug|refactor|implement|programming|write code)\b",
    r"\b(algorithm|complexity|calculus|equation|proof|derive)\b",
    r"\b(nvidia|nim|nemo|ai-q|model training|fine.?tuning)\b",
    r"\b(database schema|concurrency|asyncio|fastapi)\b",
    r"\b(large codebase|multi.?agent|production system)\b",
]

RESEARCH_PATTERNS = [
    r"\b(nvidia|nim|nemo|ai-q|cuda|tensor|model training)\b",
    r"\b(research paper|course tutor|neural architecture)\b",
]

CREATIVE_PATTERNS = [
    r"\b(story|poem|creative|brainstorm|imagine|design a brand)\b",
]


def is_complex(text: str) -> bool:
    value = text.lower()
    return any(re.search(pattern, value) for pattern in COMPLEX_PATTERNS)


def choose_agent(text: str) -> str:
    value = text.lower()

    if any(re.search(pattern, value) for pattern in RESEARCH_PATTERNS):
        return "nvidia_research"

    if any(word in value for word in ("debug", "refactor", "repository")):
        return "claude_code"

    if any(word in value for word in ("tool", "workflow", "orchestrate")):
        return "openclaw"

    if "memory" in value or "remember" in value:
        return "hermes"

    if is_complex(text):
        return "codex"

    return "pi"


def choose_provider(text: str, has_attachment: bool = False) -> str:
    if has_attachment and "gemini" in clients:
        return "gemini"

    if is_complex(text):
        for candidate in ("nvidia", "gemini", "groq"):
            if candidate in clients:
                return candidate

    for candidate in ("groq", "gemini", "nvidia"):
        if candidate in clients:
            return candidate

    raise RuntimeError("No provider API key is configured.")


def choose_temperature(text: str) -> float:
    if is_complex(text):
        return 0.2

    if any(re.search(pattern, text.lower()) for pattern in CREATIVE_PATTERNS):
        return 0.6

    return 0.6


def build_system_prompt(agent: str, memory: list[str]) -> str:
    profile = AGENT_PROFILES.get(agent, AGENT_PROFILES["codex"])

    memory_section = ""
    if memory:
        memory_section = (
            "\n\nRelevant persistent memory:\n"
            + "\n".join(memory[:20])
        )

    tools_section = """
Workspace tools are available through dedicated backend endpoints:
- create_file(path, content)
- read_file(path)
- list_files(path)
- run_python_code(code)

Do not claim to have called a tool unless it was actually called.
Do not claim that code passed tests unless test results are available.
The Python tool is intentionally restricted and is not a full Python runtime.
Never ask for API keys, passwords, or other secrets.
"""

    return (
        "You are Aetheris AI, a helpful and technically precise assistant.\n"
        f"{profile}\n"
        f"{tools_section}"
        f"{memory_section}"
    )


# ---------------------------------------------------------------------------
# API schemas and streaming
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=50000)
    remember: bool = False
    attachment_text: str | None = Field(default=None, max_length=MAX_UPLOAD_TEXT)


def ndjson(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


async def stream_provider(
    provider: str,
    messages: list[dict[str, Any]],
    temperature: float,
) -> AsyncIterator[str]:
    candidates = get_model_candidates(provider)

    if not candidates:
        raise RuntimeError(f"No models discovered for {provider}.")

    last_error: Exception | None = None

    for model in candidates:
        try:
            response = await clients[provider].chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=PROVIDERS[provider]["max_tokens"],
                stream=True,
            )

            yield ndjson({
                "type": "meta",
                "provider": provider,
                "model": model,
            })

            async for chunk in response:
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)

                if isinstance(content, str) and content:
                    yield ndjson({
                        "type": "token",
                        "content": content,
                    })

            yield ndjson({"type": "done"})
            return

        except Exception as exc:
            last_error = exc
            logger.warning(
                "%s model %s failed: %s",
                provider,
                model,
                exc,
            )

            if not retryable_error(exc):
                break

    if last_error is not None:
        raise last_error

    raise RuntimeError("No model completed the request.")


async def chat_stream(request: ChatRequest) -> AsyncIterator[str]:
    conversation_id = request.conversation_id or str(uuid.uuid4())
    answer_parts: list[str] = []

    try:
        # Retrieve database context and memory concurrently.
        stored_messages, memory = await asyncio.gather(
            asyncio.to_thread(get_messages_sync, conversation_id),
            asyncio.to_thread(get_memory_sync),
        )

        history = stored_messages[-MAX_CONTEXT_MESSAGES:]

        user_text = request.message.strip()

        if request.attachment_text:
            user_text += (
                "\n\nAttached text:\n"
                + request.attachment_text[:MAX_UPLOAD_TEXT]
            )

        await asyncio.to_thread(
            save_message_sync,
            conversation_id,
            "user",
            user_text,
        )

        agent = choose_agent(request.message)
        provider = choose_provider(
            request.message,
            bool(request.attachment_text),
        )

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(agent, memory),
            },
            *history,
            {
                "role": "user",
                "content": user_text,
            },
        ]

        yield ndjson({
            "type": "conversation",
            "conversation_id": conversation_id,
            "agent": agent,
        })

        yield ndjson({
            "type": "routing",
            "provider": provider,
            "agent": agent,
        })

        async for event_text in stream_provider(
            provider,
            messages,
            choose_temperature(request.message),
        ):
            event = json.loads(event_text)

            if event.get("type") == "token":
                answer_parts.append(event["content"])

            yield event_text

        answer = "".join(answer_parts)

        if answer:
            await asyncio.to_thread(
                save_message_sync,
                conversation_id,
                "assistant",
                answer,
            )

            if request.remember:
                await asyncio.to_thread(
                    save_memory_sync,
                    "conversation",
                    (
                        f"User: {request.message[:1000]}\n"
                        f"Assistant: {answer[:2500]}"
                    ),
                )

    except asyncio.CancelledError:
        raise

    except Exception as exc:
        logger.exception("Chat stream failed")
        yield ndjson({
            "type": "error",
            "message": str(exc)[:500],
        })


# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    initialize_database()
    initialize_clients()

    try:
        await discover_all_models()
    except Exception:
        logger.exception("Initial model discovery failed")

    yield

    for client in clients.values():
        try:
            await client.close()
        except Exception:
            logger.exception("Error closing provider client")


app = FastAPI(
    title="Aetheris AI",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/api/status")
async def api_status():
    return {
        "status": "ok",
        "providers": {
            name: {
                "configured": bool(config["key"]),
                "discovered_models": len(model_cache[name]),
            }
            for name, config in PROVIDERS.items()
        },
    }


@app.get("/api/models")
async def api_models():
    return {
        "models": await discover_all_models(),
        "note": (
            "Model discovery does not guarantee that a model is free, "
            "enabled for this API key, or currently available."
        ),
    }


@app.post("/api/models/refresh")
async def refresh_models():
    names = list(PROVIDERS)

    results = await asyncio.gather(
        *(discover_models(name, force=True) for name in names),
        return_exceptions=True,
    )

    return {
        name: result if isinstance(result, list) else []
        for name, result in zip(names, results)
    }


@app.post("/api/chat")
async def api_chat(request: ChatRequest):
    if not clients:
        raise HTTPException(
            status_code=503,
            detail="Configure at least one provider API key.",
        )

    return StreamingResponse(
        chat_stream(request),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/conversations/{conversation_id}")
async def api_get_conversation(conversation_id: str):
    messages = await asyncio.to_thread(
        get_messages_sync,
        conversation_id,
    )
    return {
        "conversation_id": conversation_id,
        "messages": messages,
    }


@app.delete("/api/conversations/{conversation_id}")
async def api_delete_conversation(conversation_id: str):
    await asyncio.to_thread(
        delete_conversation_sync,
        conversation_id,
    )
    return {"success": True}


@app.get("/api/memory")
async def api_get_memory():
    return {
        "memory": await asyncio.to_thread(get_memory_sync),
    }


@app.post("/api/memory")
async def api_add_memory(payload: dict[str, str]):
    category = payload.get("category", "note").strip()
    content = payload.get("content", "").strip()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Memory content is required.",
        )

    await asyncio.to_thread(
        save_memory_sync,
        category,
        content,
    )

    return {"success": True}


@app.post("/api/tools/create-file")
async def api_create_file(payload: dict[str, str]):
    try:
        return await asyncio.to_thread(
            create_file,
            payload.get("path", ""),
            payload.get("content", ""),
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tools/read-file")
async def api_read_file(payload: dict[str, str]):
    try:
        return await asyncio.to_thread(
            read_file,
            payload.get("path", ""),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tools/list-files")
async def api_list_files(path: str = "."):
    try:
        return await asyncio.to_thread(list_files, path)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tools/run-python")
async def api_run_python(payload: dict[str, str]):
    source = payload.get("code", "")

    if not source.strip():
        raise HTTPException(
            status_code=400,
            detail="Python code is required.",
        )

    try:
        return await asyncio.to_thread(run_python_code, source)
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(HTML)


# ---------------------------------------------------------------------------
# Embedded Aetheris AI interface
# ---------------------------------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#090B10">
<title>Aetheris AI</title>

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/lib/common.min.js"></script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/styles/github-dark.min.css">

<style>
:root {
  color-scheme: dark;
  --bg: #090B10;
  --panel: rgba(255,255,255,.035);
  --panel-hover: rgba(255,255,255,.065);
  --border: rgba(255,255,255,.085);
  --muted: #858b9a;
  --text: #eef1f7;
  --cyan: #00F5D4;
  --violet: #7B2CBF;
}

* { box-sizing: border-box; }

html, body {
  height: 100%;
  margin: 0;
}

body {
  color: var(--text);
  background:
    radial-gradient(ellipse at 15% 0%, rgba(0,245,212,.09), transparent 34%),
    radial-gradient(ellipse at 90% 10%, rgba(123,44,191,.13), transparent 35%),
    var(--bg);
  font-family: Inter, system-ui, sans-serif;
  overflow: hidden;
}

button, textarea {
  font: inherit;
}

button {
  color: inherit;
  cursor: pointer;
}

.app {
  display: flex;
  width: 100%;
  height: 100%;
}

.glass {
  background: var(--panel);
  border: 1px solid var(--border);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
}

.sidebar {
  z-index: 30;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
  width: 285px;
  height: 100%;
  background: rgba(10,12,19,.93);
  border-right: 1px solid var(--border);
  transition: transform .24s ease;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 22px 20px;
}

.brand-name {
  font-weight: 700;
  font-size: 16px;
  letter-spacing: -.4px;
}

.brand-subtitle {
  color: var(--muted);
  font-size: 10px;
  margin-top: 3px;
  letter-spacing: 1.8px;
  text-transform: uppercase;
}

.logo {
  width: 38px;
  height: 38px;
  flex-shrink: 0;
  filter: drop-shadow(0 0 9px rgba(0,245,212,.28));
}

.new-chat {
  margin: 8px 14px 18px;
  padding: 12px 14px;
  text-align: left;
  border-radius: 13px;
  border: 1px solid var(--border);
  background: rgba(255,255,255,.035);
  transition: .2s;
}

.new-chat:hover, .history-item:hover {
  background: var(--panel-hover);
  border-color: rgba(0,245,212,.25);
}

.section-label {
  padding: 12px 19px 8px;
  color: var(--muted);
  font-size: 10px;
  letter-spacing: 1.6px;
  text-transform: uppercase;
}

.history {
  flex: 1;
  overflow-y: auto;
  padding: 0 10px;
}

.history-item {
  width: 100%;
  overflow: hidden;
  padding: 11px 12px;
  margin: 3px 0;
  border: 1px solid transparent;
  border-radius: 10px;
  background: transparent;
  text-align: left;
  color: #b7bdc9;
  font-size: 12px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.sidebar-bottom {
  padding: 16px;
  color: var(--muted);
  font-size: 11px;
  border-top: 1px solid var(--border);
}

.main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  flex: 1;
  height: 100%;
}

.topbar {
  height: 67px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 0 22px;
  border-bottom: 1px solid var(--border);
  background: rgba(9,11,16,.5);
  backdrop-filter: blur(16px);
}

.icon-button {
  display: grid;
  place-items: center;
  width: 38px;
  height: 38px;
  border: 1px solid transparent;
  border-radius: 11px;
  background: transparent;
  color: #b5bdc9;
  font-size: 19px;
}

.icon-button:hover {
  background: var(--panel-hover);
  border-color: var(--border);
}

.header-title {
  font-size: 14px;
  font-weight: 600;
  letter-spacing: -.2px;
}

.online {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-left: auto;
  color: var(--muted);
  font-size: 11px;
}

.online-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--cyan);
  box-shadow: 0 0 10px var(--cyan);
}

.chat {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  scroll-behavior: smooth;
  scrollbar-width: thin;
  scrollbar-color: #303747 transparent;
}

.welcome {
  display: flex;
  min-height: 100%;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 30px 20px 60px;
  text-align: center;
}

.welcome-logo {
  width: 84px;
  height: 84px;
  margin-bottom: 25px;
  filter: drop-shadow(0 0 25px rgba(0,245,212,.22));
}

.welcome h1 {
  margin: 0;
  font-size: clamp(27px, 4vw, 43px);
  font-weight: 600;
  letter-spacing: -1.7px;
}

.gradient-text {
  background: linear-gradient(100deg, var(--cyan), #b78aff 75%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.welcome p {
  margin: 14px 0 0;
  max-width: 430px;
  color: var(--muted);
  line-height: 1.7;
  font-size: 13px;
}

.suggestions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  width: min(620px, 100%);
  margin-top: 35px;
}

.suggestion {
  min-height: 76px;
  padding: 14px;
  text-align: left;
  border-radius: 14px;
  border: 1px solid var(--border);
  background: rgba(255,255,255,.025);
  transition: .2s;
}

.suggestion:hover {
  background: var(--panel-hover);
  border-color: rgba(0,245,212,.3);
  transform: translateY(-2px);
}

.suggestion strong {
  display: block;
  font-size: 12px;
  font-weight: 600;
}

.suggestion span {
  display: block;
  margin-top: 7px;
  color: var(--muted);
  font-size: 10px;
}

.messages {
  width: min(900px, 100%);
  margin: 0 auto;
  padding: 20px 22px 35px;
}

.message {
  margin: 20px 0;
  line-height: 1.75;
  overflow-wrap: anywhere;
}

.message.user {
  width: fit-content;
  max-width: 88%;
  margin-left: auto;
  padding: 13px 17px;
  border: 1px solid var(--border);
  border-radius: 17px 17px 4px 17px;
  background: rgba(255,255,255,.065);
  white-space: pre-wrap;
  font-size: 13px;
}

.message.assistant {
  padding: 5px 2px 17px;
  font-size: 13px;
}

.message-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
  color: var(--muted);
  font-size: 10px;
}

.message-meta-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--cyan);
}

.markdown-content p {
  margin: 10px 0;
}

.markdown-content h1,
.markdown-content h2,
.markdown-content h3 {
  margin: 22px 0 10px;
  font-weight: 600;
  letter-spacing: -.3px;
}

.markdown-content ul,
.markdown-content ol {
  padding-left: 24px;
}

.markdown-content li {
  margin: 5px 0;
}

.markdown-content a {
  color: #79d9ff;
}

.markdown-content pre {
  overflow-x: auto;
  padding: 16px;
  border: 1px solid var(--border);
  border-radius: 13px;
  background: #080a10 !important;
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  line-height: 1.65;
}

.markdown-content code {
  font-family: "JetBrains Mono", monospace;
  font-size: .92em;
}

.markdown-content :not(pre) > code {
  padding: 2px 5px;
  border-radius: 5px;
  background: rgba(255,255,255,.08);
}

.markdown-content table {
  display: block;
  overflow-x: auto;
  border-collapse: collapse;
}

.markdown-content th,
.markdown-content td {
  padding: 8px 11px;
  border: 1px solid var(--border);
}

.composer-area {
  flex-shrink: 0;
  width: min(900px, 100%);
  margin: 0 auto;
  padding: 12px 22px 18px;
}

.composer {
  position: relative;
  padding: 13px 15px 10px;
  border: 1px solid rgba(255,255,255,.13);
  border-radius: 22px;
  background:
    linear-gradient(#10131b,#10131b) padding-box,
    linear-gradient(110deg,rgba(0,245,212,.4),rgba(123,44,191,.45)) border-box;
  box-shadow: 0 12px 45px rgba(0,0,0,.2);
  transition: box-shadow .2s;
}

.composer:focus-within {
  box-shadow: 0 0 0 3px rgba(0,245,212,.07), 0 12px 45px rgba(0,0,0,.3);
}

.prompt {
  display: block;
  width: 100%;
  max-height: 190px;
  min-height: 30px;
  resize: none;
  outline: none;
  border: 0;
  background: transparent;
  color: var(--text);
  font-size: 13px;
  line-height: 1.6;
}

.prompt::placeholder {
  color: #737b8a;
}

.composer-tools {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 8px;
}

.attach {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--muted);
  font-size: 11px;
  cursor: pointer;
}

.attach:hover {
  color: var(--cyan);
}

.send {
  width: 35px;
  height: 35px;
  border: 0;
  border-radius: 50%;
  background: linear-gradient(135deg,var(--cyan),#8b5cf6);
  color: #071014;
  font-size: 18px;
  font-weight: 700;
  transition: .2s;
}

.send:hover {
  transform: translateY(-2px);
  box-shadow: 0 0 18px rgba(0,245,212,.25);
}

.send:disabled {
  opacity: .45;
  cursor: not-allowed;
  transform: none;
}

.disclaimer {
  padding-top: 10px;
  text-align: center;
  color: #626b7a;
  font-size: 9px;
}

.overlay {
  display: none;
}

.hidden {
  display: none !important;
}

@media(max-width:760px) {
  .sidebar {
    position: fixed;
    left: 0;
    top: 0;
    transform: translateX(-100%);
    box-shadow: 20px 0 60px rgba(0,0,0,.4);
  }

  .sidebar.open {
    transform: translateX(0);
  }

  .overlay.visible {
    display: block;
    position: fixed;
    inset: 0;
    z-index: 20;
    background: rgba(0,0,0,.62);
    backdrop-filter: blur(3px);
  }

  .topbar {
    height: 58px;
    padding: 0 12px;
  }

  .messages {
    padding: 12px 15px 25px;
  }

  .composer-area {
    padding: 9px 10px 12px;
  }

  .welcome {
    padding-bottom: 35px;
  }

  .suggestions {
    grid-template-columns: 1fr;
    max-width: 390px;
    margin-top: 25px;
  }
}

@media(prefers-reduced-motion:reduce) {
  *, *::before, *::after {
    scroll-behavior: auto !important;
    transition-duration: .01ms !important;
  }
}
</style>
</head>

<body>
<div class="app">

  <aside id="sidebar" class="sidebar">
    <div class="brand">
      <svg class="logo" viewBox="0 0 100 100" fill="none"
           xmlns="http://www.w3.org/2000/svg" aria-label="Aetheris logo">
        <defs>
          <linearGradient id="prism" x1="15" y1="10" x2="85" y2="90"
                          gradientUnits="userSpaceOnUse">
            <stop stop-color="#00F5D4"/>
            <stop offset="1" stop-color="#7B2CBF"/>
          </linearGradient>
          <linearGradient id="face" x1="20" y1="20" x2="80" y2="80"
                          gradientUnits="userSpaceOnUse">
            <stop stop-color="#00F5D4" stop-opacity=".9"/>
            <stop offset="1" stop-color="#7B2CBF" stop-opacity=".85"/>
          </linearGradient>
        </defs>
        <path d="M50 7 88 29 88 71 50 93 12 71 12 29 50 7Z"
              stroke="url(#prism)" stroke-width="2" opacity=".65"/>
        <path d="M50 15 78 31 50 47 22 31 50 15Z"
              fill="url(#face)" fill-opacity=".9"/>
        <path d="M22 31 50 47 50 81 22 65 22 31Z"
              fill="#00F5D4" fill-opacity=".28"
              stroke="#00F5D4" stroke-opacity=".9"/>
        <path d="M78 31 50 47 50 81 78 65 78 31Z"
              fill="#7B2CBF" fill-opacity=".38"
              stroke="#A77BFF" stroke-opacity=".9"/>
        <path d="M50 47V81" stroke="#E7FFFF" stroke-opacity=".8"/>
        <path d="M22 31 50 15 78 31" stroke="#E7FFFF" stroke-opacity=".65"/>
        <circle cx="50" cy="47" r="3" fill="#E9FFFF"/>
      </svg>
      <div>
        <div class="brand-name">Aetheris AI</div>
        <div class="brand-subtitle">Intelligence, evolved</div>
      </div>
      <button id="closeSidebar" class="icon-button" style="margin-left:auto"
              aria-label="Close sidebar">✕</button>
    </div>

    <button id="newChat" class="new-chat">＋ &nbsp; New conversation</button>

    <div class="section-label">Recent conversations</div>
    <div id="history" class="history"></div>

    <div class="sidebar-bottom">
      <span style="color:#00F5D4">●</span>
      &nbsp; Aetheris systems online
    </div>
  </aside>

  <div id="overlay" class="overlay"></div>

  <main class="main">
    <header class="topbar">
      <button id="openSidebar" class="icon-button"
              aria-label="Open sidebar">☰</button>
      <div class="header-title">Aetheris AI</div>
      <div class="online">
        <span id="onlineDot" class="online-dot"></span>
        <span id="status">Connecting</span>
      </div>
    </header>

    <section id="chat" class="chat">
      <div id="welcome" class="welcome">
        <svg class="welcome-logo" viewBox="0 0 100 100" fill="none"
             xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="welcomePrism" x1="15" y1="10" x2="85" y2="90">
              <stop stop-color="#00F5D4"/>
              <stop offset="1" stop-color="#7B2CBF"/>
            </linearGradient>
          </defs>
          <path d="M50 7 88 29 88 71 50 93 12 71 12 29 50 7Z"
                stroke="url(#welcomePrism)" stroke-width="2"/>
          <path d="M50 15 78 31 50 47 22 31 50 15Z"
                fill="#00F5D4" fill-opacity=".8"/>
          <path d="M22 31 50 47 50 81 22 65Z"
                fill="#00F5D4" fill-opacity=".25"
                stroke="#00F5D4"/>
          <path d="M78 31 50 47 50 81 78 65Z"
                fill="#7B2CBF" fill-opacity=".4"
                stroke="#A77BFF"/>
          <path d="M50 47V81" stroke="#fff"/>
        </svg>

        <h1>Think beyond <span class="gradient-text">limits.</span></h1>
        <p>
          Meet Aetheris AI. One intelligent workspace for ideas,
          research, engineering, and everything in between.
        </p>

        <div class="suggestions">
          <button class="suggestion" data-prompt="Design a scalable multi-agent AI architecture.">
            <strong>Build something ambitious</strong>
            <span>Design a multi-agent architecture</span>
          </button>
          <button class="suggestion" data-prompt="Explain how NVIDIA NIM and NeMo fit into an AI application.">
            <strong>Explore AI systems</strong>
            <span>Understand NVIDIA AI platforms</span>
          </button>
          <button class="suggestion" data-prompt="Help me debug and improve a Python FastAPI application.">
            <strong>Engineer with precision</strong>
            <span>Debug and improve Python code</span>
          </button>
          <button class="suggestion" data-prompt="Give me a creative idea for a useful software project.">
            <strong>Discover a new idea</strong>
            <span>Brainstorm a software project</span>
          </button>
        </div>
      </div>

      <div id="messages" class="messages"></div>
    </section>

    <footer class="composer-area">
      <form id="chatForm">
        <div class="composer">
          <textarea id="prompt" class="prompt" rows="1"
                    placeholder="Ask Aetheris anything…"
                    aria-label="Message Aetheris"></textarea>

          <div class="composer-tools">
            <label class="attach">
              <span>＋ Attach text</span>
              <input id="file" type="file" hidden
                     accept=".txt,.md,.csv,.json,.py,.js,.ts,.html,.css,.xml,.yaml,.yml">
            </label>
            <span id="fileName" style="font-size:10px;color:#858b9a"></span>
            <button id="send" class="send" type="submit"
                    aria-label="Send message">↑</button>
          </div>
        </div>
      </form>
      <div class="disclaimer">
        Aetheris AI can make mistakes. Verify important information.
      </div>
    </footer>
  </main>
</div>

<script>
(() => {
  "use strict";

  const $ = id => document.getElementById(id);

  const sidebar = $("sidebar");
  const overlay = $("overlay");
  const chat = $("chat");
  const messages = $("messages");
  const prompt = $("prompt");
  const send = $("send");
  const status = $("status");
  const fileInput = $("file");

  let conversationId = null;
  let busy = false;
  let attachmentText = "";
  let renderTimer = null;
  let lastRenderAt = 0;
  let activeAssistantBody = null;
  let activeAnswer = "";

  marked.setOptions({
    gfm: true,
    breaks: true,
    headerIds: false,
    mangle: false
  });

  function openSidebar() {
    sidebar.classList.add("open");
    overlay.classList.add("visible");
  }

  function closeSidebar() {
    sidebar.classList.remove("open");
    overlay.classList.remove("visible");
  }

  $("openSidebar").addEventListener("click", openSidebar);
  $("closeSidebar").addEventListener("click", closeSidebar);
  overlay.addEventListener("click", closeSidebar);

  function scrollToBottom() {
    chat.scrollTop = chat.scrollHeight;
  }

  function setBusy(value) {
    busy = value;
    send.disabled = value;
    prompt.disabled = value;
    send.textContent = value ? "…" : "↑";
    status.textContent = value ? "Thinking" : "Online";
  }

  function renderMarkdown(target, text, highlight = false) {
    const html = marked.parse(text || "");
    target.innerHTML = DOMPurify.sanitize(html);

    if (highlight) {
      target.querySelectorAll("pre code").forEach(block => {
        try {
          hljs.highlightElement(block);
        } catch (_) {}
      });
    }
  }

  function scheduleRender(target, text, complete = false) {
    if (!target) return;

    if (complete) {
      if (renderTimer !== null) {
        clearTimeout(renderTimer);
        renderTimer = null;
      }

      requestAnimationFrame(() => {
        renderMarkdown(target, text, true);
        lastRenderAt = performance.now();
        scrollToBottom();
      });
      return;
    }

    const now = performance.now();
    const delay = Math.max(0, 100 - (now - lastRenderAt));

    if (renderTimer !== null) return;

    renderTimer = setTimeout(() => {
      renderTimer = null;

      requestAnimationFrame(() => {
        renderMarkdown(target, text, false);
        lastRenderAt = performance.now();
        scrollToBottom();
      });
    }, delay);
  }

  function addUserMessage(text) {
    $("welcome").classList.add("hidden");

    const element = document.createElement("div");
    element.className = "message user";
    element.textContent = text;

    messages.appendChild(element);
    scrollToBottom();
  }

  function addAssistantMessage() {
    $("welcome").classList.add("hidden");

    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const dot = document.createElement("span");
    dot.className = "message-meta-dot";

    const label = document.createElement("span");
    label.textContent = "Aetheris AI";

    meta.append(dot, label);

    const body = document.createElement("div");
    body.className = "markdown-content";

    wrapper.append(meta, body);
    messages.appendChild(wrapper);

    scrollToBottom();

    return {wrapper, body, label};
  }

  async function loadHistory() {
    const history = $("history");
    history.replaceChildren();

    // Conversations are intentionally not listed from an unbounded query.
    // The API exposes individual conversation retrieval by ID.
  }

  async function sendMessage(text) {
    if (busy || !text.trim()) return;

    const submittedText = text.trim();
    setBusy(true);

    addUserMessage(submittedText);

    const assistant = addAssistantMessage();
    activeAssistantBody = assistant.body;
    activeAnswer = "";

    const requestBody = {
      conversation_id: conversationId,
      message: submittedText,
      attachment_text: attachmentText || null,
      remember: false
    };

    attachmentText = "";
    $("fileName").textContent = "";
    fileInput.value = "";

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(requestBody)
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText || `HTTP ${response.status}`);
      }

      if (!response.body) {
        throw new Error("Streaming response is unavailable.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const result = await reader.read();

        if (result.done) break;

        buffer += decoder.decode(result.value, {stream: true});

        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.trim()) continue;

          let event;

          try {
            event = JSON.parse(line);
          } catch (_) {
            continue;
          }

          if (event.type === "conversation") {
            conversationId = event.conversation_id;
          } else if (event.type === "routing") {
            assistant.label.textContent =
              `Aetheris AI · ${event.agent}`;
          } else if (event.type === "meta") {
            assistant.label.textContent =
              `Aetheris AI · ${event.provider}`;
          } else if (event.type === "token") {
            activeAnswer += event.content;
            scheduleRender(activeAssistantBody, activeAnswer);
          } else if (event.type === "error") {
            throw new Error(event.message || "Generation failed.");
          }
        }
      }

      buffer += decoder.decode();

      if (buffer.trim()) {
        try {
          const event = JSON.parse(buffer);

          if (event.type === "token") {
            activeAnswer += event.content;
          } else if (event.type === "error") {
            throw new Error(event.message || "Generation failed.");
          }
        } catch (error) {
          if (error instanceof Error &&
              error.message !== "Unexpected end of JSON input") {
            throw error;
          }
        }
      }

      scheduleRender(activeAssistantBody, activeAnswer, true);

    } catch (error) {
      const errorMessage = activeAnswer
        ? `\n\n**Stream interrupted:** ${error.message}`
        : `**Error:** ${error.message}`;

      activeAnswer += errorMessage;
      scheduleRender(activeAssistantBody, activeAnswer, true);
      status.textContent = "Connection error";

    } finally {
      setBusy(false);
      prompt.focus();
    }
  }

  $("chatForm").addEventListener("submit", event => {
    event.preventDefault();

    let text = prompt.value.trim();

    if (attachmentText) {
      text += "\n\nAttached file:\n" + attachmentText;
    }

    if (!text) return;

    prompt.value = "";
    prompt.style.height = "auto";

    sendMessage(text);
  });

  prompt.addEventListener("input", () => {
    prompt.style.height = "auto";
    prompt.style.height =
      Math.min(prompt.scrollHeight, 190) + "px";
  });

  prompt.addEventListener("keydown", event => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.isComposing
    ) {
      event.preventDefault();
      $("chatForm").requestSubmit();
    }
  });

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];

    if (!file) return;

    $("fileName").textContent = file.name;

    if (file.size > 1_000_000) {
      $("fileName").textContent = "File is too large";
      fileInput.value = "";
      return;
    }

    try {
      attachmentText = await file.text();

      if (attachmentText.length > 100000) {
        attachmentText = attachmentText.slice(0, 100000);
      }

      $("fileName").textContent = file.name;
    } catch (_) {
      attachmentText = "";
      $("fileName").textContent = "Could not read file";
    }
  });

  $("newChat").addEventListener("click", () => {
    conversationId = null;
    messages.replaceChildren();
    $("welcome").classList.remove("hidden");
    closeSidebar();
    prompt.focus();
  });

  document.querySelectorAll("[data-prompt]").forEach(button => {
    button.addEventListener("click", () => {
      prompt.value = button.dataset.prompt || "";
      prompt.focus();
      prompt.style.height = "auto";
      prompt.style.height =
        Math.min(prompt.scrollHeight, 190) + "px";
    });
  });

  async function checkHealth() {
    try {
      const response = await fetch("/health", {
        cache: "no-store"
      });

      if (!response.ok) throw new Error("Unavailable");

      const data = await response.json();

      status.textContent =
        data.status === "ok" ? "Online" : "Unavailable";

      $("onlineDot").style.background =
        data.status === "ok" ? "#00F5D4" : "#ef4444";

    } catch (_) {
      status.textContent = "Offline";
      $("onlineDot").style.background = "#ef4444";
    }
  }

  loadHistory();
  checkHealth();
  window.setInterval(checkHealth, 30000);
})();
</script>
</body>
</html>
"""