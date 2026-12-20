"""Serve one or two quantized local language models with streaming responses."""

import argparse
import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from engine import CONTEXT, PRESETS, ContextOverflow, Engine, prepare

logger = logging.getLogger(__name__)
auth = HTTPBearer(auto_error=False)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


Key = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")]


Label = Annotated[
    str, StringConstraints(strip_whitespace=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 _./-]{0,47}$")
]


class Format(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["text", "json_object", "choice", "integer"] = "text"
    choices: list[Label] | None = Field(default=None, min_length=2, max_length=32)
    fields: dict[Key, Literal["string", "integer", "number", "boolean"]] | None = Field(
        default=None, min_length=1, max_length=16
    )

    @model_validator(mode="after")
    def require_compatible_options(self):
        if (self.type == "choice") != (self.choices is not None):
            raise ValueError("Supply a list of labels for choice output only.")
        if self.choices and len(set(self.choices)) != len(self.choices):
            raise ValueError("Labels must be unique.")
        if self.fields and self.type != "json_object":
            raise ValueError("Typed fields require JSON object output.")
        return self


DIRECT_INSTRUCTION = (
    "Give only the final answer in the exact format requested. "
    "Do not include explanations, restatements, Markdown or extra fields. "
    "Preserve identifiers exactly. Check your answer before responding."
)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1, max_length=41)
    max_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0, le=2)
    response_format: Format = Field(default_factory=Format)
    response_style: Literal["standard", "direct"] = "standard"
    stream: bool = False
    stream_options: dict[str, bool] | None = None

    def render_messages(self):
        instruction = DIRECT_INSTRUCTION if self.response_style == "direct" else ""
        if self.response_format.type == "choice":
            options = json.dumps(self.response_format.choices)
            instruction += f" Select exactly one of the following labels: {options}."
        elif self.response_format.type == "integer":
            instruction += " Return a single integer."
        if not instruction:
            return self.messages
        instruction = instruction.strip()
        if self.messages[0].role == "system":
            instruction = self.messages[0].content + "\n\n" + instruction
            return [self.messages[0].model_copy(update={"content": instruction}), *self.messages[1:]]
        return [Message(role="system", content=instruction), *self.messages]

    @model_validator(mode="after")
    def check_history(self):
        turns = self.messages[1:] if self.messages[0].role == "system" else self.messages
        if len(turns) % 2 == 0 or any(
            m.role != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(turns)
        ):
            raise ValueError("Alternate user and assistant messages and end with a user message.")
        if (
            any(not m.content.strip() for m in self.messages)
            or sum(len(m.content) for m in self.messages) > 32000
        ):
            raise ValueError("Send nonempty messages with at most 32,000 characters in total.")
        return self


class LeasedStream(StreamingResponse):
    """Release the model even if the client disconnects before the first byte."""

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release()


async def pieces(source, request):
    # Do not abandon a native decode in a worker while lending its model to another request.
    while not await request.is_disconnected():
        item = await anyio.to_thread.run_sync(next, source, None)
        if item is None:
            return
        yield item


def create_app(engine, key):
    if not key:
        raise ValueError("Set LLM_API_KEY before starting the server.")
    slot = Lock()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="Local inference lab", lifespan=lifespan)

    def authorize(token: Annotated[HTTPAuthorizationCredentials | None, Depends(auth)]):
        if token is None or not secrets.compare_digest(token.credentials.encode(), key.encode()):
            raise HTTPException(401, "Check the local API key.", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/", include_in_schema=False)
    @app.get("/workbench", include_in_schema=False)
    def workbench():
        return FileResponse(Path(__file__).with_name("studio.html"))

    @app.get("/studio.js", include_in_schema=False)
    def script():
        return FileResponse(Path(__file__).with_name("studio.js"), media_type="text/javascript")

    @app.get("/studio.css", include_in_schema=False)
    def styles():
        return FileResponse(Path(__file__).with_name("studio.css"), media_type="text/css")

    @app.get("/health")
    def health():
        return {
            "status": "ready",
            "busy": slot.locked(),
            "active": engine.active,
            "context": CONTEXT,
            "threads": engine.threads,
            "models": list(engine.paths),
            "labels": {name: PRESETS[name].label for name in engine.paths},
        }

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "owned_by": "local",
                    "created": 0,
                    "bytes": path.stat().st_size,
                    "label": PRESETS[name].label,
                    "revision": PRESETS[name].revision,
                }
                for name, path in engine.paths.items()
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(authorize)])
    async def chat(payload: ChatRequest, request: Request):
        if payload.model not in engine.paths:
            raise HTTPException(404, "This model is not enabled. Check /v1/models.")
        if not slot.acquire(blocking=False):
            raise HTTPException(429, "The CPU is busy. Retry shortly.", headers={"Retry-After": "1"})

        source = None

        def release():
            try:
                if source is not None:
                    source.close()
            finally:
                slot.release()

        handed_off = False
        try:
            try:
                timing, source = await anyio.to_thread.run_sync(engine.plan, payload)
            except ContextOverflow as exc:
                headers = {"X-Omit-Turns": str(exc.omit_turns)} if exc.omit_turns else {}
                raise HTTPException(422, str(exc), headers=headers) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            meta = {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "model": payload.model,
            }
            if not payload.stream:
                text = "".join([part async for part in pieces(source, request)])
                return {
                    **meta,
                    "object": "chat.completion",
                    "usage": timing.report(),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": timing.reason,
                        }
                    ],
                }

            async def events():
                def chunk(delta, finish=None):
                    return {
                        **meta,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }

                def event(data):
                    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

                try:
                    yield event(chunk({"role": "assistant"}))
                    async for part in pieces(source, request):
                        yield event(chunk({"content": part}))
                    yield event(chunk({}, timing.reason))
                    if (payload.stream_options or {}).get("include_usage"):
                        yield event(
                            {
                                **meta,
                                "object": "chat.completion.chunk",
                                "choices": [],
                                "usage": timing.report(),
                            }
                        )
                except Exception:
                    logger.exception("Local decode failed")
                    yield event({"error": {"message": "Generation failed. Retry with a shorter prompt."}})
                yield "data: [DONE]\n\n"

            response = LeasedStream(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )
            response.release = release
            handed_off = True
            return response
        finally:
            if not handed_off:
                release()

    return app


DEFAULT_MODEL = "qwen3.5-4b-q4"
COMPARISON = ("lfm2.5-1.2b-q4", DEFAULT_MODEL)


def select_models(compare, models):
    if not models:
        return COMPARISON if compare else (DEFAULT_MODEL,)
    if len(models) > 2 or len(set(models)) != len(models):
        raise ValueError("Select one or two distinct presets.")
    return tuple(models)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--compare", action="store_true", help="Compare the fast and quality presets.")
    selection.add_argument(
        "--models", nargs="+", choices=PRESETS, help="Serve one or two explicit model IDs."
    )
    parser.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    key = os.environ.get("LLM_API_KEY")
    if not key or not 1 <= args.threads <= 64:
        parser.error("Set LLM_API_KEY and choose 1 to 64 threads.")
    try:
        names = select_models(args.compare, args.models)
    except ValueError as exc:
        parser.error(str(exc))
    paths = {name: prepare(name) for name in names}
    uvicorn.run(create_app(Engine(paths, args.threads), key), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
