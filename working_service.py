"""CPU text generation behind a small FastAPI service."""

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints

logger = logging.getLogger(__name__)
security = HTTPBearer(auto_error=False)


INSTRUCT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
INSTRUCT_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


class GenerateRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    max_tokens: int = Field(default=100, ge=1, le=256)
    temperature: float = Field(default=0.7, ge=0, le=2, description="Zero selects greedy decoding.")


class GenerateResponse(BaseModel):
    text: str
    generation_time: float
    model_name: str
    prompt_tokens: int
    generated_tokens: int
    prompt_mode: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY before starting the inference service.")
    model_name = os.environ.get("LLM_MODEL", "distilbert/distilgpt2")
    app.state.api_key = key
    app.state.model_name = model_name
    app.state.generation_slot = Lock()
    options = {"revision": INSTRUCT_REVISION} if model_name == INSTRUCT_MODEL else {}
    app.state.tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    default_mode = "instruction" if model_name == INSTRUCT_MODEL else "completion"
    app.state.mode = os.environ.get("LLM_PROMPT_MODE", default_mode)
    if app.state.mode not in {"instruction", "completion"}:
        raise RuntimeError("LLM_PROMPT_MODE must be instruction or completion.")
    if app.state.mode == "instruction" and not app.state.tokenizer.chat_template:
        raise RuntimeError("Instruction mode requires a tokenizer with a chat template.")
    app.state.model = AutoModelForCausalLM.from_pretrained(model_name, **options).eval()
    yield


app = FastAPI(title="CPU LLM Inference API", version="1.0.0", lifespan=lifespan)


def verify_api_key(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
):
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), request.app.state.api_key.encode()
    ):
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})


@app.get("/")
def read_root():
    return {"message": "CPU LLM Inference API", "docs": "/docs", "model": app.state.model_name,
            "prompt_mode": app.state.mode}


@app.get("/workbench", include_in_schema=False)
def workbench():
    return FileResponse(Path(__file__).with_name("workbench.html"), media_type="text/html")


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}


@app.get("/model/info", dependencies=[Depends(verify_api_key)])
def model_info(request: Request):
    model = request.app.state.model
    return {
        "name": request.app.state.model_name,
        "parameters": model.num_parameters(),
        "device": str(model.device),
    }


def encode_prompt(tokenizer, prompt, mode):
    if mode == "instruction":
        # Tokenize the template exactly once. Its control tokens consume context too.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            tokenize=True, return_tensors="pt", return_dict=True,
        )
    return tokenizer(prompt, return_tensors="pt", verbose=False)


def decoding_options(temperature):
    if temperature == 0:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": temperature, "top_p": 0.92}


@app.post("/generate", dependencies=[Depends(verify_api_key)])
def generate_text(payload: GenerateRequest, request: Request) -> GenerateResponse:
    import torch

    start = time.perf_counter()
    tokenizer = request.app.state.tokenizer
    model = request.app.state.model
    context_size = getattr(model.config, "max_position_embeddings", None) or 1024
    input_limit = context_size - payload.max_tokens
    if input_limit < 1:
        raise HTTPException(422, "Requested generation exceeds the model context window.")

    mode = request.app.state.mode
    tokens = encode_prompt(tokenizer, payload.prompt, mode)
    if tokens["input_ids"].shape[-1] > input_limit:
        raise HTTPException(422, f"Prompt has {tokens['input_ids'].shape[-1]} tokens. "
                                 f"Use at most {input_limit} tokens or request a shorter continuation.")
    if not request.app.state.generation_slot.acquire(blocking=False):
        raise HTTPException(429, "The CPU is busy. Retry shortly.", headers={"Retry-After": "2"})
    try:
        with torch.inference_mode():
            output = model.generate(
                **tokens,
                max_new_tokens=payload.max_tokens,
                **decoding_options(payload.temperature),
                repetition_penalty=1.08,
                no_repeat_ngram_size=4 if mode == "completion" else 0,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
    except (RuntimeError, ValueError):
        logger.exception("Generation failed")
        raise HTTPException(500, "Generation failed")
    finally:
        request.app.state.generation_slot.release()

    generated = output[0, tokens["input_ids"].shape[-1]:]
    return GenerateResponse(
        text=tokenizer.decode(generated, skip_special_tokens=True),
        generation_time=time.perf_counter() - start,
        model_name=request.app.state.model_name,
        prompt_tokens=tokens["input_ids"].shape[-1],
        generated_tokens=len(generated),
        prompt_mode=mode,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
