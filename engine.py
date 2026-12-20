"""One resident Qwen3 GGUF model. The HTTP layer serializes access to the context."""
import codecs
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

CONTEXT = 4096
REPO = "ggml-org/Qwen3-0.6B-GGUF"
REVISION = "afe8ad3577aa22500b3cd1c880f153b3b0e1cae8"
PRESETS = {
    "qwen3-0.6b-q4": ("Qwen3-0.6B-Q4_0.gguf", "da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4"),
    "qwen3-0.6b-q8": ("Qwen3-0.6B-Q8_0.gguf", "361cc68159042c36ebff7715dc5a2e4612153e88f3e9c9c234820849d6dc9e1d"),
}


def prepare(name):
    from huggingface_hub import hf_hub_download

    filename, digest = PRESETS[name]
    path = Path(hf_hub_download(REPO, filename, revision=REVISION))
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise RuntimeError(f"File checksum mismatch for {filename}. Download the model again.")
    return path


def chat_segments(model, messages):
    # Only the template can introduce control tokens. User text is always literal.
    def encode(text, special=False):
        return model.tokenize(text.encode("utf-8"), add_bos=False, special=special)

    for message in messages:
        yield (encode(f"<|im_start|>{message.role}\n", True)
               + encode(message.content) + encode("<|im_end|>\n", True))
    yield encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", True)


class ContextOverflow(ValueError):
    """Explain the smallest safe retry without changing any messages."""

    def __init__(self, detail, omit_turns=0):
        super().__init__(detail)
        self.omit_turns = omit_turns


def chat_tokens(model, messages, max_tokens=0):
    """Reserve output space. Suggest complete old pairs only, never remove them silently."""
    segments = list(chat_segments(model, messages))
    lengths = list(map(len, segments))
    total = sum(lengths)
    available = CONTEXT - max_tokens
    if total <= available:
        return [token for segment in segments for token in segment]

    start = int(messages[0].role == "system")
    remaining = total
    detail = f"Prompt uses {total} tokens. The reply reserves {max_tokens} of {CONTEXT}."
    for i in range(start, len(messages) - 1, 2):
        remaining -= lengths[i] + lengths[i + 1]
        if remaining <= available:
            raise ContextOverflow(detail, (i - start) // 2 + 1)
    raise ContextOverflow(detail + " Shorten the current message, system prompt or reply limit.")


@dataclass
class Timing:
    started: float
    load_ms: float
    prompt: int
    count: int = 0
    first: float = 0.
    last: float = 0.
    reason: str = "length"

    def record(self):
        self.last = time.perf_counter()
        self.count += 1
        if self.count == 1:
            self.first = self.last

    def report(self):
        span = self.last - self.first
        return {
            "prompt_tokens": self.prompt, "completion_tokens": self.count,
            "total_tokens": self.prompt + self.count,
            "metrics": {
                "first_token_ms": round(1000 * (self.first - self.started), 1) if self.count else None,
                "decode_tokens_per_second": round((self.count - 1) / span, 2) if span > 0 else None,
                "elapsed_ms": round(1000 * (time.perf_counter() - self.started), 1),
                "model_load_ms": self.load_ms,
                "process_rss_mib": round(psutil.Process().memory_info().rss / 2**20, 1),
            },
        }


def output_grammar(output):
    """Compile only a bounded, flat schema. Arbitrary schema references are never resolved."""
    from llama_cpp import LlamaGrammar
    from llama_cpp.llama_grammar import JSON_GBNF

    if output.type == "text":
        return None
    if output.fields is None:
        return LlamaGrammar.from_string(JSON_GBNF, verbose=False)
    schema = {
        "type": "object",
        "properties": {key: {"type": value} for key, value in output.fields.items()},
        "required": list(output.fields),
        "additionalProperties": False,
    }
    return LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)


class Engine:
    def __init__(self, paths, threads=6):
        self.paths = paths
        self.threads = threads
        self.active = self.model = None

    def close(self):
        if self.model is not None:
            self.model.close()
            self.active = self.model = None

    def plan(self, request):
        from llama_cpp import Llama

        started = time.perf_counter()
        load_ms = 0.
        if request.model != self.active:
            self.close()
            self.model = Llama(model_path=os.fspath(self.paths[request.model]), n_ctx=CONTEXT,
                               n_threads=self.threads, n_threads_batch=self.threads, n_gpu_layers=0,
                               use_mmap=True, verbose=False)
            self.active = request.model
            load_ms = round((time.perf_counter() - started) * 1000, 1)
        tokens = chat_tokens(self.model, request.messages, request.max_tokens)
        timing = Timing(started, load_ms, len(tokens))
        return timing, self.decode(request, tokens, timing)

    def decode(self, request, tokens, timing):
        grammar = output_grammar(request.response_format)
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        stream = self.model.generate(tokens, temp=request.temperature, top_p=.9, top_k=20,
                                     min_p=0., repeat_penalty=1.05, grammar=grammar)
        try:
            for _ in range(request.max_tokens):
                token = next(stream)
                timing.record()
                if token == self.model.token_eos():
                    timing.reason = "stop"
                    break
                text = decoder.decode(self.model.detokenize([token]))
                if text:
                    yield text
            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
        finally:
            stream.close()
