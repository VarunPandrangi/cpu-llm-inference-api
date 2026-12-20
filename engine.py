"""One resident GGUF model. The HTTP layer serializes access to the context."""

import codecs
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

CONTEXT = 4096
REPO = "ggml-org/Qwen3-0.6B-GGUF"
REVISION = "afe8ad3577aa22500b3cd1c880f153b3b0e1cae8"


@dataclass(frozen=True)
class Preset:
    label: str
    repo: str
    revision: str
    filename: str
    sha256: str
    family: str = "qwen"


PRESETS = {
    "qwen3-0.6b-q4": Preset(
        "Qwen3 0.6B · Q4",
        REPO,
        REVISION,
        "Qwen3-0.6B-Q4_0.gguf",
        "da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4",
    ),
    "qwen3-0.6b-q8": Preset(
        "Qwen3 0.6B · Q8",
        REPO,
        REVISION,
        "Qwen3-0.6B-Q8_0.gguf",
        "361cc68159042c36ebff7715dc5a2e4612153e88f3e9c9c234820849d6dc9e1d",
    ),
    "lfm2.5-1.2b-q4": Preset(
        "LFM2.5 1.2B · Q4",
        "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
        "8ed288026e23958ad9dfa92d53ed773a8eee7125",
        "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf",
        "bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1",
        family="lfm",
    ),
    "qwen3.5-4b-q4": Preset(
        "Qwen3.5 4B · Q4",
        "unsloth/Qwen3.5-4B-GGUF",
        "e87f176479d0855a907a41277aca2f8ee7a09523",
        "Qwen3.5-4B-Q4_K_M.gguf",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    ),
    "qwen3.5-2b-q4": Preset(
        "Qwen3.5 2B · Q4",
        "unsloth/Qwen3.5-2B-GGUF",
        "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        "Qwen3.5-2B-Q4_K_M.gguf",
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    ),
}


def prepare(name):
    from huggingface_hub import hf_hub_download

    preset = PRESETS[name]
    path = Path(hf_hub_download(preset.repo, preset.filename, revision=preset.revision))
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != preset.sha256:
            raise RuntimeError(f"File checksum mismatch for {preset.filename}. Download the model again.")
    return path


def chat_segments(model, messages, family="qwen"):
    # Only the template can introduce control tokens. User text is always literal.
    def encode(text, special=False):
        return model.tokenize(text.encode("utf-8"), add_bos=False, special=special)

    for index, message in enumerate(messages):
        prefix = [model.token_bos()] if family == "lfm" and index == 0 else []
        yield (
            prefix
            + encode(f"<|im_start|>{message.role}\n", True)
            + encode(message.content)
            + encode("<|im_end|>\n", True)
        )
    suffix = "" if family == "lfm" else "<think>\n\n</think>\n\n"
    yield encode("<|im_start|>assistant\n" + suffix, True)


class ContextOverflow(ValueError):
    """Explain the smallest safe retry without changing any messages."""

    def __init__(self, detail, omit_turns=0):
        super().__init__(detail)
        self.omit_turns = omit_turns


def chat_tokens(model, messages, max_tokens=0, family="qwen"):
    """Reserve output space. Suggest complete old pairs only, never remove them silently."""
    segments = list(chat_segments(model, messages, family))
    lengths = list(map(len, segments))
    total = sum(lengths)
    available = CONTEXT - max_tokens
    if total <= available:
        return [token for segment in segments for token in segment]

    start = int(messages[0].role == "system")
    # The leading BOS stays when the first user turn moves out of context.
    remaining = total + int(family == "lfm" and not start)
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
    first: float = 0.0
    last: float = 0.0
    reason: str = "length"

    def record(self):
        self.last = time.perf_counter()
        self.count += 1
        if self.count == 1:
            self.first = self.last

    def report(self):
        span = self.last - self.first
        return {
            "prompt_tokens": self.prompt,
            "completion_tokens": self.count,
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
    if output.type == "integer":
        return LlamaGrammar.from_string('root ::= "0" | "-"? [1-9] [0-9]*', verbose=False)
    if output.type == "choice":
        alternatives = " | ".join(json.dumps(label) for label in output.choices)
        return LlamaGrammar.from_string("root ::= " + alternatives, verbose=False)
    if output.fields is None:
        return LlamaGrammar.from_string(JSON_GBNF, verbose=False)
    schema = {
        "type": "object",
        "properties": {key: {"type": value} for key, value in output.fields.items()},
        "required": list(output.fields),
        "additionalProperties": False,
    }
    return LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)


def load_gguf(path, threads):
    from llama_cpp import Llama

    class ChatModel(Llama):
        @property
        def metadata(self):
            return self._metadata

        @metadata.setter
        def metadata(self, values):
            # The pinned binding eagerly compiles even unused Jinja templates.
            # Transformers' training-only generation markers are unknown to plain Jinja.
            # This instance uses chat_segments for inference and never edits the file.
            key = "tokenizer.chat_template"
            if key in values:
                values[key] = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", values[key])
            self._metadata = values

    return ChatModel(
        model_path=os.fspath(path),
        n_ctx=CONTEXT,
        n_threads=threads,
        n_threads_batch=threads,
        n_gpu_layers=0,
        use_mmap=True,
        verbose=False,
    )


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
        started = time.perf_counter()
        load_ms = 0.0
        if request.model != self.active:
            self.close()
            self.model = load_gguf(self.paths[request.model], self.threads)
            self.active = request.model
            load_ms = round((time.perf_counter() - started) * 1000, 1)
        tokens = chat_tokens(
            self.model, request.render_messages(), request.max_tokens, PRESETS[request.model].family
        )
        timing = Timing(started, load_ms, len(tokens))
        return timing, self.decode(request, tokens, timing)

    def decode(self, request, tokens, timing):
        grammar = output_grammar(request.response_format)
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        # Start every request from its own history, including after a cancelled stream.
        self.model.reset()
        stream = self.model.generate(
            tokens,
            temp=request.temperature,
            top_p=0.9,
            top_k=20,
            min_p=0.0,
            repeat_penalty=1.05,
            grammar=grammar,
        )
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
