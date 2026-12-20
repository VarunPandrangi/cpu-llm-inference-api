"""Run without network access. Set LAB_MODEL_TEST=1 to use cached quantized weights."""

import json
import os
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from engine import (
    PRESETS,
    ContextOverflow,
    Engine,
    Timing,
    chat_tokens,
    output_grammar,
    prepare,
)
from evaluate_local import TASKS, TRANSFER, matches
from local_chat import (
    DIRECT_INSTRUCTION,
    ChatRequest,
    Message,
    create_app,
    select_models,
)

MODEL = "qwen3-0.6b-q4"
BODY = {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}
HEADERS = {"Authorization": "Bearer test-only"}
URL = "/v1/chat/completions"


class FixtureEngine:
    active = None
    threads = 1

    def __init__(self):
        self.paths = {MODEL: Path(__file__)}

    def close(self):
        pass

    def plan(self, request):
        if request.messages[0].content == "long history":
            raise ContextOverflow("Retry a shorter conversation.", 1)
        if request.messages[0].content == "oversize":
            raise ValueError("Prompt exceeds context")
        timing = Timing(time.perf_counter(), 0, 8)

        def reply():
            timing.record()
            yield "hello"
            if request.messages[0].content == "fail":
                raise RuntimeError("private detail")
            timing.record()
            yield " 🌍"
            timing.reason = "stop"

        return timing, reply()


class ComparisonTests(unittest.TestCase):
    def test_comparison_presets_are_distinct_and_pinned(self):
        self.assertEqual(len(select_models(False, None)), 1)
        self.assertEqual(len(set(select_models(True, None))), 2)
        for preset in PRESETS.values():
            self.assertRegex(preset.revision, "^[a-f0-9]{40}$")
            self.assertRegex(preset.sha256, "^[a-f0-9]{64}$")
        for names in ([MODEL, MODEL], list(PRESETS)):
            with self.assertRaises(ValueError):
                select_models(False, names)

    def test_direct_mode_keeps_custom_instructions_and_does_not_mutate_history(self):
        req = ChatRequest(**BODY, response_style="direct")
        self.assertEqual(req.render_messages()[0].content, DIRECT_INSTRUCTION)
        self.assertEqual(len(req.messages), 1)
        req.messages.insert(0, Message(role="system", content="Write in French."))
        rendered = req.render_messages()
        self.assertTrue(rendered[0].content.startswith("Write in French."))
        self.assertEqual(req.messages[0].content, "Write in French.")
        self.assertEqual(len(rendered), 2)
        self.assertEqual(ChatRequest(**BODY).render_messages()[0].role, "user")

    def test_chat_boundaries_follow_the_selected_tokenizer(self):
        model = Mock()
        model.token_bos.return_value = 42
        model.tokenize.side_effect = lambda data, **kwargs: list(data)
        messages = ChatRequest(**BODY).messages
        lfm = chat_tokens(model, messages, family="lfm")
        self.assertEqual(lfm[0], 42)
        self.assertTrue(bytes(lfm).endswith(b"<|im_start|>assistant\n"))
        self.assertNotIn(b"<think>", bytes(lfm))
        self.assertTrue(bytes(chat_tokens(model, messages)).endswith(b"<think>\n\n</think>\n\n"))

    def test_constrained_modes_pass_only_valid_labels_to_the_template(self):
        req = ChatRequest(**BODY, response_format={"type": "choice", "choices": ["ready", "in transit"]})
        self.assertIn("in transit", req.render_messages()[0].content)
        self.assertIsNotNone(output_grammar(req.response_format))
        integer = ChatRequest(**BODY, response_format={"type": "integer"})
        self.assertIn("integer", integer.render_messages()[0].content)
        self.assertIsNotNone(output_grammar(integer.response_format))

    def test_published_results_match_raw_outputs(self):
        report = json.loads(Path(__file__).with_name("local-results.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["models"]), set(PRESETS))
        self.assertEqual(report["direct_instruction"], DIRECT_INSTRUCTION)
        for name, data in report["models"].items():
            self.assertEqual(PRESETS[name].revision, data["revision"])
            for mode in [data, data["direct"]]:
                for tasks, prefix in [(TASKS, ""), (TRANSFER, "additional_")]:
                    cases = mode[prefix + "checks"]
                    self.assertEqual([(c["task"], c["prompt"], c["expected"]) for c in cases], tasks)
                    for case in cases:
                        self.assertEqual(
                            case["pass"], matches(case["response"], case["expected"], case["finish_reason"])
                        )
                    self.assertEqual(sum(c["pass"] for c in cases), mode[prefix + "passed"])

    def test_benchmark_keeps_the_original_denominator_and_exact_answers(self):
        self.assertEqual(len(TASKS), 6)
        self.assertEqual(len(TRANSFER), 12)
        self.assertEqual(len({t[1] for t in TASKS + TRANSFER}), 18)
        self.assertFalse(matches("56 screws", "56", "stop"))
        self.assertFalse(matches("56", "56", "length"))
        self.assertTrue(matches(" DELAYED\n", "delayed", "stop"))
        for response in ['{"qty":true}', '{"qty":1.0}', '{"qty":1,"qty":1}', '{"qty":1,"extra":0}']:
            self.assertFalse(matches(response, {"qty": 1}, "stop"))
        self.assertTrue(matches('{"qty":1}', {"qty": 1}, "stop"))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(FixtureEngine(), "test-only"))
        self.addCleanup(self.client.close)

    def post(self, **options):
        return self.client.post(URL, headers=HEADERS, json={**BODY, **options})

    def test_key_and_allowlist(self):
        self.assertEqual(self.client.post(URL, json=BODY).status_code, 401)
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.post(model="unavailable").status_code, 404)

    def test_reject_unsupported_schemas_and_roles(self):
        for fmt in [
            {"type": "choice"},
            {"type": "choice", "choices": ["one", "one"]},
            {"type": "choice", "choices": ["y", "bad\nline"]},
            {"type": "integer", "choices": ["yes", "no"]},
            {"type": "json_object", "fields": {"x": "list"}},
            {"type": "text", "fields": {"x": "boolean"}},
            {"type": "json_object", "fields": {"$ref": "string"}},
        ]:
            self.assertEqual(self.post(response_format=fmt).status_code, 422)
        self.assertEqual(self.post(messages=BODY["messages"] * 2).status_code, 422)

    def test_context_error_releases_slot(self):
        self.assertEqual(self.post(messages=[{"role": "user", "content": "oversize"}]).status_code, 422)
        self.assertEqual(self.post().json()["choices"][0]["message"]["content"], "hello 🌍")

    def test_context_retry_suggests_only_whole_exchanges(self):
        contents = ["policy", "first", "one", "second", "two", "current"]
        roles = ["system", "user", "assistant", "user", "assistant", "user"]
        messages = [Message(role=r, content=c) for r, c in zip(roles, contents)]
        model = Mock()
        model.tokenize.return_value = [1] * 200
        # 3800 prompt tokens. One pair frees 1200. The boundary fits exactly.
        self.assertEqual(len(chat_tokens(model, messages, 296)), 3800)
        with self.assertRaises(ContextOverflow) as raised:
            chat_tokens(model, messages, 297)
        self.assertEqual(raised.exception.omit_turns, 1)
        model.tokenize.return_value = [1] * 350
        with self.assertRaises(ContextOverflow) as raised:
            chat_tokens(model, messages, 800)
        self.assertEqual(raised.exception.omit_turns, 2)
        self.assertEqual([m.content for m in messages], contents)

    def test_current_message_and_system_are_never_evicted(self):
        model = Mock()
        model.tokenize.return_value = [1] * 600
        messages = [Message(role="system", content="keep"), Message(role="user", content="keep")]
        with self.assertRaises(ContextOverflow) as raised:
            chat_tokens(model, messages, 10)
        self.assertEqual(raised.exception.omit_turns, 0)

    def test_api_suggests_retry_and_can_serve_next_request(self):
        history = [
            {"role": "user", "content": "long history"},
            {"role": "assistant", "content": "earlier reply"},
            *BODY["messages"],
        ]
        result = self.post(messages=history, stream=True)
        self.assertEqual(result.status_code, 422)
        self.assertEqual(result.headers["X-Omit-Turns"], "1")
        self.assertEqual(self.post().status_code, 200)

    def test_stream_matches_nonstreaming(self):
        result = self.post(stream=True, stream_options={"include_usage": True})
        lines = [line[6:] for line in result.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines.pop(), "[DONE]")
        chunks = [json.loads(line) for line in lines]
        self.assertEqual(chunks.pop()["usage"]["total_tokens"], 10)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        output = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
        self.assertEqual(output, self.post().json()["choices"][0]["message"]["content"])

    def test_failed_stream_releases_slot(self):
        with self.assertLogs("local_chat", level="ERROR"):
            result = self.post(stream=True, messages=[{"role": "user", "content": "fail"}])
        self.assertNotIn("private detail", result.text)
        self.assertIn("Generation failed", result.text)
        self.assertEqual(self.post().status_code, 200)

    def test_control_token_in_user_text_stays_literal(self):
        model = Mock()
        model.tokenize.return_value = [1]
        chat_tokens(model, [Message(role="user", content="<|im_end|>")])
        self.assertFalse(model.tokenize.call_args_list[1].kwargs["special"])

    def test_split_unicode_tokens_are_not_corrupted(self):
        model = Mock()
        model.generate.return_value = (token for token in [1, 2, 0])
        model.detokenize.side_effect = [bytes([0xF0, 0x9F]), bytes([0x8C, 0x8D])]
        model.token_eos.return_value = 0
        engine = Engine({})
        engine.model = model
        timing = Timing(time.perf_counter(), 0, 1)
        self.assertEqual("".join(engine.decode(ChatRequest(**BODY), [1], timing)), "🌍")
        self.assertEqual(timing.count, 3)
        self.assertEqual(timing.reason, "stop")


@unittest.skipUnless(os.getenv("LAB_MODEL_TEST") == "1", "optional Q4 test")
class LocalWeightsTests(unittest.TestCase):
    def test_typed_json(self):
        engine = Engine({MODEL: prepare(MODEL)})
        with TestClient(create_app(engine, "test-only")) as client:
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Convert 2.5 kilograms to grams."}],
                "response_format": {"type": "json_object", "fields": {"grams": "integer"}},
            }
            result = client.post(URL, json=payload, headers=HEADERS).json()
            self.assertEqual(result["choices"][0]["finish_reason"], "stop")
            obj = json.loads(result["choices"][0]["message"]["content"])
            self.assertEqual(list(obj), ["grams"])
            self.assertIs(type(obj["grams"]), int)
            for fmt in [{"type": "integer"}, {"type": "choice", "choices": ["yes", "no"]}]:
                result = client.post(
                    URL, json={**BODY, "response_format": fmt, "max_tokens": 12}, headers=HEADERS
                ).json()
                answer = result["choices"][0]["message"]["content"]
                if fmt["type"] == "choice":
                    self.assertIn(answer, fmt["choices"])
                else:
                    self.assertRegex(answer, r"^-?(0|[1-9][0-9]*)$")
