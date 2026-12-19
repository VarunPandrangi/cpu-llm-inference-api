import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from working_service import GenerateRequest, decoding_options, encode_prompt


class GenerationTests(unittest.TestCase):
    def test_greedy_has_no_sampling_parameters(self):
        request = GenerateRequest(prompt="Test", temperature=0)
        self.assertEqual(decoding_options(request.temperature), {"do_sample": False})
        self.assertEqual(decoding_options(.7)["temperature"], .7)
        with self.assertRaises(ValidationError):
            GenerateRequest(prompt="Test", temperature=-.1)

    def test_template_owns_tokenization(self):
        tokenizer = Mock()
        encode_prompt(tokenizer, "List two cities.", "instruction")
        tokenizer.assert_not_called()
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "List two cities."}],
            add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True,
        )

    def test_completion_stays_plain(self):
        tokenizer = Mock()
        encode_prompt(tokenizer, "Once upon", "completion")
        tokenizer.apply_chat_template.assert_not_called()
        tokenizer.assert_called_once_with("Once upon", return_tensors="pt", verbose=False)
