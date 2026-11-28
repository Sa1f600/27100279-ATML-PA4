"""CPU numerical and integration smoke tests for Task 2."""

import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from .attention import dense, edge_checks, forward_grad, sdpa, tiled_attention
from .kv_retrieval import advance, evaluate_case, forward_cached, prefill, stack_cache
from .kv_storage import POLICIES, compress, pack, reference_budget, unpack
from .mqar import MQAR, attention_mask, linear_attention, rate, validate


class CharacterTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "User:" + messages[0]["content"] + "\nAssistant:"

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(token) for token in ids)


class Task2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(6304)

    def test_tiled_attention_gradients_and_masks(self):
        qkv = tuple(torch.randn(2, 2, 19, 8) for _ in range(3))
        upstream = torch.randn_like(qkv[0])
        reference, reference_grads = forward_grad(dense, qkv, upstream)
        for operator in (lambda *args: tiled_attention(*args, tile=7), sdpa):
            output, grads = forward_grad(operator, qkv, upstream)
            torch.testing.assert_close(output, reference, atol=2e-6, rtol=2e-5)
            for actual, expected in zip(grads, reference_grads):
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
        for name, data in edge_checks(torch.device("cpu")).items():
            self.assertTrue(data["all_masked_is_zero"], name)
            self.assertLess(data["causality_first_nine_max_abs"], 1e-5, name)

    def test_linear_chunking_matches_reference_and_trains(self):
        q, k, v = (torch.randn(2, 4, 37, 8) for _ in range(3))
        qf, kf = F.elu(q) + 1, F.elu(k) + 1
        kernel = (qf @ kf.transpose(-2, -1)).tril()
        ref = (kernel @ v) / (kernel.sum(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(linear_attention(q, k, v, block=8), ref, atol=2e-6, rtol=2e-5)
        model = MQAR()
        inputs = torch.randint(0, 256, (2, 256))
        queries = torch.tensor([[56, 104], [128, 190]])
        for mode in ("dense", "window", "dilated", "linear"):
            model.zero_grad()
            output = model(inputs, queries, mode)
            self.assertEqual(output.shape, (2, 2, 64))
            output.square().mean().backward()
            self.assertTrue(torch.isfinite(model.blocks[0].qkv.weight.grad).all())
        mask = attention_mask(256, "dilated", "cpu")
        self.assertTrue(mask[0, 200, 138])
        self.assertFalse(mask[0, 200, 136])
        self.assertTrue(mask[2, 200, 0])
        self.assertFalse(mask[2, 200, 1])
        self.assertAlmostEqual(rate(200, 4500), 8e-4)
        self.assertAlmostEqual(rate(4500, 4500), 1.2e-4)
        row = {"K": 4, "regime": "far", "tokens": [3] * 256,
               "query_positions": [132, 141, 158, 177], "source_positions": [0, 2, 4, 6],
               "answer_ids": [128, 129, 130, 131], "distances": [132, 139, 154, 171]}
        row["tokens"][:8] = [64, 128, 65, 129, 66, 130, 67, 131]
        for i, query in enumerate(row["query_positions"]):
            row["tokens"][query] = 64 + i
        self.assertIs(validate(row), row)

    def test_real_packing_budgets_and_append(self):
        for bits in (2, 4):
            codes = torch.randint(0, 2**bits, (2, 3, 64))
            payload = pack(codes, bits)
            self.assertEqual(payload.element_size(), 1)
            torch.testing.assert_close(unpack(payload, bits), codes.int())
        pair = torch.randn(2, 2, 1, 1, 1027, 64).half()
        scores = torch.rand(1027)
        budget = reference_budget(pair)
        for method in POLICIES:
            state, limit = compress(pair, method, scores)
            self.assertEqual(state.serialized_bytes(), state.packed_bytes())
            if method != "fp16":
                self.assertEqual(limit, budget)
                self.assertLessEqual(state.serialized_bytes(), budget)
            if state.indices is not None:
                self.assertTrue(set(range(8)) <= set(state.indices.tolist()))
                torch.testing.assert_close(
                    state.decode().index_select(-2, state.indices.long()) if method == "hybrid" else state.decode(),
                    pair.index_select(-2, state.indices.long()), atol=0, rtol=0)
            initial = state.decode()
            clone = state.fork()
            clone.append(pair[..., :64, :].clone())
            self.assertEqual(clone.decode().shape[-2], state.length + 64)
            self.assertEqual(state.decode().shape, initial.shape)
            if method in {"int4_token", "int4_channel"}:
                self.assertEqual(state.residual.shape[-2], 3)
                self.assertEqual(clone.residual.shape[-2], 3)
                self.assertEqual(state.packed_bytes(), budget)
                self.assertEqual(len(clone.groups), 1)

    def test_qwen_cache_split_retrieval_and_absolute_rope(self):
        cfg = Qwen2Config(vocab_size=128, hidden_size=128, intermediate_size=192,
                          num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
                          pad_token_id=0, bos_token_id=1, eos_token_id=0, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(cfg).eval().half()
        device = torch.device("cpu")
        ids = torch.randint(1, 128, (1, 274))
        with torch.inference_mode():
            context = stack_cache(prefill(model, ids[:, :257]).past_key_values)
            expected = prefill(model, ids, keep_logits=17).logits
            state, _ = compress(context, "fp16")
            result = advance(model, state, ids[:, 257:], 257)
            torch.testing.assert_close(result, expected, rtol=.02, atol=.01)
            indices = torch.tensor([0, 8, 123, 256])
            cut = context.index_select(-2, indices)
            absolute = forward_cached(model, ids[:, 257:258], 257, cut).logits
            wrong = forward_cached(model, ids[:, 257:258], len(indices), cut).logits
            self.assertGreater((absolute - wrong).abs().max().item(), 0.)
            text = "Ticket 54321. " + "x" * 520 + "\nQUESTION_BEGIN\nWhat is the ticket code?"
            row = {"id": "smoke", "code": "54321", "target_tokens": 2048, "position": "start",
                   "distractors": 0, "user_text": text, "evidence_char_start": 7, "evidence_char_end": 12}
            case = evaluate_case(model, CharacterTokenizer(), row, device, max_new=2, check_generation=True)
            self.assertEqual(set(case["conditions"]), set(POLICIES))
            self.assertTrue(case["validation"]["full_cache_generation_match"])
            for method, metrics in case["conditions"].items():
                if method != "fp16":
                    self.assertLessEqual(metrics["prefix_serialized_bytes"], case["reference_int4_bytes"])
            self.assertEqual(case["conditions"]["fp16"]["evidence_fp16_retained"], None)


if __name__ == "__main__":
    unittest.main()
