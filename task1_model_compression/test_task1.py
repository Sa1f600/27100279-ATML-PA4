"""Small CPU checks for compression invariants and the Qwen evaluation path."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .analyze import bootstrap
from .calibration import calibrate
from .compression import allocate_bits, allocate_pruning, projections, prune, quantize, quantized_bytes
from .data import ChoiceExample, TokenWindow, load_hellaswag, load_windows
from .evaluate import benchmark, hellaswag, perplexity
from .run import ALPHAS, CONDITIONS, apply_condition, prepare_allocations


class SimpleTokenizer:
    vocab_size_checks = 0

    def encode(self, text, **kwargs):
        return [ord(character) for character in text]

    def __len__(self):
        self.vocab_size_checks += 1
        return 256


class Task1Tests(unittest.TestCase):
    def test_matched_pruning_and_2of4(self):
        shapes = {"a": (3, 8), "b": (2, 16), "c": (10, 4)}
        counts = allocate_pruning(shapes, {"a": 0.0, "b": 0.1, "c": 0.2}, .75)
        self.assertEqual(sum(counts.values()), .75 * sum(math.prod(shape) for shape in shapes.values()))
        self.assertGreater(counts["a"] / 24, counts["c"] / 40)
        for name, shape in shapes.items():
            self.assertTrue(.1 <= counts[name] / math.prod(shape) <= .85)
        w = torch.tensor([[1., 2., 3., 4., 5., 6., 7., 8.], [8., 7., 6., 5., 4., 3., 2., 1.]])
        norm = torch.ones(8)
        result = prune(w, 8, norm, structured=True)
        self.assertTrue((result.reshape(-1, 4).count_nonzero(dim=1) == 2).all())
        self.assertEqual(result[0].tolist(), [0, 0, 3, 4, 0, 0, 7, 8])
        self.assertEqual(int(prune(w, 7, norm).count_nonzero()), 9)

    def test_quantizer_codes_and_padded_storage(self):
        weights = torch.tensor([[1, 2, 0] + [-1] * 126, [0] * 129], dtype=torch.float16)
        coded = quantize(weights, 3)
        self.assertEqual(tuple(coded.codes.shape), (2, 2, 128))
        self.assertEqual(tuple(coded.reconstruct().shape), (2, 129))
        self.assertLessEqual(coded.codes.max().item(), 7)
        self.assertEqual(coded.reconstruct().count_nonzero(dim=1)[1].item(), 0)
        self.assertEqual(quantized_bytes(weights.shape, 3, True)["codes"], 4 * 48)
        self.assertEqual(quantized_bytes(weights.shape, 3, True)["channel_compensation"], 2 * 129)
        torch.testing.assert_close(
            coded.reconstruct(torch.tensor([2, 2])), coded.reconstruct() / 2, atol=0, rtol=0
        )

    def test_mixed_precision_bytes(self):
        shapes = {"00.up_proj": (8, 128), "00.down_proj": (8, 128), "00.v_proj": (8, 128)}
        losses = {
            name: {2: 8.0 if index == 0 else 1.2, 3: 2.0 if index == 0 else 1.1,
                   4: .1 if index == 0 else 1., 8: .01}
            for index, name in enumerate(shapes)
        }
        for budget in (3, 4):
            assignment, info = allocate_bits(shapes, losses, budget)
            self.assertGreater(len(set(assignment.values())), 1)
            self.assertLessEqual(info["eligible_packed_bytes"], info["eligible_byte_budget"])

    def test_fixed_manifest_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "windows.json"
            rows = [{"doc_id": 3, "start": 0, "text": "abcdef", "length": 3},
                    {"doc_id": 3, "start": 3, "text": "abcdef", "length": 3}]
            path.write_text(json.dumps(rows))
            tokenizer = SimpleTokenizer()
            windows, _ = load_windows(tokenizer, root, {"manifest": path.name}, expected_scored=4)
            self.assertEqual(tokenizer.vocab_size_checks, 1)
            self.assertEqual(windows[1].tokens, [100, 101, 102])
            rows[1]["start"] = 2
            path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                load_windows(SimpleTokenizer(), root, {"manifest": path.name})
            rows = [{"id": "one", "endings": ["abc", "d", "ef", "g"], "ctx_a": "A",
                     "ctx_b": "Bird", "label": "2", "activity_label": "Birds"}]
            path.write_text(json.dumps(rows))
            examples, source = load_hellaswag(SimpleTokenizer(), root, {"manifest": path.name}, expected=1)
            self.assertEqual(examples[0].context, "Birds: A Bird")
            self.assertEqual(examples[0].sequences[0][-4:], [32, 97, 98, 99])
            self.assertEqual(source["task"]["version"], "1.0")
        rows = [{"id": "a", "nll": 3., "n": 3}, {"id": "b", "nll": 7., "n": 7}]
        paired = bootstrap(rows, rows[::-1], ("nll", "n"), 20, pooled=True)
        self.assertEqual(paired["perplexity"]["ci95"], [0., 0.])

    def test_tiny_qwen_all_conditions(self):
        torch.manual_seed(6304)
        torch.set_num_threads(1)
        config = Qwen2Config(vocab_size=24, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             tie_word_embeddings=True)
        model = Qwen2ForCausalLM(config).half().eval()
        device = torch.device("cpu")
        modules, excluded = projections(model)
        self.assertEqual(len(modules), 14)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self.assertEqual(excluded + sum(m.weight.numel() * 2 for m in modules.values()),
                         sum(p.numel() * 2 for p in model.parameters()))
        original = {name: module.weight.detach().clone() for name, module in modules.items()}
        shapes = {name: weight.shape for name, weight in original.items()}
        windows = [TokenWindow(str(i), list(range(i, i + 12))) for i in (1, 2)]
        stats, _ = calibrate(model, windows, device, 2, ALPHAS)
        pruning, quantization, _, _ = prepare_allocations(shapes, stats, excluded)
        settings = {"batch_size": 2, "logits_chunk": 4, "device": device, "pad_token": 0}
        found = {}
        for condition in CONDITIONS:
            with self.subTest(condition=condition.name):
                resources, scales = apply_condition(model, modules, original, stats, condition,
                                                    pruning, quantization, excluded, device)
                result = perplexity(model, windows, settings)
                self.assertEqual(result["scored_tokens"], 22)
                self.assertTrue(math.isfinite(result["perplexity"]))
                found[condition.name] = resources["packed_model_bytes_estimate"]
                if condition.family in {"q2", "q3"}:
                    self.assertEqual(len(scales), 12)
                    self.assertLess(resources["max_unrounded_mlp_fold_relative_l2"], 5e-5)
                if condition.family == "fp16":
                    with torch.inference_mode():
                        input_ids = torch.tensor([windows[0].tokens])
                        direct = model(input_ids, labels=input_ids, use_cache=False).loss.item()
                    self.assertAlmostEqual(result["windows"][0]["nll"] / 11, direct, places=5)
        self.assertLessEqual(found["q3_int3"], found["q2_int3"])
        self.assertLessEqual(found["q3_int4"], found["q2_int4"])
        example = ChoiceExample("ex", "a", ["b", "cc", "d", "ee"], 1, [[1, 2], [1, 3], [1, 4], [1, 5]], 1)
        score = hellaswag(model, [example], settings)["examples"][0]
        self.assertEqual(score["normalized_scores"][1], score["scores"][1] / 2)
        timing = benchmark(model, device, 1, repetitions=5, warmups=1, prompt_sizes=(8, 16), decode_steps=2)
        self.assertEqual(len(timing["prompts"]["8"]["decode_ms"]), 5)


if __name__ == "__main__":
    unittest.main()
