"""The twins of PilotRows.cs compute what the reference fixtures record, which AiDotNet's own tests compare the models with.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_pilot_twins.py
"""
import base64
import json
import math
import re
import sys
import unittest
from pathlib import Path

import torch

import pilot_rows

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "tools" / "reference-data"))


def fixture(path):
    return json.loads((ROOT / "tests" / "AiDotNet.Tests" / path).read_text(encoding="utf-8"))


class DeepCoralTests(unittest.TestCase):
    def replay(self, change=lambda model: None):
        """The twin's updates with the reference's draws. Return its weights and the reference's."""
        from deep_coral_reference import DotNetRandom

        data = fixture("TransferLearning/ReferenceData/deep_coral_reference.json")
        c, x, target = data["config"], torch.tensor(data["x"], dtype=torch.float64), torch.tensor(data["target"], dtype=torch.float64)
        labels, masks = torch.tensor(data["labels"]), []

        class Replay(pilot_rows.DeepCoral):
            LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = c["learning_rate"], c["momentum"], c["weight_decay"]
            OUTPUT_RATE, BIAS_RATE = c["output_learning_rate_multiplier"], c["bias_learning_rate_multiplier"]
            DECAY, DECAY_EVERY, ALIGNMENT = c["learning_rate_decay_factor"], c["learning_rate_decay_interval"], c["adaptation_weight"]

            def drop(self, hidden):
                return hidden * masks.pop(0)

        model = Replay(x.shape[1], c["hidden_units"], 3).double()
        change(model)
        random = DotNetRandom(c["seed"])
        with torch.no_grad():
            model.hidden.weight.copy_(random.normal(x.shape[1], c["hidden_units"], c["hidden_initial_deviation"]).T)
            model.output.weight.copy_(random.normal(c["hidden_units"], 3, c["output_initial_deviation"]).T)
        optimizer, step, wanted = model.make_optimizer(), 0, random.shuffle(len(target))
        while step < c["max_iterations"]:
            order = random.shuffle(len(x))
            for at in range(0, len(x), c["batch_size"]):
                if step == c["max_iterations"]:
                    break
                rows, chosen = order[at:at + c["batch_size"]], []
                masks.append(random.dropout(len(rows), c["hidden_units"], c["hidden_dropout_rate"]))
                while len(chosen) < len(rows):
                    wanted = wanted or random.shuffle(len(target))
                    chosen.append(wanted.pop(0))
                masks.append(random.dropout(len(rows), c["hidden_units"], c["hidden_dropout_rate"]))
                model.update(optimizer, step, x[rows], labels[rows], target[chosen])
                step += 1
        weights = torch.cat([t.detach().reshape(-1) for t in (model.hidden.weight.T, model.hidden.bias, model.output.weight.T, model.output.bias)])
        return weights, torch.tensor(data["weights_after_last_step"], dtype=torch.float64)

    def test_updates_match_the_reference(self):
        actual, expected = self.replay()
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-13)

    def test_a_wrong_setting_is_noticed(self):
        for name, value in (("DECAY", 0.9), ("BIAS_RATE", 1.0), ("WEIGHT_DECAY", 0.0), ("ALIGNMENT", 0.0)):
            with self.subTest(name):
                actual, expected = self.replay(lambda model: setattr(model, name, value))
                self.assertGreater(float((actual - expected).abs().max()), 1e-6)

    def test_settings_are_the_models_defaults(self):
        official = fixture("TransferLearning/ReferenceData/deep_coral_reference.json")["official"]
        twin = pilot_rows.DeepCoral
        self.assertEqual(official, dict(
            LearningRate=twin.LEARNING_RATE, Momentum=twin.MOMENTUM, WeightDecay=twin.WEIGHT_DECAY, BatchSize=128,
            OutputLearningRateMultiplier=twin.OUTPUT_RATE, OutputInitialDeviation=twin.DEVIATION, MaxIterations=twin.UPDATES,
            LearningRateDecayFactor=twin.DECAY, LearningRateDecayInterval=twin.DECAY_EVERY, HiddenDropoutRate=twin.DROPOUT,
            HiddenInitialDeviation=twin.DEVIATION, BiasLearningRateMultiplier=twin.BIAS_RATE))

    def test_a_fit_lowers_the_objective(self):
        torch.manual_seed(1)

        class Small(pilot_rows.DeepCoral):
            UPDATES, SOURCE_BATCHES, TARGET_ROWS, LEARNING_RATE, DEVIATION = 120, 4, 45, 1e-2, 0.05

        model = Small(16, 24, 5)
        x, data = model.make_batch(16, torch.device("cpu"))
        first = model.train_step(x, data)
        self.assertLess(float(model.final_loss()), 0.8 * float(first))


def digest(tensor):
    """tools/reference-data/_fixture.py's digest."""
    v = tensor.detach().double().reshape(-1)
    i = torch.arange(len(v), dtype=torch.float64)
    return torch.stack([(v * torch.cos(i + 1)).sum(), (v * torch.sin(2 * i + 1)).sum(), v.square().sum().sqrt(), v[0], v[len(v) // 2]])


class SpeechTests(unittest.TestCase):
    """Loss and every gradient of the twins with the released models' weights, inputs and random draws."""

    def assert_gradients(self, model, expected, rename=lambda name: name, tolerance=1e-7):
        actual = {rename(n): p.grad for n, p in model.named_parameters() if p.grad is not None}
        self.assertEqual(set(actual), set(expected))
        for name, gradient in actual.items():
            torch.testing.assert_close(digest(gradient), torch.tensor(expected[name], dtype=torch.float64), rtol=tolerance, atol=tolerance, msg=name)

    @staticmethod
    def stored(text):
        from safetensors.torch import load

        return {name: value.double() for name, value in load(base64.b64decode(text)).items()}

    def test_pheme_text(self):
        data = fixture("TextToSpeech/ReferenceData/pheme_training_reference.json")
        text, state = data["text"], self.stored(data["text_safetensors_base64"])
        c = text["config"]
        model = pilot_rows.PhemeText(state["shared.weight"].shape[0], c["d_model"], c["d_ff"], c["d_kv"], c["num_heads"], c["num_layers"], 0.0).double()
        missing = model.model.load_state_dict(state, strict=False)
        self.assertEqual((set(missing.missing_keys), missing.unexpected_keys),
                         ({"encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"}, []))
        import _fixture
        from transformers.models.t5 import modeling_t5
        from unittest import mock

        def norm(module, x):  # transformers takes the variance in float32
            return module.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.variance_epsilon)

        with _fixture.float64_kept(), mock.patch.object(modeling_t5.T5LayerNorm, "forward", norm):
            loss = model.training_loss(torch.tensor([text["input_ids"]]), torch.tensor([text["labels"]]))
        loss.backward()
        self.assertAlmostEqual(float(loss), text["start_loss"], delta=1e-9)
        self.assert_gradients(model.model, text["gradients"])

    PHEME = [(r"^embedding\.(\d+)", r"embedding.\1"), (r"^semantic", "semantic_embedding"), (r"^speaker", "spkr_linear"),
             (r"^blocks\.(\d+)", r"conformer.layers.\1"), (r"\.first\.0", ".ff1.fn.norm"), (r"\.second\.0", ".ff2.fn.norm"),
             (r"\.first\.1", ".ff1.fn.fn.net.0"), (r"\.first\.4", ".ff1.fn.fn.net.3"), (r"\.second\.1", ".ff2.fn.fn.net.0"),
             (r"\.second\.4", ".ff2.fn.fn.net.3"), (r"\.attention_norm", ".attn.norm"), (r"\.query", ".attn.fn.to_q"),
             (r"\.key_value", ".attn.fn.to_kv"), (r"(layers\.\d+)\.out", r"\1.attn.fn.to_out"), (r"\.convolution_norm", ".conv.net.0"),
             (r"\.widen", ".conv.net.2"), (r"\.depthwise", ".conv.net.4.conv"), (r"\.channel_norm", ".conv.net.6"),
             (r"\.narrow", ".conv.net.7"), (r"\.last_norm", ".post_norm")]

    def released_name(self, name):
        for old, new in self.PHEME:
            name = re.sub(old, new, name)
        return "model." + name

    def pheme_acoustic(self, change=None):
        data = fixture("TextToSpeech/ReferenceData/pheme_training_reference.json")
        released = self.stored(fixture("TextToSpeech/ReferenceData/pheme_s2a_reference.json")["safetensors_base64"])
        model = pilot_rows.PhemeAcoustic(16, 1, 2, 64, 5, 16, 2, 0.0, 0.0).double()
        names = {name: self.released_name(name) for name in model.state_dict()}
        self.assertEqual(sorted(names.values()), sorted(released))
        model.load_state_dict({name: released[official] for name, official in names.items()})
        acoustic = torch.tensor(data["acoustic"]["acoustic"]).T[None]
        semantic = torch.tensor(data["acoustic"]["semantic"])[None]
        step, time = data["script"][0], semantic.shape[1]
        masked = torch.zeros(1, time, dtype=torch.bool)
        ratio = math.cos(step["ratio"] * math.pi / 2)
        for position in range(step["start"], time):
            masked[0, position] = data["uniforms"][position - step["start"]] < ratio
        if change:
            masked = change(masked)
        speaker = torch.nn.functional.normalize(torch.tensor(data["speaker"], dtype=torch.float64)[None])  # as the release's model does
        loss = model.loss(acoustic, semantic, speaker, step["level"], masked)
        loss.backward()
        return model, float(loss), data["acoustic"]

    def test_pheme_acoustic(self):
        model, loss, expected = self.pheme_acoustic()
        self.assertAlmostEqual(loss, expected["start_loss"], delta=1e-7)  # the release keeps some constants in float32
        self.assert_gradients(model, expected["gradients"], self.released_name)

    def test_pheme_acoustic_with_another_mask_is_noticed(self):
        _, loss, expected = self.pheme_acoustic(lambda masked: masked.roll(-1, 1))
        self.assertGreater(abs(loss - expected["start_loss"]), 1e-4)

    @staticmethod
    def vevo_weights(model, first):
        """vevo_reference.py's closed_form, then _fixture.py's shifted."""
        for index, (name, parameter) in enumerate(sorted(model.named_parameters()), first):
            count, shape = parameter.numel(), parameter.shape
            k = torch.arange(count, dtype=torch.int64)
            s = torch.sin(0.37 * k.double() + 0.11 * len(name) + 0.0013 * ((k * k) % 9973).double())
            if name.endswith(("to_weight.bias", "norm.weight")):
                s = 1 + 0.2 * s
            else:
                s = 0.6 * s / math.sqrt(count / shape[0]) if len(shape) >= 2 else 0.05 * s
            with torch.no_grad():
                parameter.copy_((s + 0.01 * torch.sin(1 + 31 * index + k.double())).reshape(shape))

    def test_vevo_style(self):
        import _fixture
        import transformers.models.llama.modeling_llama as llama
        from unittest import mock

        data = fixture("TextToSpeech/ReferenceData/vevo_training_reference.json")
        codes = fixture("TextToSpeech/ReferenceData/vevo_reference.json")["content_style_codes"]
        model = pilot_rows.VevoStyle(20, 16, 16, 32, 2, 2).double()
        self.vevo_weights(model, 0)

        def norm(module, x):  # transformers takes the variance in float32
            return module.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.variance_epsilon)

        def rotary(module, x, position_ids):  # and the angles
            cos, sin = pilot_rows.rotary_angles(x.shape[1], 8, x)
            return cos[None], sin[None]

        with _fixture.float64_kept(), mock.patch.object(llama.LlamaRMSNorm, "forward", norm), \
                mock.patch.object(llama.LlamaRotaryEmbedding, "forward", rotary):
            loss = model.training_loss(*model.join(torch.tensor([data["phones"]]), torch.tensor([codes])))
        loss.backward()
        self.assertAlmostEqual(float(loss), data["ar_tts"]["losses"][0], delta=1e-7)
        self.assert_gradients(model, data["ar_tts"]["gradients"])

    def vevo_flow(self, prompt=None):
        data = fixture("TextToSpeech/ReferenceData/vevo_training_reference.json")
        base, step = fixture("TextToSpeech/ReferenceData/vevo_reference.json"), data["steps"][0]
        codes = torch.tensor([base["content_style_codes"]])
        model = pilot_rows.VevoFlow(16, 8, 16, 2, 2).double()
        self.vevo_weights(model, 200)
        frames = codes.shape[1]
        mel = torch.tensor(base["mel"], dtype=torch.float64).reshape(1, -1, 8)[:, :frames]
        u = torch.tensor([(0.5 + (i + 1) * 0.6180339887498949) % 1.0 for i in range(2 * frames * 8)], dtype=torch.float64).reshape(-1, 2)
        noise = (torch.sqrt(-2 * torch.log(1 - u[:, 0])) * torch.cos(2 * torch.pi * u[:, 1])).reshape(1, frames, 8)
        loss = model.loss(mel, codes, torch.tensor([step["t"]], dtype=torch.float64), torch.tensor([prompt or step["prompt"]]), noise)
        loss.backward()
        return model, float(loss), data["fmt"]

    def test_vevo_flow(self):
        model, loss, expected = self.vevo_flow()
        self.assertAlmostEqual(loss, expected["losses"][0], delta=1e-7)
        self.assert_gradients(model, expected["gradients"])

    def test_vevo_flow_with_another_prompt_is_noticed(self):
        _, loss, expected = self.vevo_flow(prompt=9)
        self.assertGreater(abs(loss - expected["losses"][0]), 1e-4)


@unittest.skipIf(sys.version_info >= (3, 14), "torch.compile does not support this Python")
class CompileTests(unittest.TestCase):
    """The compiled configurations time compiled code: each twin's step is one graph and gives the uncompiled loss."""

    def test_each_step_is_one_graph(self):
        import torch._dynamo

        rows = {
            "pheme-t2s": lambda: pilot_rows.PhemeText(width=16, feed_forward=32, head=8, heads=2, layers=1, dropout=0.0),
            "pheme-s2a": lambda: pilot_rows.PhemeAcoustic(16, 1, 2, 8, 5, 16, 3, 0.0, 0.0),
            "vevo-ar": lambda: pilot_rows.VevoStyle(20, 16, 16, 32, 2, 2),
            "vevo-flow": lambda: pilot_rows.VevoFlow(16, 8, 16, 2, 2)}
        for name, build in rows.items():
            with self.subTest(name):
                torch._dynamo.reset()
                torch.manual_seed(3)
                model = build()
                x, y = model.make_batch(1, torch.device("cpu"))
                torch.manual_seed(4)
                expected = model.training_loss(x, y)
                compiled = torch.compile(model.training_loss, backend="aot_eager", fullgraph=True, dynamic=False)
                torch.manual_seed(4)
                loss = compiled(x, y)
                loss.backward()
                torch.testing.assert_close(loss, expected)
                self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_deep_corals_update_is_one_graph(self):
        class Small(pilot_rows.DeepCoral):
            UPDATES, SOURCE_BATCHES, TARGET_ROWS = 6, 4, 45

        torch._dynamo.reset()
        model = Small(16, 24, 5)
        x, data = model.make_batch(16, torch.device("cpu"))
        model.compile_parts(backend="aot_eager", fullgraph=True, dynamic=False, mode="default")
        torch._dynamo.utils.counters.clear()
        model.train_step(x, data)
        self.assertEqual(torch._dynamo.utils.counters["stats"]["unique_graphs"], 1)


if __name__ == "__main__":
    unittest.main()
