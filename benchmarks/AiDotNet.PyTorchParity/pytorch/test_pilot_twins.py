"""The twins of PilotRows.cs compute what the reference fixtures record, which AiDotNet's own tests compare the models with.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_pilot_twins.py
"""
import base64
import functools
import json
import math
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

import medical_sam2_twin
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


def transformers_name(key):
    """Sam2Network.HuggingFaceName: transformers' name of a weight of SAM 2's own code."""
    for old, new in (("iou_prediction_head.layers.0", "iou_prediction_head.proj_in"), ("iou_prediction_head.layers.1", "iou_prediction_head.layers.0"),
                     ("iou_prediction_head.layers.2", "iou_prediction_head.proj_out"), ("output_upscaling.0", "upscale_conv1"),
                     ("output_upscaling.1", "upscale_layer_norm"), ("output_upscaling.3", "upscale_conv2"),
                     ("mask_downscaling.0", "mask_embed.conv1"), ("mask_downscaling.1", "mask_embed.layer_norm1"),
                     ("mask_downscaling.3", "mask_embed.conv2"), ("mask_downscaling.4", "mask_embed.layer_norm2"),
                     ("mask_downscaling.6", "mask_embed.conv3"), ("dwconv", "depthwise_conv"), ("pwconv", "pointwise_conv"),
                     ("fuser", "memory_fuser"), ("point_embeddings", "point_embed"),
                     ("pe_layer.positional_encoding_gaussian_matrix", "shared_embedding.positional_embedding"),
                     ("sam_prompt_encoder", "prompt_encoder"), ("sam_mask_decoder", "mask_decoder"),
                     ("maskmem_tpos_enc", "memory_temporal_positional_encoding"), ("gamma", "scale"), ("image_encoder.neck", "vision_encoder.neck"),
                     ("image_encoder", "vision_encoder.backbone"), ("pix_feat_proj", "feature_projection"),
                     ("patch_embed.proj", "patch_embed.projection"), ("no_mem_embed", "no_memory_embedding"), ("no_obj_ptr", "no_object_pointer"),
                     ("obj_ptr", "object_pointer"), (".norm", ".layer_norm"), ("trunk.", ""), ("out_proj", "o_proj")):
        key = key.replace(old, new)
    key = re.sub(r"(neck\.convs\.\d+)\.conv\.", r"\1.", key).replace("memory_encoder.o_proj", "memory_encoder.projection")
    ends = {"0": "proj_in", "1": "layers.0", "2": "proj_out"}
    if re.search(r"backbone\.blocks\.\d+\.mlp|transformer\.layers\.\d+\.mlp", key):
        return re.sub(r"mlp\.layers\.(\d)", lambda m: "mlp." + ("proj_in", "proj_out")[int(m[1])], key)
    if "pred_obj_score_head" in key or "output_hypernetworks_mlps" in key or key.startswith("object_pointer_proj"):
        return re.sub(r"layers\.(\d)", lambda m: ends[m[1]], key)
    if key.startswith("memory_encoder.mask_downsampler"):
        return re.sub(r"encoder\.(\d+)", lambda m: "final_conv" if m[1] == "12" else f"layers.{int(m[1]) // 3}." + ("conv", "layer_norm")[int(m[1]) % 3], key)
    return key


class MedicalSam2Tests(unittest.TestCase):
    """The volume objective, its gradients and the optimizer, on SAM 2's own code's three updates."""

    class Recorded:
        def __init__(self, draws):
            self.draws = [tuple(d) for d in draws]

        def random(self):
            bound, value = self.draws.pop(0)
            assert bound == 0
            return value

        def choose(self, count):
            bound, value = self.draws.pop(0)
            assert bound == int(count), (bound, int(count))
            return int(value)

    @staticmethod
    def small(**options):
        model = medical_sam2_twin.MedicalSam2(**{**dict(
            size=64, width=8, blocks=(1, 1, 2, 1), windows=(4, 4, 4, 2), full=(3,), dim=64, memory=32, decoder_width=32, layers=2,
            attention_width=32, fuser=256, drop_path=0.0, dropout=0.0), **options})
        for layer in model.net.memory_attention.layers:  # transformers builds these for the released 64 channels only
            attention = layer.cross_attn_image
            attention.k_proj, attention.v_proj = torch.nn.Linear(32, 64), torch.nn.Linear(32, 64)
        return model

    @staticmethod
    @functools.cache
    def uniform(seed, count):
        import medicalsam2_training_reference as reference

        return torch.from_numpy(reference.uniform(seed, count))

    def weights(self, model, rules):
        state = model.net.state_dict()
        names, points = {}, {}
        for name, rule in rules.items():
            value = (rule["offset"] + rule["scale"] * self.uniform(rule["seed"], math.prod(rule["shape"]))).reshape(rule["shape"])
            label = re.fullmatch(r"sam_prompt_encoder\.point_embeddings\.(\d)\.weight", name)
            if label:
                points[int(label[1])] = value
                continue
            names[transformers_name(name)] = name
            state[transformers_name(name)] = value
        state["prompt_encoder.point_embed.weight"] = torch.cat([points[i] for i in range(4)])
        state["shared_image_embedding.positional_embedding"] = state["prompt_encoder.shared_embedding.positional_embedding"]
        expected = set(names) | {"prompt_encoder.point_embed.weight", "shared_image_embedding.positional_embedding", "no_memory_positional_encoding"}
        self.assertEqual(set(state), expected)
        model.net.load_state_dict(state)
        return names

    def named(self, tensors, names):
        out = {}
        for name, value in tensors.items():
            if name == "prompt_encoder.point_embed.weight":
                out.update({f"sam_prompt_encoder.point_embeddings.{i}.weight": value[i:i + 1] for i in range(4)})
            else:
                out[names[name]] = value
        return {name: value for name, value in out.items() if value.abs().max() > 0}

    def compare(self, actual, expected, tolerance):
        self.assertEqual(set(actual), set(expected))
        for name, value in actual.items():
            torch.testing.assert_close(digest(value), torch.tensor(expected[name], dtype=torch.float64), rtol=tolerance, atol=tolerance, msg=lambda m: f"{name}: {m}")

    def replay(self, change=lambda model: None, updates=3):
        import _fixture
        import medicalsam2_training_reference as reference
        import numpy as np

        data = fixture("ComputerVision/ReferenceData/sam2_training_reference.json")
        model = self.small(bank=False).double()
        model.mean, model.deviation = (torch.tensor(v, dtype=torch.float64).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        model.CLICKS = data["clicks"]
        names = self.weights(model, data["weights"])
        rotary = model.net.memory_attention.rotary_emb  # made in float32
        rotary.inv_freq = 10000.0 ** (-torch.arange(0, 32, 2, dtype=torch.float64) / 32)
        change(model)
        optimizer = model.make_optimizer()
        starts = [group["lr"] for group in optimizer.param_groups]
        model.train()
        for index, update in enumerate(data["updates"][:updates]):
            count = len(update["boxes"])
            truths = torch.from_numpy(np.stack([np.zeros((64, 64)) if b is None else reference.square(*b) for b in update["boxes"]]) > 0)
            draws = self.Recorded(update["draws"])
            # transformers names float32 for a softmax, the neck's upsampling and the rotary angles.
            with _fixture.float64_kept(), mock.patch.object(torch, "float32", torch.float64), mock.patch.object(torch, "float", torch.float64):
                loss = model.loss(torch.from_numpy(reference.picture(update["seed"], count)), truths, [b is not None for b in update["boxes"]], draws)
            self.assertEqual(draws.draws, [])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = {n: p for n, p in model.net.named_parameters() if p.requires_grad}
            gradients = self.named({n: p.grad.clone() for n, p in parameters.items() if p.grad is not None}, names)
            before = {n: p.detach().clone() for n, p in parameters.items()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), model.max_gradient_norm)
            for group, start in zip(optimizer.param_groups, starts):
                group["lr"] = start * (0.55 + 0.45 * math.cos(math.pi * index / data["steps"]))
            optimizer.step()
            moved = self.named({n: (p.detach() - before[n]) / data["rate"] for n, p in parameters.items()}, names)
            yield float(loss), gradients, moved, update

    def test_updates_match_sam2s_code(self):
        for index, (loss, gradients, moved, expected) in enumerate(self.replay()):
            with self.subTest(update=index):
                self.assertAlmostEqual(loss, expected["loss"], delta=1e-7)
                self.compare(gradients, expected["gradients"], 1e-7)
                self.compare(moved, expected["weights"], 1e-5)

    def test_a_wrong_setting_is_noticed(self):
        for name, value in (("DICE", 0.0), ("GAMMA", 1.0), ("OCCLUSION", 0.0), ("IOU", 0.5)):
            with self.subTest(name):
                loss, _, _, expected = next(self.replay(lambda model: setattr(model, name, value), 1))
                self.assertGreater(abs(loss - expected["loss"]), 1e-3)
        for name, value in (("LAYER_DECAY", 0.9), ("WEIGHT_DECAY", 0.0), ("ENCODER_RATE", 3e-4)):
            with self.subTest(name):
                _, _, moved, expected = next(self.replay(lambda model: setattr(model, name, value), 1))
                with self.assertRaises(AssertionError):
                    self.compare(moved, expected["weights"], 1e-5)

    def test_the_bank_keeps_what_differs_most(self):
        state, features = medical_sam2_twin.State(), torch.eye(4)
        for memory in (features[0], features[1], features[2], features[1] + 0.1 * features[3]):
            state.add(memory.view(1, 4, 1, 1), memory.view(1, 4, 1, 1), 3)
        kept = torch.cat([m for m, _, _ in state.bank]).flatten(1)
        torch.testing.assert_close(kept, features[:3])  # of the two similar memories, only the first stays

    def test_the_bank_draws_by_similarity(self):
        state, features = medical_sam2_twin.State(), torch.eye(4)
        for memory in features[:3]:
            state.add(memory.view(1, 4, 1, 1), memory.view(1, 4, 1, 1), 3)
        torch.manual_seed(1)
        drawn = state.draw((3 * features[0] + features[1] - features[2]).view(1, 4, 1, 1), 20000).flatten(1).mean(0)
        torch.testing.assert_close(drawn, torch.tensor([0.75, 0.25, 0.0, 0.0]), atol=0.015, rtol=0)

    def test_both_rows_train_and_segment(self):
        for bank in (True, False):
            with self.subTest(bank=bank):
                torch.manual_seed(1)
                model = self.small(bank=bank, drop_path=0.1, dropout=0.1)
                optimizer = model.make_optimizer()
                batches = [model.make_batch(3, torch.device("cpu")) for _ in range(5)]
                self.assertEqual([seed for _, (_, seed) in batches], [7919, 2 * 7919, 3 * 7919, 4 * 7919, 7919])
                for x, y in batches[:4]:
                    optimizer.zero_grad()
                    model.training_loss(x, y).backward()
                    optimizer.step()
                self.assertTrue(math.isfinite(float(model.final_loss())))
                model.eval()
                probabilities = model(model.inference_input(batches[0]))
                self.assertEqual(probabilities.shape, (3, 64, 64))
                self.assertTrue(bool(((probabilities >= 0) & (probabilities <= 1)).all()))


class SpeechDataTests(unittest.TestCase):
    def test_the_rows_data_can_be_learned(self):
        torch.manual_seed(1)
        for name, codes_of in (("pheme-t2s", lambda b: b[1][:, 2:-1]), ("pheme-s2a", lambda b: b[0][:, 0, 1:]), ("vevo-ar", None)):
            with self.subTest(name):
                model = {"pheme-t2s": lambda: pilot_rows.PhemeText(width=16, feed_forward=32, head=8, heads=2, layers=1),
                         "pheme-s2a": lambda: pilot_rows.PhemeAcoustic(16, 1, 2, 8, 5, 1024, 3),
                         "vevo-ar": lambda: pilot_rows.VevoStyle(20, 1024, 16, 32, 2, 2)}[name]()
                if codes_of is None:
                    codes_of = lambda b: b[1][b[1] != pilot_rows.IGNORED][:-1]
                self.assertLessEqual(len(codes_of(model.make_batch(1, torch.device("cpu"))).unique()), pilot_rows.REPERTOIRE + 1)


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

    def test_medical_sam2s_parts_are_single_graphs(self):
        for bank in (True, False):
            with self.subTest(bank=bank):
                torch._dynamo.reset()
                torch.manual_seed(1)
                model = MedicalSam2Tests.small(bank=bank)
                batches = [model.make_batch(3, torch.device("cpu")) for _ in range(2)]
                losses = []
                torch._dynamo.utils.counters.clear()
                for compiled in (False, True):
                    if compiled:
                        model.compile_parts(backend="aot_eager", fullgraph=True, dynamic=False)
                    for x, y in batches:
                        torch.manual_seed(2)
                        losses.append(model.training_loss(x, y))
                    losses[-1].backward()
                torch.testing.assert_close(losses[2:], losses[:2])
                # Not one per number of clicks: the decoder alone would have more.
                self.assertLessEqual(torch._dynamo.utils.counters["stats"]["unique_graphs"], 14)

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
