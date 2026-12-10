import fnmatch
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from convert_hf_to_adn import convert


class ChatTemplateTests(unittest.TestCase):
    def test_preserves_default_and_named_templates_locally_and_from_hub(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "checkpoint"
            config = LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
            LlamaForCausalLM(config).save_pretrained(source)
            templates = {"chat_template.jinja": "{{ messages }}\n",
                         "chat_templates/tool_use.jinja": "{{ tools }}\n"}
            for name, content in templates.items():
                path = source / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content.encode())
            convert(str(source), root / "local")

            def snapshot(repo_id, *, revision, allow_patterns):
                self.assertEqual((repo_id, revision), ("test-org/model", "main"))
                directory = root / "snapshot-commit"
                for path in source.rglob("*"):
                    relative = path.relative_to(source)
                    if path.is_file() and any(fnmatch.fnmatchcase(relative.as_posix(), p) for p in allow_patterns):
                        target = directory / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
                return str(directory)

            load = AutoModelForCausalLM.from_pretrained

            def load_weights(repo_id, *, revision, **kwargs):
                self.assertEqual((repo_id, revision), ("test-org/model", "snapshot-commit"))
                return load(source, **kwargs)

            with patch("convert_hf_to_adn.snapshot_download", snapshot), \
                    patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=load_weights):
                convert("test-org/model", root / "hub", "main")

            for destination in (root / "local", root / "hub"):
                for name, content in templates.items():
                    self.assertEqual((destination / name).read_bytes(), content.encode())



class PackageTests(unittest.TestCase):
    """A converted package holds the source's exact tensors and configuration, and reloads to the same logits."""

    @staticmethod
    def _tiny_llama(tie: bool) -> LlamaForCausalLM:
        torch.manual_seed(0)
        config = LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tie)
        return LlamaForCausalLM(config).eval()

    def _assert_package_matches(self, model: LlamaForCausalLM, package: Path, source: str) -> None:
        self.assertTrue({"model_weights.bin", "model_config.json", "README.md"} <= {p.name for p in package.iterdir()})
        self.assertFalse((package / "model.safetensors").exists())
        self.assertFalse((package / "config.json").exists())

        tensors = load_file(str(package / "model_weights.bin"))
        expected = model.state_dict()
        if model.config.tie_word_embeddings:
            # Transformers stores a tied head once, under the embedding's name.
            self.assertNotIn("lm_head.weight", tensors)
            expected = {k: v for k, v in expected.items() if k != "lm_head.weight"}
        self.assertEqual(set(tensors), set(expected))
        for name, value in expected.items():
            self.assertTrue(torch.equal(tensors[name], value), name)

        config = json.loads((package / "model_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["architectures"], ["LlamaForCausalLM"])
        for key in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "tie_word_embeddings"):
            self.assertEqual(config[key], getattr(model.config, key), key)
        self.assertIn(f"Converted from {source}.", (package / "README.md").read_text(encoding="utf-8"))

        # Under the Transformers names the package is the source checkpoint again: same logits, bit for bit.
        with tempfile.TemporaryDirectory() as temporary:
            restored = Path(temporary)
            shutil.copyfile(package / "model_weights.bin", restored / "model.safetensors")
            shutil.copyfile(package / "model_config.json", restored / "config.json")
            reloaded = AutoModelForCausalLM.from_pretrained(restored, local_files_only=True).eval()
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            self.assertTrue(torch.equal(reloaded(tokens).logits, model(tokens).logits))

    def test_safetensors_checkpoint_converts_exactly(self):
        for tie in (True, False):
            with self.subTest(tie=tie), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                model = self._tiny_llama(tie)
                model.save_pretrained(root / "checkpoint", safe_serialization=True)
                convert(str(root / "checkpoint"), root / "package")
                self._assert_package_matches(model, root / "package", str(root / "checkpoint"))

    def test_legacy_pytorch_checkpoint_converts_to_safetensors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = self._tiny_llama(tie=False)
            # Transformers 5 saves only safetensors, so the legacy pickled state dict is written directly.
            (root / "checkpoint").mkdir()
            model.config.save_pretrained(root / "checkpoint")
            torch.save(model.state_dict(), root / "checkpoint" / "pytorch_model.bin")
            convert(str(root / "checkpoint"), root / "package")
            self._assert_package_matches(model, root / "package", str(root / "checkpoint"))

    def test_refuses_an_existing_destination_and_leaves_it_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._tiny_llama(tie=True).save_pretrained(root / "checkpoint")
            (root / "package").mkdir()
            (root / "package" / "keep.txt").write_text("mine", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                convert(str(root / "checkpoint"), root / "package")
            self.assertEqual([p.name for p in (root / "package").iterdir()], ["keep.txt"])


if __name__ == "__main__":
    unittest.main()
