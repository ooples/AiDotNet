import fnmatch
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
