"""Convert a Hugging Face causal language model to an AiDotNet model package."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from packaging.version import Version
from transformers import AutoModelForCausalLM


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt", "added_tokens.json",
                   "chat_template.json", "chat_template.jinja")
NAMED_CHAT_TEMPLATES = "chat_templates/*.jinja"


def convert(source: str, destination: Path, revision: str | None = None) -> None:
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")

    source_dir = Path(source)
    local = source_dir.is_dir()
    if not local:
        source_dir = Path(snapshot_download(
            source, revision=revision,
            allow_patterns=["config.json", "preprocessor_config.json", *TOKENIZER_FILES,
                            NAMED_CHAT_TEMPLATES, "README.md", "LICENSE*"],
        ))
        # Fetch the matching weights even if the requested branch advances during conversion.
        revision = source_dir.name
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=None if local else revision, local_files_only=local,
        use_safetensors=True if Version(torch.__version__) < Version("2.6") else None,
        weights_only=True, torch_dtype="auto",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        package = Path(temporary) / "package"
        # Transformers chooses the canonical name for tied embeddings when saving the state dict.
        model.save_pretrained(package, safe_serialization=True, max_shard_size=sys.maxsize)
        (package / "model.safetensors").rename(package / "model_weights.bin")
        (package / "config.json").rename(package / "model_config.json")
        for name in ("preprocessor_config.json", *TOKENIZER_FILES, "README.md"):
            if (source_dir / name).is_file():
                shutil.copyfile(source_dir / name, package / name)
        for template in source_dir.glob(NAMED_CHAT_TEMPLATES):
            if template.is_file():
                template_dir = package / "chat_templates"
                template_dir.mkdir(exist_ok=True)
                shutil.copyfile(template, template_dir / template.name)
        for license_file in source_dir.glob("LICENSE*"):
            if license_file.is_file():
                shutil.copyfile(license_file, package / license_file.name)
        if not (package / "README.md").exists():
            (package / "README.md").write_text(
                f"# {model.config.model_type} model package\n\nConverted from {source}.\n",
                encoding="utf-8",
            )
        package.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("destination", type=Path, help="New package directory")
    parser.add_argument("--revision", help="Commit, tag, or branch for a Hub model ID")
    args = parser.parse_args()
    convert(args.source, args.destination, args.revision)
