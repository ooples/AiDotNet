"""Builds the MeloTTS Japanese front end's embedded resource.

- bert-base-japanese-v3-vocab.txt.gz (src/Tokenization/Resources): tohoku-nlp/bert-base-japanese-v3's WordPiece
  vocabulary (Apache-2.0), verbatim.

Default: verify the committed files byte for byte; --write: regenerate them.
"""
import argparse
import glob
import gzip
import io
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
TOKENIZATION = os.path.join(ROOT, "Tokenization", "Resources")


def gz(data):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as handle:
        handle.write(data)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the resources (default: verify them)")
    args = parser.parse_args()
    vocab = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--tohoku-nlp--bert-base-japanese-v3/snapshots/*/vocab.txt"))[0]
    outputs = {}
    outputs[os.path.join(TOKENIZATION, "bert-base-japanese-v3-vocab.txt.gz")] = gz(open(vocab, "rb").read())
    if args.write:
        for path, blob in outputs.items():
            with open(path, "wb") as handle:
                handle.write(blob)
        print(f"wrote {len(outputs)} resources")
        return
    failures = [os.path.basename(p) for p, blob in outputs.items() if open(p, "rb").read() != blob]
    if failures:
        raise SystemExit("differ: " + ", ".join(failures))
    print("all resources match")


if __name__ == "__main__":
    main()
