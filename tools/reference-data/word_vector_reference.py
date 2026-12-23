"""Reference values for the word vector trainers from the original C programs.

    python word_vector_reference.py [--write]

Compiles and runs, in a shell with gcc (on Windows: WSL), the programs in the folder the environment variable
WORD_VECTOR_SOURCES names:
  * word2vec.c of tmikolov/word2vec (Apache-2.0), skip-gram and CBOW with hierarchical softmax, a window of 1, one epoch and no
    subsampling, where the program draws no random number that matters. Two lines are changed before compiling: `real` is
    double, and the sigmoid is computed instead of read from a table of 1000 values, so that the values can be compared closely.
  * cooccur.c, glove.c, common.c and common.h of stanfordnlp/GloVe (Apache-2.0), unchanged: symmetric counts in a window of 2,
    one pass over them in file order.
  * fastText/src of facebookresearch/fastText (MIT), commit 1142dc4: skip-gram with n-grams of 3 to 6 letters in 50 buckets,
    otherwise trained and changed like word2vec.c. A small driver prints the vectors, since the program rounds them.
"""
import os
import struct
import subprocess
import sys
import tempfile

import _fixture

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NeuralNetworks/Embeddings/ReferenceData/word-vectors.json"
SENTENCE = "a b c a d b a c e a b d c a b".split()
DIMENSION = 4
RATE = 0.4


def run(folder, script):
    command = ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-c", script] if sys.platform == "win32" else ["bash", "-c", script]
    if sys.platform == "win32":
        drive, rest = os.path.splitdrive(os.path.abspath(folder))
        folder = "/mnt/" + drive[0].lower() + rest.replace("\\", "/")
    command[-1] = f"cd '{folder}' && {script}"
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def source(name):
    with open(os.path.join(os.environ["WORD_VECTOR_SOURCES"], name), encoding="utf-8") as handle:
        return handle.read()


def write(folder, name, text):
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def replaced(text, old, new, count):
    assert text.count(old) == count, f"{old!r} occurs {text.count(old)} times"
    return text.replace(old, new)


def word2vec(folder, cbow):
    code = replaced(source("word2vec.c"), "typedef float real;", "typedef double real;", 1)
    code = replaced(code, "expTable[(int)((f + MAX_EXP) * (EXP_TABLE_SIZE / MAX_EXP / 2))]", "(1 / (1 + exp(-f)))", 4)
    write(folder, "w2v.c", code)
    write(folder, "corpus.txt", " ".join(SENTENCE) + "\n")
    run(folder, "gcc w2v.c -o w2v -lm -pthread -O2 -w && ./w2v -train corpus.txt -output out.bin -save-vocab words.txt "
                f"-size {DIMENSION} -window 1 -sample 0 -hs 1 -negative 0 -cbow {int(cbow)} -iter 1 -threads 1 -min-count 1 "
                f"-alpha {RATE} -binary 1")
    with open(os.path.join(folder, "words.txt"), encoding="utf-8") as handle:
        vocabulary = [(word, int(count)) for word, count in (line.split() for line in handle)]
    with open(os.path.join(folder, "out.bin"), "rb") as handle:
        handle.readline()
        vectors = []
        for word, _ in vocabulary:
            assert handle.read(len(word) + 1) == word.encode() + b" "
            vectors += struct.unpack(f"{DIMENSION}d", handle.read(8 * DIMENSION))
            handle.read(1)
    # InitNet's own generator.
    start, state = [], 1
    for _ in range(len(vocabulary) * DIMENSION):
        state = (state * 25214903917 + 11) % 2 ** 64
        start.append(((state & 0xFFFF) / 65536 - 0.5) / DIMENSION)
    ids = {word: i for i, (word, _) in enumerate(vocabulary)}
    return {"counts": [count for _, count in vocabulary], "sentence": [ids[word] for word in SENTENCE], "dimension": DIMENSION,
            "rate": RATE, "start": start, "vectors": vectors}


def glove(folder):
    for name in ("cooccur.c", "glove.c", "common.c", "common.h"):
        write(folder, name, source(name))
    words = sorted(set(SENTENCE))
    write(folder, "vocab.txt", "".join(f"{word} {SENTENCE.count(word)}\n" for word in words))
    write(folder, "corpus.txt", " ".join(SENTENCE) + "\n")
    run(folder, "gcc cooccur.c common.c -o cooccur -lm -O2 -w && gcc glove.c common.c -o glove -lm -pthread -O2 -w && "
                "./cooccur -symmetric 1 -window-size 2 -vocab-file vocab.txt -memory 1 < corpus.txt > counts.bin && "
                "./glove -input-file counts.bin -vocab-file vocab.txt -save-file v -gradsq-file g -save-init-param 1 -binary 1 "
                f"-threads 1 -iter 1 -vector-size {DIMENSION} -x-max 2 -alpha 0.75 -eta 0.05 -seed 1")

    def doubles(name):
        with open(os.path.join(folder, name), "rb") as handle:
            data = handle.read()
        return list(struct.unpack(f"{len(data) // 8}d", data))

    with open(os.path.join(folder, "counts.bin"), "rb") as handle:
        counts = [list(record) for record in struct.iter_unpack("iid", handle.read())]
    return {"words": len(words), "sentence": [words.index(word) for word in SENTENCE], "dimension": DIMENSION,
            "counts": [[a - 1, b - 1, value] for a, b, value in counts], "start": doubles("v.000.bin"), "vectors": doubles("v.bin")}


DRIVER = """
#include <iostream>
#include "fasttext.h"
int main(int argc, char** argv) {
  std::cout.precision(17);
  for (int epochs = 0; epochs < 2; epochs++) {
    fasttext::Args args;
    args.input = "corpus.txt"; args.model = fasttext::model_name::sg; args.loss = fasttext::loss_name::hs;
    args.dim = 4; args.ws = 1; args.epoch = epochs; args.minCount = 1; args.minn = 3; args.maxn = 6; args.bucket = 50;
    args.thread = 1; args.t = 1e9; args.lr = 0.4; args.lrUpdateRate = 1; args.verbose = 0;
    fasttext::FastText model;
    model.train(args);
    auto words = model.getDictionary();
    auto vectors = model.getInputMatrix();
    if (epochs == 0) {
      for (int i = 0; i < words->nwords(); i++) std::cout << words->getWord(i) << " ";
      std::cout << std::endl;
      for (auto count : words->getCounts(fasttext::entry_type::word)) std::cout << count << " ";
      std::cout << std::endl;
    }
    for (int i = 0; i < vectors->size(0); i++) for (int j = 0; j < vectors->size(1); j++) std::cout << vectors->at(i, j) << " ";
    std::cout << std::endl;
  }
}
"""
SPELLED = "where here there where every here ever where there her".split()


def fasttext(folder):
    names = os.listdir(os.path.join(os.environ["WORD_VECTOR_SOURCES"], "fastText", "src"))
    for name in names:
        code = source(os.path.join("fastText", "src", name))
        if name == "real.h":
            code = replaced(code, "typedef float real;", "typedef double real;", 1)
        if name == "meter.cc":  # only counts scores; does not compile with double
            code = replaced(code, "std::min(std::exp(prediction.first), 1.0f)", "std::min(std::exp(prediction.first), 1.0)", 1)
        if name == "loss.cc":
            code = replaced(code, "return t_sigmoid_[i];", "return 1.0 / (1.0 + std::exp(-x));", 1)
        write(folder, name, code)
    write(folder, "driver.cpp", DRIVER)
    write(folder, "corpus.txt", " ".join(SPELLED) + "\n")
    run(folder, "rm -f main.cc && g++ -std=c++17 -O1 -w -pthread *.cc driver.cpp -o driver && ./driver > out.txt")
    with open(os.path.join(folder, "out.txt"), encoding="utf-8") as handle:
        words, counts, start, vectors = (line.split() for line in handle)
    return {"words": words, "counts": [int(c) for c in counts], "sentence": [words.index(w) for w in SPELLED + ["</s>"]],
            "dimension": 4, "buckets": 50, "rate": 0.4, "start": [float(v) for v in start], "vectors": [float(v) for v in vectors]}


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    cases = {}
    for name, compute in {"skipgram": lambda f: word2vec(f, False), "cbow": lambda f: word2vec(f, True), "glove": glove,
                          "fasttext": fasttext}.items():
        with tempfile.TemporaryDirectory(dir=os.environ.get("WORD_VECTOR_SCRATCH")) as folder:
            cases[name] = compute(folder)
    if args.write:
        _fixture.save(FIXTURE, {"cases": cases}, __file__)
        return
    comparison, committed = _fixture.Comparison("word vectors"), _fixture.load(FIXTURE)["cases"]
    for name, data in cases.items():
        for key in ("start", "vectors"):
            comparison.floats(f"{name} {key}", committed[name][key], data[key], 1e-12, dtype="float64")
    comparison.report(exact=False)


if __name__ == "__main__":
    main()
