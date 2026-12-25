"""wav2vec 2.0 for speech recognition: transformers' Wav2Vec2ForCTC, its tokenizer and its long-audio windows.

Two configurations run in float64: BASE (group-norm feature encoder, post-norm) and LARGE-LV60 (layer norm, pre-norm),
with the released feature encoder and a Transformer of width 16. No state dict is stored: every weight is
Weight(name, i), which Wav2Vec2ModelPaperTests computes too. The fixture records
- logits: two 3200-sample waveforms through the model;
- losses, trained: three Adam steps (lr 1e-3, betas 0.9/0.98) of fine-tuning with the feature encoder frozen on
  transcripts of different lengths, padded with -100, with ctc_loss_reduction "sum" over the batch size (fairseq's
  sentence_avg), and the logits afterwards;
- windows: every 7th logit of a 3.5 s recording read in 1 s windows by the pipeline's chunk_iter and rescale_stride;
- decoding: a frame path, its text and its word offsets from Wav2Vec2CTCTokenizer;
- parameters: the size of wav2vec2-base-960h.
Default: verify; --write: regenerate tests/AiDotNet.Tests/Audio/ReferenceData/wav2vec2_ctc_reference.json.
"""
import argparse
import json
import os
import sys
import tempfile

FIXTURE = "tests/AiDotNet.Tests/Audio/ReferenceData/wav2vec2_ctc_reference.json"
SYMBOLS = ["<pad>", "<s>", "</s>", "<unk>", "|"] + list("ETAONIHSRDLUMWCFGYPBVK'XJQZ")


def weight(name, count):
    import numpy as np
    h = 0
    for ch in name:
        h = (h * 131 + ord(ch)) % 2147483647
    k = np.arange(count, dtype=np.float64)
    v = np.sin((h % 10007) * 0.001 + 0.7548776662466927 * k + 0.0137 * k * np.fmod(k, 97))
    if name.endswith("original0"):
        return 1 + 0.2 * v
    if name.endswith("norm.weight"):
        return 1 + 0.2 * v
    return 0.05 * v if "conv_layers" in name else 0.3 * v


def waveform(row, count):
    import numpy as np
    t = np.arange(count, dtype=np.float64)
    return 0.2 * np.sin(0.05 * t * (row + 1)) + 0.1 * np.sin(1e-5 * t * t) + 0.05 * np.cos(0.31 * t) + 0.02


def compute():
    import torch
    import transformers
    from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    from transformers.pipelines.automatic_speech_recognition import chunk_iter, rescale_stride
    torch.set_default_dtype(torch.float64)

    def case(name, large):
        config = Wav2Vec2Config(vocab_size=32, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                                num_conv_pos_embedding_groups=4, feat_extract_norm="layer" if large else "group", conv_bias=large,
                                do_stable_layer_norm=large, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
                                feat_proj_dropout=0.0, final_dropout=0.0, layerdrop=0.0, apply_spec_augment=False,
                                ctc_loss_reduction="sum", ctc_zero_infinity=True, pad_token_id=0)
        model = Wav2Vec2ForCTC(config).double()
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(torch.from_numpy(weight(n, p.numel())).reshape(p.shape))
        extractor_input = [waveform(0, 3200), waveform(1, 3200)]
        x = extractor_input if not large else Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm(extractor_input, None)
        x = torch.stack([torch.from_numpy(v) for v in x])
        model.eval()
        with torch.no_grad():
            logits = model(x).logits
        kept = []
        for chunk in chunk_iter(waveform(0, 56000), Identity(large), 16000, 2560, 2560):
            with torch.no_grad():
                out = model(torch.from_numpy(chunk["input_values"])[None]).logits[0]
            total, left, right = rescale_stride([chunk["stride"]], 1 / config.inputs_to_logits_ratio)[0]
            kept.append(out[left:total - right])
        windows = torch.cat(kept)

        model.train()
        model.freeze_feature_encoder()
        labels = torch.tensor([[11, 5, 15, 15, 8], [7, 20, -100, -100, -100]])
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3, betas=(0.9, 0.98), eps=1e-8)
        losses = []
        for _ in range(3):
            # transformers computes log_probs in float32; the loss is taken here in float64.
            log_probs = model(x).logits.log_softmax(-1).transpose(0, 1)
            loss = torch.nn.functional.ctc_loss(log_probs, labels[labels >= 0], torch.full((2,), log_probs.shape[0]),
                                                (labels >= 0).sum(-1), blank=0, reduction="sum", zero_infinity=True) / 2
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            trained = model(x).logits
        return {"name": name, "large": large, "frames": logits.shape[1], "logits": logits.flatten().tolist(), "losses": losses,
                "trained": trained.flatten().tolist(), "window_frames": windows.shape[0], "windows": windows.flatten()[::7].tolist()}

    class Identity:
        """The feature extractor chunk_iter calls, in float64."""
        sampling_rate = 16000

        def __init__(self, normalize):
            self.normalize = normalize

        def __call__(self, chunk, sampling_rate, return_tensors, return_attention_mask=False):
            v = Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm([chunk], None)[0] if self.normalize else chunk
            return Values(input_values=v)

    class Values(dict):
        def to(self, dtype):
            return self

    with tempfile.TemporaryDirectory() as folder:
        vocabulary = os.path.join(folder, "vocab.json")
        with open(vocabulary, "w", encoding="utf-8") as f:
            json.dump({s: i for i, s in enumerate(SYMBOLS)}, f)
        tokenizer = Wav2Vec2CTCTokenizer(vocabulary)
        words = "__HHE_LL_LOO||_WW_O'RR__LLDD_|_|AA__"
        path = [0 if ch == "_" else SYMBOLS.index(ch) for ch in words]
        decoded = tokenizer.decode(path, output_word_offsets=True)
        decoding = {"path": path, "text": decoded.text, "words": [[w["word"], int(w["start_offset"]), int(w["end_offset"])] for w in decoded.word_offsets]}

    with torch.device("meta"):
        size = sum(p.numel() for p in Wav2Vec2ForCTC(Wav2Vec2Config()).parameters())
    return {"transformers": transformers.__version__, "torch": torch.__version__, "cases": [case("base", False), case("large", True)],
            "decoding": decoding, "parameters": size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print("wrote", [(c["name"], c["frames"], c["window_frames"], c["losses"]) for c in result["cases"]], result["decoding"], result["parameters"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)
    arrays = ("logits", "losses", "trained", "windows")

    def structure(fixture):
        return [{k: len(v) if k in arrays else v for k, v in c.items()} for c in fixture["cases"]]

    same = stored["decoding"] == result["decoding"] and stored["parameters"] == result["parameters"] \
        and structure(stored) == structure(result) and all(
            abs(x - y) < 1e-10 for a, b in zip(stored["cases"], result["cases"]) for key in arrays for x, y in zip(a[key], b[key]))
    print("fixture matches" if same else "fixture differs")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
