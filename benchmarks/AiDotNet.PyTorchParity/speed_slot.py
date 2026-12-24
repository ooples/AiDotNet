"""Measure models one by one on the reserved GPU and write a speed receipt for each complete, clean measurement.

A model is skipped when the machine is busy. When anyone else needs the machine during a measurement, that measurement is
thrown away and the slot ends. verification/speed holds the receipts after the workflow has signed them.

Usage: python speed_slot.py --models "AiDotNet.NeuralNetworks.ResNetNetwork`1" --minutes 240 --clock 1800 \
       --hold-file D:/gpu-slots/hold --output speed-evidence"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import run_matrix
from slot_guard import SlotClosed, SlotGuard, window_end

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
# The measured rows of each model class. A model needs every row it is listed with.
ROWS = {
    "AiDotNet.NeuralNetworks.FeedForwardNeuralNetwork`1": ["mlp"],
    "AiDotNet.NeuralNetworks.ConvolutionalNeuralNetwork`1": ["cnn"],
    "AiDotNet.NeuralNetworks.LSTMNeuralNetwork`1": ["lstm"],
    "AiDotNet.NeuralNetworks.GRUNeuralNetwork`1": ["gru"],
    "AiDotNet.NeuralNetworks.Transformer`1": ["transformer"],
    "AiDotNet.NeuralNetworks.ResNetNetwork`1": ["resnet18", "resnet50"],
    "AiDotNet.NeuralNetworks.VGGNetwork`1": ["vgg11"],
    "AiDotNet.NeuralNetworks.MobileNetV2Network`1": ["mobilenetv2"],
    "AiDotNet.NeuralNetworks.DenseNetNetwork`1": ["densenet121"],
    "AiDotNet.NeuralNetworks.VisionTransformer`1": ["vit"],
    # A token or predictor stage is useful in the matrix but cannot sign off a complete model.
    **{model: [spec["row"]] for model, spec in run_matrix.PILOTS.items() if spec["scope"] == "model"},
    "AiDotNet.NeuralNetworks.GraphNeuralNetwork`1": ["gcn"],
    "AiDotNet.NeuralNetworks.GraphAttentionNetwork`1": ["gat"],
    "AiDotNet.Diffusion.DDPMModel`1": ["ddpm"],
    "AiDotNet.Audio.Whisper.WhisperModel`1": ["whisper-tiny"],
    "AiDotNet.Audio.SpeechRecognition.Wav2Vec2Model`1": ["wav2vec2-base"],
    "AiDotNet.TextToSpeech.Vocoders.HiFiGAN`1": ["hifigan-v1"],
    "AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN.FasterRCNN`1": ["faster-rcnn"],
}
# The upper limit seen for one model; none starts later than this before the end.
MODEL_MINUTES = 30


def text_hash(path):
    """SHA-256 of the text with LF line endings, so every checkout gives the same value."""
    # Match Get-TextHash exactly: remove the UTF-8 BOM and replace CRLF once.
    # read_text() would also translate standalone CR characters in the source.
    text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sources(model):
    """Include shared runtime and benchmark inputs as well as the model declaration."""
    name = model.rsplit(".", 1)[1].split("`")[0]
    git = ["git", "-C", str(REPOSITORY)]
    found = subprocess.check_output(git + ["grep", "-lE", rf"\bclass {name}<", "--", "src/*.cs"], text=True)
    manifest = REPOSITORY / "tools/ModelDone/speed-sources.json"
    rules = json.loads(manifest.read_text(encoding="utf-8-sig"))
    patterns = rules["shared"] + rules["models"].get(name, [])
    # A stale or misspelled dependency pattern must not silently shrink the evidence.
    helpers = subprocess.check_output(git + ["ls-files", "--error-unmatch", "--", *patterns], text=True)
    paths = set(found.splitlines()) | set(helpers.splitlines())
    return {path: text_hash(REPOSITORY / path) for path in sorted(paths)}


def peak_memory(directory, row, configuration):
    """The highest device memory of any launch's training, in MB, from the process's own allocator."""
    peaks = []
    for path in directory.glob(f"{configuration}-*-cuda-{row}.json"):
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        ai = configuration == "aidotnet"
        training = report["Results" if ai else "results"][0]["Training" if ai else "training"]
        peaks.append((training["Resources"] if ai else training["resources"]).get("GpuAllocatedMbPeak" if ai else "gpu_allocated_mb_peak"))
    return max((p for p in peaks if p is not None), default=None)


def receipt(model, directory):
    """The receipt of one run directory. Raise when the run is not a complete, clean comparison."""
    if model not in ROWS:
        raise ValueError(f"No full-model speed workload for {model}")
    info = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    rows, problems = run_matrix.collect(directory)
    if problems:
        raise ValueError("; ".join(problems))
    if set(info["models"]) != set(ROWS[model]) or info["launches"] != run_matrix.DEFAULT_LAUNCHES or info["smoke"]:
        raise ValueError(f"The run is not the full measurement of {model}.")
    if info["ai"]["changes"]:
        raise ValueError("The measured checkout has uncommitted changes.")
    measurements = []
    for row in run_matrix.summarize(rows, info["launches"]):
        if row["flags"]:
            raise ValueError(f"{row['model']} {row['operation']} {row['batch']}: {row['flags']}")
        measurements.append(dict(
            row=row["model"], operation=row["operation"], batch=row["batch"], launches=row["launches"], parameters=row["ai_parameters"],
            aiDotNetMs=row["ai_median_ms"], pytorchMs=row["torch_median_ms"], pytorchConfiguration=row["torch_configuration"],
            aiDotNetPeakMb=peak_memory(directory, row["model"], "aidotnet"),
            pytorchPeakMb=peak_memory(directory, row["model"], row["torch_configuration"])))
    if model in run_matrix.PILOTS:
        spec = run_matrix.PILOTS[model]
        expected = {("train", spec["batch"]), *(("inference", n) for n in spec["inference"])}
        if (info.get("devices") != ["cuda"] or any(r["device"] != "cuda" for r in rows)
                or info.get("rowArguments", {}).get(spec["row"]) != run_matrix.row_arguments(spec["row"], smoke=False)
                or len(measurements) != len(expected)
                or any(item["row"] != spec["row"] or item["launches"] != run_matrix.DEFAULT_LAUNCHES for item in measurements)
                or {(item["operation"], item["batch"]) for item in measurements} != expected):
            raise ValueError(f"Missing or unexpected full-model CUDA measurements for {model}")
    libraries = json.loads((directory / "assemblies.json").read_text(encoding="utf-8"))["tensorsLibrary"]
    return dict(schema=1, model=model, commit=info["ai"]["commit"], measured=info["started"], gpu=info["gpu"], cpu=info["cpu"],
                clockMhz=info["clockLockRequest"]["sm"], tensors=sorted(libraries), torch=info["torch"], precision="fp32",
                sources=sources(model), measurements=measurements)


def measure(model, arguments, end):
    """Run the matrix for MODEL. Return its receipt."""
    parent = arguments.output / "runs" / file_name(model)
    done = subprocess.run([sys.executable, str(HERE / "run_matrix.py"), "--models", *ROWS[model], "--devices", "cuda",
                           "--lock-gpu-clock", str(arguments.clock), "--hold-file", str(arguments.hold_file),
                           "--slot-end", end.isoformat(), "--output", str(parent)])
    if done.returncode == run_matrix.SLOT_CLOSED:
        raise SlotClosed("the slot closed during the measurement")
    if done.returncode != 0:
        raise ValueError(f"run_matrix.py exited {done.returncode}")
    (protocol,) = parent.glob("*/protocol.json")
    return receipt(model, protocol.parent)


def file_name(model):
    return model.replace("`", "-")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, choices=list(ROWS))
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--clock", type=int, required=True)
    parser.add_argument("--hold-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    gpu_id = run_matrix.sole_visible_gpu_id()
    try:
        end = min(window_end(timedelta(minutes=MODEL_MINUTES)), datetime.now(timezone.utc) + timedelta(minutes=arguments.minutes))
    except SlotClosed as reason:
        print(f"Nothing measured: {reason}", flush=True)
        return 0
    guard = SlotGuard(gpu_id, arguments.hold_file, end - timedelta(minutes=MODEL_MINUTES))
    failed = False
    for model in arguments.models:
        try:
            guard.require_free()
        except SlotClosed as reason:
            print(f"{model}: skipped, {reason}", flush=True)
            continue
        try:
            result = measure(model, arguments, end)
        except SlotClosed as reason:
            print(f"{model}: thrown away, {reason}", flush=True)
            break
        except ValueError as error:
            print(f"{model}: no receipt, {error}", flush=True)
            failed = True
            continue
        path = arguments.output / "receipts" / f"{file_name(model)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"{model}: measured", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
