using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.CodecBased;

// Saves a small ProDiff, trained for a few steps, and a small Bark with the 0.236.1 release, and the mel spectrogram ProDiff makes.
var tokens = new Tensor<double>(new[] { 3 });
for (int i = 0; i < 3; i++) tokens[i] = i + 1;
var proDiff = new ProDiff<double>(
    new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 4) { RandomSeed = 11 },
    new ProDiffOptions
    {
        VocabSize = 8,
        MaxTextLength = 8,
        EncoderDim = 4,
        HiddenDim = 4,
        NumHeads = 2,
        NumEncoderLayers = 1,
        FftFilterSize = 4,
        PrenetLayers = 1,
        DropoutRate = 0,
        VariancePredictorFilterSize = 4,
        VariancePredictorDropout = 0,
        NumPitchBins = 4,
        NumEnergyBins = 4,
        DenoiserLayers = 1,
        DenoiserChannels = 4,
        MelChannels = 4,
        FftSize = 64,
        HopSize = 16,
        SampleRate = 8000,
    });
var mel = new Tensor<double>(new[] { 7, 4 });
for (int i = 0; i < mel.Length; i++) mel[i] = Math.Sin(i * 0.7) - 3;
var pitch = new Tensor<double>(new[] { 7 });
var energy = new Tensor<double>(new[] { 7 });
for (int i = 0; i < 7; i++) { pitch[i] = 150 + 5 * i; energy[i] = 1 + 0.1 * i; }
for (int i = 0; i < 10; i++)
    proDiff.Train(new AiDotNet.TextToSpeech.TtsTrainingSample<double> { Tokens = tokens, Mel = mel, Durations = new[] { 2, 3, 2 }, Pitch = pitch, Energy = energy });
var spectrogram = proDiff.Predict(tokens);
proDiff.SaveModel("prodiff.bin");
Console.WriteLine($"ProDiff {new FileInfo("prodiff.bin").Length} bytes, [{string.Join(", ", spectrogram.Shape.ToArray())}], {spectrogram[0]}");

var bark = new BarkModel<float>(BarkOptions.TinyForTests(), seed: 5);
bark.PredictSemanticLogits(new[] { 1, 2, 3 });
bark.SaveModel("bark.bin");
Console.WriteLine($"Bark {new FileInfo("bark.bin").Length} bytes");

File.WriteAllText("speech_models_saved_by_0.236.1.json", JsonSerializer.Serialize(new Dictionary<string, object>
{
    ["package"] = typeof(ProDiff<>).Assembly.GetName().Version.ToString(),
    ["ProDiff"] = new { saved = Convert.ToBase64String(File.ReadAllBytes("prodiff.bin")), tokens = tokens.ToArray(), mel = spectrogram.ToArray(), shape = spectrogram.Shape.ToArray() },
    ["Bark"] = new { saved = Convert.ToBase64String(File.ReadAllBytes("bark.bin")) },
}));
