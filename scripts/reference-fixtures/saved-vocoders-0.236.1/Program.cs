// Produces TextToSpeech/ReferenceData/vocoders_saved_by_0.236.1.json. Not part of any project of this repository: run it as the
// Program.cs of a net10.0 console project (implicit usings on, nullable off) with the package reference AiDotNet 0.236.1.
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Vocoders;

// Saves small vocoders with the 0.236.1 release: their bytes, a mel spectrogram and the waveform they make of it.
NeuralNetworkArchitecture<double> A() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 16) { RandomSeed = 7 };
var mel = new Tensor<double>(new[] { 1, 4, 3 });
for (int i = 0; i < 12; i++) mel[i] = Math.Sin(i * 0.7) - 1;
var models = new Dictionary<string, VocoderBase<double>>
{
    ["MelGAN"] = new MelGAN<double>(A(), new MelGANOptions { Ngf = 1, UpsampleRates = new[] { 4, 4 }, DiscriminatorWidthDivisor = 16, MelChannels = 4, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, SegmentSize = 512 }),
    ["MultiBandMelGAN"] = new MultiBandMelGAN<double>(A(), new MultiBandMelGANOptions
    {
        MelChannels = 4,
        FftSize = 64,
        WindowSize = 48,
        HopSize = 16,
        SampleRate = 4000,
        UpsampleRates = new[] { 2, 2 },
        UpsampleInitialChannels = 4,
        ResidualLayers = 1,
        DiscriminatorWidthDivisor = 16,
        MelMinFrequency = 0,
        MelMaxFrequency = 2000,
        FullBandFftSizes = new[] { 64 },
        FullBandWindowSizes = new[] { 40 },
        FullBandHopSizes = new[] { 8 },
        SubBandFftSizes = new[] { 32 },
        SubBandWindowSizes = new[] { 16 },
        SubBandHopSizes = new[] { 4 },
        SegmentSize = 512,
    }),
    ["BigVGAN"] = new BigVGAN<double>(A(), new BigVGANOptions
    {
        MelChannels = 4,
        FftSize = 64,
        WindowSize = 64,
        HopSize = 16,
        SampleRate = 4000,
        MelMaxFrequency = 2000,
        UpsampleRates = new[] { 4, 4 },
        UpsampleKernelSizes = new[] { 8, 8 },
        UpsampleInitialChannels = 4,
        ResblockKernelSizes = new[] { 3 },
        ResblockDilationSizes = new[] { new[] { 1 } },
        DiscriminatorPeriods = new[] { 2 },
        DiscriminatorWidthDivisor = 32,
        ResolutionDiscriminatorChannels = 1,
        ResolutionFftSizes = new[] { 64 },
        ResolutionHopSizes = new[] { 8 },
        ResolutionWindowSizes = new[] { 40 },
        SegmentSize = 512,
    }),
    ["Vocos"] = new Vocos<double>(A(), new VocosOptions
    {
        MelChannels = 4,
        FftSize = 64,
        HopSize = 16,
        SampleRate = 4000,
        ConvNeXtDim = 4,
        NumBackboneBlocks = 1,
        IntermediateDim = 8,
        DiscriminatorPeriods = new[] { 2 },
        DiscriminatorWidthDivisor = 32,
        ResolutionDiscriminatorChannels = 1,
        ResolutionFftSizes = new[] { 64 },
        ResolutionHopSizes = new[] { 16 },
        ResolutionWindowSizes = new[] { 64 },
        SegmentSize = 128,
    }),
    ["FreGrad"] = new FreGrad<double>(A(), new FreGradOptions
    {
        MelChannels = 4,
        FftSize = 64,
        WindowSize = 64,
        HopSize = 16,
        SampleRate = 4000,
        MelMinFrequency = 0,
        MelMaxFrequency = 2000,
        ResChannels = 4,
        NumResLayers = 2,
        DilationCycle = 2,
        UpsampleStrides = new[] { 2, 4 },
        CropFrames = 8,
        SamplingSeed = 3,
    }),
};
var all = new Dictionary<string, object> { ["package"] = typeof(MelGAN<>).Assembly.GetName().Version.ToString(), ["mel"] = mel.ToArray() };
foreach (var (name, model) in models)
{
    var wave = model.MelToWaveform(mel).ToArray();
    var bytes = model.Serialize();
    model.SaveModel(name + ".bin");
    Console.WriteLine($"{name}: {bytes.Length} bytes, {new FileInfo(name + ".bin").Length} in the file, options text {System.Text.Encoding.UTF8.GetString(bytes).Contains("NumDiffusionSteps")}");
    all[name] = new { saved = Convert.ToBase64String(File.ReadAllBytes(name + ".bin")), wave };
}
File.WriteAllText("vocoders_saved_by_0.236.1.json", JsonSerializer.Serialize(all));
