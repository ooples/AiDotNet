using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Vocoder modules against the official code's values (tools/reference-data/gan_vocoder_modules_reference.py), and
/// the training settings the vocoders share.</summary>
public class VocoderReferenceRecipeTests
{
    private static readonly IEngine Engine = AiDotNetEngine.Current;

    private static JsonDocument Reference() => JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
        "TextToSpeech", "ReferenceData", "gan_vocoder_modules_reference.json")));

    private static double[] Values(JsonElement item) => item.EnumerateArray().Select(x => x.GetDouble()).ToArray();

    private static Tensor<double> Vector(JsonElement item)
    {
        var values = Values(item);
        return new Tensor<double>(values, new[] { values.Length });
    }

    private static void Close(double[] actual, JsonElement expected, double tolerance, string name)
    {
        var want = Values(expected);
        Assert.Equal(want.Length, actual.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(Math.Abs(actual[i] - want[i]) <= tolerance * Math.Max(1, Math.Abs(want[i])), $"{name}[{i}]: {actual[i]:R}, reference {want[i]:R}.");
    }

    private static void Load(IReadOnlyList<LayerBase<double>> layers, JsonElement weights)
    {
        Assert.Equal(weights.GetArrayLength(), layers.Count);
        for (int i = 0; i < layers.Count; i++)
        {
            // The reference stores the direction, gain and bias. Spectral normalization's
            // persistent power-iteration buffers are outside that trainable parameter list.
            var data = Values(weights[i]);
            int offset = 0;
            var tensors = new List<Tensor<double>>();
            foreach (var parameter in layers[i].GetTrainableParameters())
            {
                tensors.Add(new Tensor<double>(data.AsSpan(offset, parameter.Length).ToArray(), parameter.Shape.ToArray()));
                offset += parameter.Length;
            }
            Assert.Equal(data.Length, offset);
            layers[i].CopyTrainableParametersFrom(tensors);
        }
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        inputSize: 8, outputSize: 16) { RandomSeed = 7 };

    private static Tensor<double> Recording(int samples = 700)
        => new(Enumerable.Range(0, samples).Select(i => 0.4 * Math.Sin(0.35 * i) + 0.2 * Math.Sin(0.96 * i)).ToArray(), new[] { samples });

    [Fact]
    public void MelGanGenerator_WithTheReferencesWeights_GivesTheReferencesWaveform()
    {
        using var document = Reference();
        var item = document.RootElement.GetProperty("melgan");
        var generator = new MelGanGenerator<double>(Engine, 2, 16, new[] { 8, 8, 2, 2 }, 1);
        Load(generator.Layers, item.GetProperty("weights"));
        var wave = generator.Forward(new Tensor<double>(Values(item.GetProperty("mel")), new[] { 1, 2, 5 }));
        Close(wave.ToArray(), item.GetProperty("wave"), 1e-10, "waveform");
    }

    [Fact]
    public void VocosResolutionDiscriminator_MatchesTheReferencesScoresFeaturesAndGradient()
    {
        using var document = Reference();
        var item = document.RootElement.GetProperty("vocos");
        var discriminator = new MultiBandSpectrogramDiscriminators<double>(Engine, new[] { 32 }, new[] { 8 }, new[] { 32 }, 2);
        Load(discriminator.Layers, item.GetProperty("weights"));
        var fake = Vector(item.GetProperty("fake"));
        var real = discriminator.Forward(Vector(item.GetProperty("real")))[0];
        using var tape = new GradientTape<double>();
        var (score, features) = discriminator.Forward(fake)[0];
        Close(score.ToArray(), item.GetProperty("score"), 1e-9, "score");
        var expected = item.GetProperty("features");
        Assert.Equal(expected.GetArrayLength(), features.Count);
        for (int i = 0; i < features.Count; i++) Close(features[i].ToArray(), expected[i], 1e-9, $"feature {i}");
        Tensor<double> Mean(Tensor<double> x) => Engine.ReduceMean(x, Enumerable.Range(0, x.Rank).ToArray(), false);
        var loss = Mean(score);
        for (int i = 0; i < features.Count; i++)
            loss = Engine.TensorAdd(loss, Mean(Engine.TensorAbs(Engine.TensorSubtract(features[i], real.Features[i]))));
        Assert.Equal(item.GetProperty("loss").GetDouble(), loss[0], 9);
        Close(tape.ComputeGradients(loss, sources: new[] { fake })[fake].ToArray(), item.GetProperty("gradient"), 1e-8, "gradient");
    }

    [Fact]
    public void FreGradFilters_MatchTheReferences()
    {
        using var document = Reference();
        var item = document.RootElement.GetProperty("fregrad");
        foreach (var (input, output, cutoff) in new[] { ("levels", "filtered_levels", 15.0), ("low", "filtered_low", 5.0), ("high", "filtered_high", 5.0) })
        {
            var values = Values(item.GetProperty(input));
            BandPass.Apply(values, 0, values.Length, cutoff);
            Close(values, item.GetProperty(output), 1e-10, output);
        }
    }

    [Fact]
    public void FreGradDefaults_GiveTheOfficialPriorsAndFilteredWaveform()
    {
        using var document = Reference();
        var item = document.RootElement.GetProperty("fregrad");

        // The official data set's path from a mel spectrogram to the two priors, with our default options.
        var options = new FreGradOptions { EnergyMin = 0.0241, ResChannels = 4, NumResLayers = 2 };
        using var model = FreGradPaperTests.CreateProbe(options);
        var std = model.PriorStd(new Tensor<double>(Values(item.GetProperty("mel")), new[] { 1, 80, 12 })).ToArray();
        int repeat = std.Length / 24;
        var perFrame = Enumerable.Range(0, 24).Select(i => std[i * repeat]).ToArray();
        Close(perFrame.Take(12).ToArray(), item.GetProperty("prior_low"), 1e-10, "low prior");
        Close(perFrame.Skip(12).ToArray(), item.GetProperty("prior_high"), 1e-10, "high prior");

        // Generated sub-bands: the official filter, then the inverse Haar transform.
        var low = Values(item.GetProperty("filtered_low"));
        var high = Values(item.GetProperty("filtered_high"));
        var wave = model.Waveform(new Tensor<double>(Values(item.GetProperty("low")).Concat(Values(item.GetProperty("high"))).ToArray(),
            new[] { 1, 2, low.Length })).ToArray();
        Assert.Equal(2 * low.Length, wave.Length);
        for (int i = 0; i < low.Length; i++)
        {
            Assert.Equal((low[i] + high[i]) / Math.Sqrt(2), wave[2 * i], 10);
            Assert.Equal((low[i] - high[i]) / Math.Sqrt(2), wave[2 * i + 1], 10);
        }
    }

    [Fact]
    public void FreGradPriorFilter_IsAnOption()
    {
        double[] Std(bool filter)
        {
            var options = FreGradPaperTests.Options();
            options.FilterPrior = filter;
            using var model = new FreGrad<double>(Architecture(), options);
            var mel = new Tensor<double>(Enumerable.Range(0, options.MelChannels * 6).Select(i => -2 + Math.Sin(i * 0.8)).ToArray(),
                new[] { 1, options.MelChannels, 6 });
            return model.PriorStd(mel).ToArray();
        }
        Assert.NotEqual(Std(false), Std(true));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void MelGanResidualOutputKernel_IsAnOption(int kernel)
    {
        var options = MelGANPaperTests.Options();
        options.ResidualOutputKernelSize = kernel;
        using var model = new MelGAN<double>(Architecture(), options);
        // Per stage: the upsampler, then three residual blocks of a dilated, an output and a shortcut convolution.
        var second = Assert.IsType<NormedConv1DLayer<double>>(model.GeneratorLayers[3]);
        Assert.Equal(kernel, second.GetTrainableParameters()[0].Shape[3]);
        Assert.Equal(kernel, new MelGANOptions(options).ResidualOutputKernelSize);
    }

    private static VocoderBase<double> Vocoder(string name) => name switch
    {
        "APNet" => new APNet<double>(Architecture(), new APNetOptions
        {
            MelChannels = 8, FftSize = 64, HopSize = 16, WindowSize = 32, SampleRate = 4000, MelMaxFrequency = 2000, Channels = 8,
            ResblockKernelSizes = [3, 5], ResblockDilationSizes = [[1, 3], [1, 3]], DiscriminatorPeriods = [2, 3],
            DiscriminatorWidthDivisor = 32, SegmentSize = 512,
        }),
        "APNet2" => new APNet2<double>(Architecture(), new APNet2Options
        {
            MelChannels = 8, FftSize = 64, HopSize = 16, WindowSize = 64, SampleRate = 4000, MelMaxFrequency = 2000,
            ConvNeXtChannels = 8, ConvNeXtIntermediateChannels = 16, NumConvNeXtBlocks = 2, DiscriminatorPeriods = [2, 3],
            DiscriminatorWidthDivisor = 32, ResolutionFftSizes = [64, 128], ResolutionHopSizes = [16, 32], ResolutionWindowSizes = [64, 128],
            SegmentSize = 512,
        }),
        "BigVGAN" => new BigVGAN<double>(Architecture(), new BigVGANOptions
        {
            MelChannels = 8, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, MelMaxFrequency = 2000,
            UpsampleRates = [4, 4], UpsampleKernelSizes = [8, 8], UpsampleInitialChannels = 16, ResblockKernelSizes = [3],
            ResblockDilationSizes = [[1, 3]], DiscriminatorPeriods = [2, 3], DiscriminatorWidthDivisor = 32,
            ResolutionDiscriminatorChannels = 4, ResolutionFftSizes = [64, 128], ResolutionHopSizes = [8, 16], ResolutionWindowSizes = [40, 80],
            SegmentSize = 512,
        }),
        "ISTFTNet" => new ISTFTNet<double>(Architecture(), new ISTFTNetOptions
        {
            MelChannels = 8, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, MelMaxFrequency = 2000,
            UpsampleRates = [2, 2], UpsampleKernelSizes = [4, 4], UpsampleInitialChannels = 16, ResblockKernelSizes = [3],
            ResblockDilationSizes = [[1, 3]], DiscriminatorPeriods = [2, 3], DiscriminatorWidthDivisor = 32, SegmentSize = 512,
        }),
        "MultiBandMelGAN" => new MultiBandMelGAN<double>(Architecture(), new MultiBandMelGANOptions
        {
            MelChannels = 8, FftSize = 64, WindowSize = 48, HopSize = 16, SampleRate = 4000, UpsampleRates = [2, 2],
            UpsampleInitialChannels = 16, ResidualLayers = 2, DiscriminatorWidthDivisor = 16, MelMinFrequency = 0, MelMaxFrequency = 2000,
            FullBandFftSizes = [64, 128], FullBandWindowSizes = [40, 80], FullBandHopSizes = [8, 16],
            SubBandFftSizes = [32, 16], SubBandWindowSizes = [16, 8], SubBandHopSizes = [4, 2], SegmentSize = 512,
        }),
        _ => new MelGAN<double>(Architecture(), MelGANPaperTests.Options()),
    };

    [Theory]
    [InlineData("APNet")]
    [InlineData("APNet2")]
    [InlineData("BigVGAN")]
    [InlineData("ISTFTNet")]
    [InlineData("MultiBandMelGAN")]
    [InlineData("MelGAN")]
    public void Optimizers_DoNotClip_WhereTheReferenceDoesNot(string name)
    {
        using var model = Vocoder(name);
        var create = typeof(GanVocoderBase<double>).GetMethod("CreatePaperOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingMethodException("CreatePaperOptimizer");
        foreach (var group in new[] { "generator", "discriminator" })
        {
            var optimizer = Assert.IsAssignableFrom<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>(create.Invoke(model, new object[] { group }));
            var settings = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
            Assert.False(settings.EnableGradientClipping, $"{name}'s {group} optimizer clips at {settings.MaxGradientNorm}.");
        }
    }

    [Theory]
    [InlineData("APNet")]
    [InlineData("APNet2")]
    [InlineData("BigVGAN")]
    [InlineData("ISTFTNet")]
    [InlineData("MultiBandMelGAN")]
    [InlineData("MelGAN")]
    public void SameSeeds_GiveTheSameWeights_AndTheObjectiveOfARecordingRepeats(string name)
    {
        using var first = Vocoder(name);
        using var second = Vocoder(name);
        Assert.Equal(first.GetParameters().ToArray(), second.GetParameters().ToArray());
        var sample = new TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1 }), Audio = Recording() };
        double objective = first.EvaluateTrainingObjective(sample);
        Assert.True(objective > 0 && objective < 1e6, $"The objective is {objective}.");
        Assert.Equal(objective, first.EvaluateTrainingObjective(sample));
        Assert.Equal(objective, second.EvaluateTrainingObjective(sample));
    }

    [Theory]
    [InlineData(typeof(DiffWaveOptions), "ResChannels")]
    [InlineData(typeof(PriorGradOptions), "ResChannels")]
    [InlineData(typeof(WaveNetOptions), "ResidualChannels")]
    [InlineData(typeof(WaveRNNOptions), "RnnDim")]
    public void LegacyWidthIsUsedOnlyWhenNativeWidthIsAbsent(Type type, string native)
    {
        int Read(string json) => (int)type.GetProperty(native)!.GetValue(
            Newtonsoft.Json.JsonConvert.DeserializeObject(json, type))!;
        Assert.Equal(29, Read("{'hiddenDim':29}"));
        Assert.Equal(17, Read($"{{'HiddenDim':29,'{native}':17}}"));
        Assert.Equal(17, Read($"{{'{native.ToLowerInvariant()}':17,'HiddenDim':29}}"));
    }

    private sealed class FloatProbe : DiffWave<float>
    {
        public FloatProbe() : base(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 16), DiffWavePaperTests.Options()) { }

        public Tensor<float> Normalize(Tensor<float> audio) => NormalizeRecording(audio);
    }

    [Fact]
    public void QuietRecording_NormalizesEvenWhenTheGainExceedsFloatRange()
    {
        using var model = new FloatProbe();
        var audio = new Tensor<float>(new[] { 16 });
        audio[0] = 1e-40f;
        var normalized = model.Normalize(audio);
        Assert.Equal(0.95f, normalized[0], 5);
        Assert.Equal(0f, normalized[1]);
    }

    [Fact]
    public void ParallelWaveGan_RecordingObjectiveAccountsForConditioningContext()
    {
        var options = ParallelWaveGANPaperTests.Options();
        options.AuxContextWindow = 2;
        using var model = new ParallelWaveGAN<double>(Architecture(), options);
        var sample = new TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1 }), Audio = Recording(1024) };
        double objective = model.EvaluateTrainingObjective(sample);
        Assert.False(double.IsNaN(objective) || double.IsInfinity(objective)); // double.IsFinite does not exist on net471.
        Assert.Equal(objective, model.EvaluateTrainingObjective(sample));
    }

    [Fact]
    public void VocoderOptions_HoldOnlyWhatEveryVocoderShares()
    {
        var shared = typeof(VocoderOptions).GetProperties(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly).Select(p => p.Name);
        Assert.Equal(new[] { "FftSize", "HopSize", "LearningRate", "MelChannels", "OnnxOptions", "SampleRate", "WeightDecay" },
            shared.OrderBy(n => n, StringComparer.Ordinal));
    }
}
