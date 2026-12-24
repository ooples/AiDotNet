using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.TextToSpeech.FlowDiffusion;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public class MaskGctOptionConstraintTests
{
    [Theory]
    [InlineData(0.5)]
    [InlineData(2.5)]
    public void DurationPredictionUsesAlignedPromptAndConfiguredGuidance(double guidance)
    {
        var options = Options();
        options.DurationMode = MaskGctDurationMode.Predictor;
        options.DurationGuidance = guidance;
        options.DurationSteps = 4;
        options.DurationMultiplier = 1000;
        using var model = new MaskGCT<double>(Architecture(), options);
        model.SetTrainingMode(false);
        var prompt = new[] { 1, 2 };
        var durations = new[] { 5, 7 };
        var target = new[] { 3, 4, 5, 6 };
        var random = new Random(1337);
        var noise = target.Select(_ => MaskGCT<double>.Normal(random)).ToArray();
        var expected = model.DurationPredictor.Generate(prompt, durations, target, options.DurationSteps, guidance, noise);
        Assert.Equal(Math.Max(1, (int)(expected.Sum() * options.DurationMultiplier)),
            model.TargetLength(prompt, target, 3840, new Random(1337), durations));
    }

    [Fact]
    public void DurationPredictionRejectsInvalidPromptAlignment()
    {
        var options = Options();
        options.DurationMode = MaskGctDurationMode.Predictor;
        using var model = new MaskGCT<double>(Architecture(), options);
        Assert.Throws<ArgumentException>(() => model.TargetLength(new[] { 1, 2 }, new[] { 3 }, 640, new Random(1), new[] { 1 }));
        Assert.Throws<ArgumentException>(() => model.TargetLength(new[] { 1, 2 }, new[] { 3 }, 640, new Random(1), new[] { -1, 1 }));
    }

    [Fact]
    public void QuantizerCountRequiresOneDecodingSchedulePerLayer()
    {
        var options = Options(2);
        options.NumQuantizers = 3;
        var error = Assert.Throws<ArgumentException>(() => new MaskGCT<double>(Architecture(), options));
        Assert.Contains("SemanticToAcousticSteps", error.Message);
    }

    [Fact]
    public void PairedQuantizerAndScheduleChangesResizeAndRunTheActualAcousticModels()
    {
        long Run(int quantizers)
        {
            using var model = new MaskGCT<double>(Architecture(), Options(quantizers));
            model.SetTrainingMode(false);
            var random = new Random(1337);
            var codes = model.Acoustic(new[] { 0, 1, 2, 3, 4, 5 }, new int[2, quantizers],
                count => Enumerable.Range(0, count).Select(_ => random.NextDouble()).ToArray());
            Assert.Equal(4, codes.GetLength(0));
            Assert.Equal(quantizers, codes.GetLength(1));
            Assert.All(codes.Cast<int>(), code => Assert.InRange(code, 0, 15));
            return model.GetParameters().Length;
        }
        Assert.True(Run(3) > Run(2));
    }

    [Fact]
    public void AcousticTemperatureProbeChangesOnlyTheActualMultistepAcousticCodes()
    {
        const string option = nameof(MaskGCTOptions.SemanticToAcousticTemperature);
        var options = Options();
        OptionSensitivityFixtureSetup.PrepareOptions(options, option);
        using var model = new MaskGCT<double>(Architecture(), options);
        model.SetTrainingMode(false);
        Assert.NotEqual(OptionSensitivityFixtureSetup.ControlGroup(model, option),
            OptionSensitivityFixtureSetup.ControlGroup(model, nameof(MaskGCTOptions.TextToSemanticTemperature)));

        var baseline = OptionSensitivityFixtureSetup.MaskGctSampling(model, true);
        var replay = OptionSensitivityFixtureSetup.MaskGctSampling(model, true);
        var codes = Assert.IsType<int[,]>(baseline.Acoustic).Cast<int>().ToArray();
        Assert.Equal(32 * options.NumQuantizers, codes.Length);
        Assert.All(codes, code => Assert.InRange(code, 0, options.CodebookSize - 1));
        Assert.Equal(codes, replay.Acoustic!.Cast<int>().ToArray());
        options.SemanticToAcousticTemperature *= 2;
        var hotter = OptionSensitivityFixtureSetup.MaskGctSampling(model, true);
        Assert.Equal(baseline.Semantic, hotter.Semantic);
        Assert.NotEqual(codes, hotter.Acoustic!.Cast<int>().ToArray());

        // A one-step decode has a fixed temperature, so the same perturbation must have no effect.
        options.SemanticToAcousticSteps = Enumerable.Repeat(1, options.NumQuantizers).ToArray();
        var single = OptionSensitivityFixtureSetup.MaskGctSampling(model, true);
        options.SemanticToAcousticTemperature /= 2;
        var cooler = OptionSensitivityFixtureSetup.MaskGctSampling(model, true);
        Assert.Equal(single.Acoustic!.Cast<int>().ToArray(), cooler.Acoustic!.Cast<int>().ToArray());
    }

    [Fact]
    public void HopRequiresMatchingCodecStrides()
    {
        var options = Options(2);
        options.HopSize = 320;
        var error = Assert.Throws<ArgumentException>(() => new MaskGCT<double>(Architecture(), options));
        Assert.Contains("HopSize", error.Message);
    }

    [Theory]
    [InlineData(3, 480)]
    [InlineData(2, 320)]
    public void PairedHopAndStrideChangesControlTheActualDecodedWaveform(int firstStride, int hop)
    {
        var options = Options(2);
        options.CodecEncoderRates = new[] { firstStride, 4, 5, 8 };
        options.HopSize = hop;
        using var model = new MaskGCT<double>(Architecture(), options);
        model.SetTrainingMode(false);
        var waveform = model.DecodeFromTokens(new Tensor<double>(new[] { 4, 2 }));
        Assert.Equal(4 * hop, waveform.Length);
        Assert.All(waveform, value => Assert.True(TtsPaperNumerics.IsFinite(value)));
    }

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(inputFeatures: 1, outputSize: 1) { RandomSeed = 1337 };

    internal static MaskGCTOptions Options(int quantizers = 2) => new()
    {
        SemanticHiddenSize = 32, SemanticHeads = 4, SemanticIntermediateSize = 64, SemanticLayer = 2,
        SemanticCodebookSize = 32, SemanticCodebookDim = 4, SemanticCodecDim = 16,
        SemanticCodecIntermediate = 32, SemanticCodecLayers = 1, CodecEncoderDim = 2,
        CodecLatentDim = 16, NumQuantizers = quantizers, CodebookSize = 16, CodebookDim = 4,
        VocosDim = 16, VocosIntermediate = 32, VocosLayers = 1, HiddenDim = 16,
        TextToSemanticDim = 16, TextToSemanticLayers = 1, TextToSemanticHeads = 2,
        SemanticToAcousticLayers = 1, SemanticToAcousticHeads = 2,
        DurationDim = 16, DurationLayers = 1, DurationHeads = 2,
        TextToSemanticSteps = 2, SemanticToAcousticSteps = Enumerable.Range(0, quantizers).Select(i => i == 0 ? 2 : 1).ToArray()
    };
}
