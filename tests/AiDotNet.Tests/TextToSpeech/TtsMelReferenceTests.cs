using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.StyleEmotion;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>The mel spectrogram each model derives from a recording against its official code
/// (<c>tools/reference-data/tts_mel_reference.py</c>).</summary>
public class TtsMelReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "tts_mel_reference.json"))));

    private static Tensor<double> Recording()
    {
        var wave = new Tensor<double>(new[] { (int?)Fixture.Value["samples"] ?? 0 });
        for (int n = 0; n < wave.Length; n++)
            wave[n] = 0.5 * Math.Sin(0.02 * n + 2e-4 * n * n) + 0.1 * Math.Sin(2.3 * n) + 0.1 * ((31L * n * n + 17 * n) % 997 / 997.0 - 0.5);
        return wave;
    }

    private static NeuralNetworkArchitecture<double> Architecture(int mels) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: mels) { RandomSeed = 11 };

    // What a training step on this recording is given as its target.
    private static Tensor<double> Target(TtsModelBase<double> model)
    {
        var derive = typeof(TtsModelBase<double>).GetMethod("DeriveAcousticTargets", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingMethodException("DeriveAcousticTargets");
        var targets = Assert.IsType<AcousticTargets<double>>(derive.Invoke(model,
            new object[] { new TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1 }), Audio = Recording() } }));
        return targets.Mel;
    }

    private static void AssertMatches(string name, Tensor<double> mel, bool melsFirst = false)
    {
        var expected = Fixture.Value[name] ?? throw new InvalidDataException(name);
        var rows = expected["rows"]?.ToObject<int[]>() ?? throw new InvalidDataException("rows");
        var values = expected["values"]?.ToObject<double[][]>() ?? throw new InvalidDataException("values");
        Assert.Equal((int?)expected["frames"], mel.Shape[melsFirst ? 1 : 0]);
        Assert.Equal(values[0].Length, mel.Shape[melsFirst ? 0 : 1]);
        for (int i = 0; i < rows.Length; i++)
            for (int m = 0; m < values[i].Length; m++)
                Assert.Equal(values[i][m], melsFirst ? mel[m, rows[i]] : mel[rows[i], m], 5e-6);
    }

    private static F5TTSOptions F5(MelSpectrogramType type) => new()
    {
        HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 1, TextDim = 8, TextConvLayers = 1, DropoutRate = 0, MelSpectrogramType = type,
    };

    private static E2TTSOptions E2(MelSpectrogramType type) => new()
    {
        HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 2, DropoutRate = 0, MelSpectrogramType = type,
    };

    [Theory]
    [InlineData(MelSpectrogramType.Vocos, "F5TTSVocos")]
    [InlineData(MelSpectrogramType.BigVgan, "F5TTSBigVgan")]
    public void InfillingModels_UseTheMelOfTheirVocoder(MelSpectrogramType type, string expected)
    {
        using var f5 = new F5TTS<double>(Architecture(100), new F5TTSOptions(F5(type)));
        AssertMatches(expected, Target(f5));
        using var e2 = new E2TTS<double>(Architecture(100), new E2TTSOptions(E2(type)));
        AssertMatches(expected, Target(e2));
    }

    [Fact]
    public void InfillingModels_KeepLegacyMelWarningsAcrossCopiesAndResaves()
    {
        var f5 = F5(MelSpectrogramType.BigVgan);
        var e2 = E2(MelSpectrogramType.BigVgan);
        ((AiDotNet.Models.ISavedOptionsUpgrade)f5).UpgradeSaved([nameof(f5.SampleRate)]);
        ((AiDotNet.Models.ISavedOptionsUpgrade)e2).UpgradeSaved([nameof(e2.SampleRate)]);
        var loadedF5 = new F5TTSOptions();
        var loadedE2 = new E2TTSOptions();
        Restore(new F5TTSOptions(f5), loadedF5);
        Restore(new E2TTSOptions(e2), loadedE2);
        Assert.True(loadedF5.HasLegacyMelWeights);
        Assert.True(loadedE2.HasLegacyMelWeights);
        Assert.Equal(MelSpectrogramType.BigVgan, loadedF5.MelSpectrogramType);
        Assert.Equal(MelSpectrogramType.BigVgan, loadedE2.MelSpectrogramType);

        // A new checkpoint with known provenance clears the previous file's warning.
        Restore(F5(MelSpectrogramType.BigVgan), loadedF5);
        Restore(E2(MelSpectrogramType.BigVgan), loadedE2);
        Assert.False(loadedF5.HasLegacyMelWeights);
        Assert.False(loadedE2.HasLegacyMelWeights);

        static void Restore<TOptions>(TOptions from, TOptions to) where TOptions : class
        {
            var state = new AiDotNet.Models.ModelStateRegistry<double>();
            state.DeclareOptions("options", () => from);
            using var buffer = new MemoryStream();
            using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) state.WriteAll(writer);
            buffer.Position = 0;
            var readerState = new AiDotNet.Models.ModelStateRegistry<double>();
            readerState.DeclareOptions("options", () => to);
            using var reader = new BinaryReader(buffer);
            readerState.ReadAll(reader);
        }
    }

    [Fact]
    public void GradTtsCoMoSpeechAndMatcha_UseHiFiGansMel()
    {
        using var grad = new GradTTS<double>(Architecture(80), new GradTTSOptions
        {
            EncoderDim = 16, HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 32, DurationPredictorFilterChannels = 16, DecoderDim = 8,
        });
        AssertMatches("MatchaTTS", Target(grad));
        using var como = new CoMoSpeech<double>(Architecture(80), new CoMoSpeechOptions
        {
            HiddenDim = 16, EncoderDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 32, DurationPredictorFilterChannels = 16, FlowDim = 8,
        });
        AssertMatches("MatchaTTS", Target(como));
        using var matcha = new MatchaTTS<double>(Architecture(80), new MatchaTTSOptions { HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1 });
        AssertMatches("MatchaTTS", Target(matcha));
    }

    [Fact]
    public void HiFiGanMel_RequiresOneCompleteFrameBeforeSlicing()
    {
        var mel = new AiDotNet.TextToSpeech.Vocoders.DifferentiableMel<double>(
            AiDotNetEngine.Current, 24000, 1024, 256, 1024, 80, 0, 12000);
        foreach (int length in new[] { 0, 1, 255 })
        {
            var error = Assert.Throws<ArgumentException>(() => mel.Magnitude(new Tensor<double>(new[] { length })));
            Assert.Equal("audio", error.ParamName);
            Assert.Contains("256", error.Message);
        }
        Assert.Equal(new[] { 1, 513 }, mel.Magnitude(new Tensor<double>(new[] { 256 })).Shape.ToArray());
    }

    [Fact]
    public void DiTTo_UsesItsVocodersMel()
    {
        using var model = new DiTToTTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), new DiTToTTSOptions
        {
            TextHiddenDim = 8, TextFeedForwardDim = 16, TextHeads = 2, TextEncoderLayers = 1, TextVocabulary = 81, MaxTextLength = 32,
            LatentDim = 8, MelVaeChannels = 8, MelVaeMultipliers = new[] { 1, 1 }, MelVaeDownsampleFactor = 2, RvqDepth = 2, RvqVocabulary = 4,
            DiTHiddenDim = 8, DiTLayers = 1, DiTHeads = 2, LengthHiddenDim = 8, LengthLayers = 1, LengthHeads = 2, LengthFeedForwardDim = 16,
            MaxLatentLength = 16, LengthTopK = 4, BigVganInitialChannels = 64, DropoutRate = 0,
        });
        AssertMatches("DiTToTTS", model.ComputeMel(Recording()));
    }

    [Fact]
    public void CosyVoice2_UsesTheEightKilohertzMel()
    {
        using var model = new CosyVoice2<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), new CosyVoice2Options
        {
            LLMDim = 16, NumLLMLayers = 1, NumHeads = 2, KeyValueHeads = 1, LmFeedForwardDim = 32, FlowDim = 16, FlowHeads = 2,
            FlowFeedForwardDim = 32, FlowEncoderLayers = 1, StaticChunkSize = 2, DecoderChannels = new[] { 16 }, DecoderHeads = 2,
            DecoderHeadDim = 8, DecoderBlocks = 1, DecoderMidBlocks = 1, HiftBaseChannels = 16, HiftHarmonics = 2, SpeechTokenizerState = 64,
            SpeechTokenizerHeads = 1, SpeechTokenizerLayers = 1, SpeakerEncoderChannels = 8, SpeakerEncoderGrowthRate = 4,
            SpeakerEmbeddingDim = 8, DropoutRate = 0,
        });
        AssertMatches("CosyVoice2", model.MelSpectrogram(Recording()));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void NonAttentiveTacotron_RejectsNonFiniteMelLimitsWithoutChangingThem(double invalid)
    {
        var options = new NonAttentiveTacotronOptions { MelMinFrequency = 0, MelMaxFrequency = 16000 };
        var lower = Assert.Throws<ArgumentOutOfRangeException>(() => options.MelMinFrequency = invalid);
        var upper = Assert.Throws<ArgumentOutOfRangeException>(() => options.MelMaxFrequency = invalid);
        Assert.Equal(nameof(options.MelMinFrequency), lower.ParamName);
        Assert.Equal(nameof(options.MelMaxFrequency), upper.ParamName);
        Assert.Equal(0, options.MelMinFrequency);
        Assert.Equal(16000, options.MelMaxFrequency);
    }

    [Fact]
    public void MelOffsetsAndFailedFilterRebuilds_NeverSilentlyProduceInvalidTargets()
    {
        foreach (double offset in new[] { 0, -1, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
            Assert.Throws<ArgumentOutOfRangeException>(() => new NonAttentiveTacotronOptions { MelLogOffset = offset });

        var options = new StyleTTSOptions();
        var frontEnd = new StyleTtsFrontEnd<double>(AiDotNetEngine.Current, options);
        frontEnd.ComputeMel(Recording());
        options.MelFilterSampleRate = 0;
        for (int i = 0; i < 2; i++) Assert.ThrowsAny<ArgumentException>(() => frontEnd.ComputeMel(Recording()));
    }

    [Fact]
    public void StyleTts_UsesTheReleasedFilters()
    {
        AssertMatches("StyleTTS", new StyleTtsFrontEnd<double>(AiDotNetEngine.Current, new StyleTTSOptions()).ComputeMel(Recording()), melsFirst: true);
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new StyleTtsFrontEnd<double>(AiDotNetEngine.Current, new StyleTTSOptions { MelFilterSampleRate = 0 }));
    }

    [Fact]
    public void NonAttentiveTacotron_UsesTable6()
    {
        using var model = new NonAttentiveTacotron<double>(Architecture(128), new NonAttentiveTacotronOptions
        {
            EmbeddingDim = 16, EncoderConvChannels = new[] { 16 }, EncoderLstmDim = 8, DurationLstmDim = 8, RangeLstmDim = 8,
            PositionalEmbeddingDim = 4, PrenetSizes = new[] { 8, 8 }, DecoderLstmDim = 16,
        });
        AssertMatches("NonAttentiveTacotron", Target(model));
    }

    [Fact]
    public void MelBandOptions_ReachTheTarget()
    {
        var options = new MatchaTTSOptions { HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, MelMinFrequency = 100, MelMaxFrequency = 7000 };
        using var changed = new MatchaTTS<double>(Architecture(80), new MatchaTTSOptions(options));
        using var plain = new MatchaTTS<double>(Architecture(80), new MatchaTTSOptions { HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1 });
        Assert.NotEqual(Target(plain).ToArray(), Target(changed).ToArray());
    }
}
