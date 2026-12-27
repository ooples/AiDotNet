using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.StyleEmotion;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Files that release 0.236.1 saved, from before ProDiff and Bark followed their official code: ProDiff keeps the form it
/// was trained in, and Bark, whose network cannot be reproduced, is refused before the model changes.</summary>
public class SpeechModelsSavedByOlderReleaseTests
{
    private static JObject Saved(string name) => Assert.IsType<JObject>(JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "speech_models_saved_by_0.236.1.json")))[name]);

    private static void Load(JObject entry, Action<string> load)
    {
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(path, Convert.FromBase64String(PrivateState.NotNull(entry.Value<string>("saved"), "the saved bytes")));
        try { load(path); }
        finally { File.Delete(path); }
    }

    private static double[] Numbers(JObject entry, string name) => entry[name]?.ToObject<double[]>() ?? [];

    private static ProDiff<double> SmallProDiff() => new(SmallArchitecture(), SmallOptions());

    private static NeuralNetworkArchitecture<double> SmallArchitecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 4) { RandomSeed = 3 };

    private static ProDiffOptions SmallOptions() => new()
    {
        VocabSize = 8, MaxTextLength = 8, EncoderDim = 4, HiddenDim = 4, NumHeads = 2, NumEncoderLayers = 1, FftFilterSize = 4, PrenetLayers = 1,
        DropoutRate = 0, VariancePredictorFilterSize = 4, VariancePredictorDropout = 0, NumPitchBins = 4, NumEnergyBins = 4,
        DenoiserLayers = 1, DenoiserChannels = 4, MelChannels = 4, FftSize = 64, HopSize = 16, SampleRate = 8000,
    };

    private static void AssertSpectrogram(JObject entry, ProDiff<double> model)
    {
        var tokens = Numbers(entry, "tokens");
        var actual = model.Predict(new Tensor<double>(tokens, [tokens.Length]));
        var expected = Numbers(entry, "mel");
        Assert.NotEmpty(expected);
        Assert.Equal(actual.Length, expected.Length);
        Assert.Equal(entry["shape"]?.ToObject<int[]>(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Fact]
    public void ProDiff_KeepsThePapersFormAndMakesTheSameSpectrogram()
    {
        var entry = Saved("ProDiff");
        using var model = SmallProDiff();
        Load(entry, model.LoadModel);

        var options = Assert.IsType<ProDiffOptions>(model.GetOptions());
        Assert.Equal(ProDiffRecipe.Paper, options.Recipe);
        Assert.Equal(ProDiffNoiseSchedule.Cosine, options.NoiseSchedule);
        AssertSpectrogram(entry, model);

        // Saved again, the file names the form.
        using var again = SmallProDiff();
        again.Deserialize(model.Serialize());
        AssertSpectrogram(entry, again);
    }

    private sealed class CountingAdam : AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public CountingAdam() : base(null, new AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>()) { }
        public int Resets { get; private set; }
        public override void Reset()
        {
            Resets++;
            base.Reset();
        }
    }

    private sealed class FailingProDiff(CountingAdam optimizer) : ProDiff<double>(SmallArchitecture(), SmallOptions(), optimizer)
    {
        /// <summary>Rejects the next read, which is the file's: a rollback then reads the model's own copy with the same method.</summary>
        public bool Reject { get; set; } = true;

        protected override void DeserializeNetworkSpecificData(BinaryReader reader)
        {
            base.DeserializeNetworkSpecificData(reader);
            if (!Reject) return;
            Reject = false;
            throw new InvalidDataException("Injected failure after layer restoration.");
        }
    }

    [Fact]
    public void ProDiff_FailedRecipeChangePreservesGraphAndOptimizer()
    {
        var optimizer = new CountingAdam();
        using var model = new FailingProDiff(optimizer);
        var options = Assert.IsType<ProDiffOptions>(model.GetOptions());
        var layers = model.Layers.ToArray();
        var denoiser = model.Denoiser;
        var before = model.GetParameters().ToArray();
        int resets = optimizer.Resets;
        var entry = Saved("ProDiff");

        Load(entry, path =>
        {
            var error = Assert.Throws<InvalidDataException>(() => model.LoadModel(path));
            Assert.Contains("Injected failure", error.Message);
            Assert.Same(options, model.GetOptions());
            Assert.Equal(ProDiffRecipe.Released, options.Recipe);
            Assert.Equal(ProDiffNoiseSchedule.VpSde, options.NoiseSchedule);
            Assert.Equal(resets, optimizer.Resets);
            Assert.Same(denoiser, model.Denoiser);
            Assert.Equal(layers.Length, model.Layers.Count);
            for (int i = 0; i < layers.Length; i++) Assert.Same(layers[i], model.Layers[i]);
            Assert.Equal(before, model.GetParameters().ToArray());

            Assert.False(model.Reject);
            model.LoadModel(path);
            Assert.Equal(ProDiffRecipe.Paper, options.Recipe);
            Assert.Equal(resets + 1, optimizer.Resets);
            Assert.NotSame(denoiser, model.Denoiser);
            AssertSpectrogram(entry, model);
        });
    }

    [Fact]
    public void ProDiffSavedByThisRelease_KeepsTheReleasedForm()
    {
        using var model = SmallProDiff();
        var tokens = new Tensor<double>([1.0, 2, 3], [3]);
        var expected = model.Predict(tokens).ToArray();
        using var loaded = SmallProDiff();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(ProDiffRecipe.Released, Assert.IsType<ProDiffOptions>(loaded.GetOptions()).Recipe);
        Assert.Equal(expected, loaded.Predict(tokens).ToArray());
    }

    [Fact]
    public void StyleTtsOptionsWithoutAFilterRate_KeepTheBandsTheyWereTrainedOn()
    {
        var old = new StyleTTSOptions();
        ((AiDotNet.Models.ISavedOptionsUpgrade)old).UpgradeSaved([nameof(old.SampleRate)]);
        Assert.Equal(old.SampleRate, old.MelFilterSampleRate);
        Assert.Equal(0, old.WavePadding);

        var current = new StyleTTSOptions();
        ((AiDotNet.Models.ISavedOptionsUpgrade)current).UpgradeSaved([nameof(old.MelFilterSampleRate), nameof(old.WavePadding)]);
        Assert.Equal(16000, current.MelFilterSampleRate);
        Assert.Equal(5000, current.WavePadding);
    }

    [Fact]
    public void StyleTtsOptions_MelFilterSampleRate_FollowsSampleRateUnlessExplicitlySet()
    {
        var defaults = new StyleTTSOptions();
        Assert.Equal(24000, defaults.SampleRate);
        Assert.Equal(16000, defaults.MelFilterSampleRate);

        var copiedDefaults = new StyleTTSOptions(defaults);
        Assert.Equal(24000, copiedDefaults.SampleRate);
        Assert.Equal(16000, copiedDefaults.MelFilterSampleRate);
        copiedDefaults.SampleRate = 48000;
        Assert.Equal(48000, copiedDefaults.MelFilterSampleRate);

        var explicitFirst = new StyleTTSOptions { MelFilterSampleRate = 22050, SampleRate = 48000 };
        Assert.Equal(22050, explicitFirst.MelFilterSampleRate);

        var explicitSecond = new StyleTTSOptions { SampleRate = 48000, MelFilterSampleRate = 22050 };
        Assert.Equal(22050, explicitSecond.MelFilterSampleRate);
        explicitSecond.SampleRate = 32000;
        Assert.Equal(22050, explicitSecond.MelFilterSampleRate);
    }

    private sealed class Warnings(string about) : System.Diagnostics.TraceListener
    {
        internal int Count { get; private set; }
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { if (message is not null && message.Contains(about)) Count++; }
    }

    /// <summary>A model trained on the older mel says so once, when training on a recording starts, and not before.</summary>
    [Theory]
    [InlineData(true, false, 1)]
    [InlineData(true, true, 0)]
    [InlineData(false, false, 0)]
    public void GradTtsFromAnOlderFile_WarnsWhenTrainingOnARecordingStarts(bool older, bool ownMel, int expected)
    {
        var options = new GradTTSOptions
        {
            EncoderDim = 16, HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 32, PrenetDropout = 0.0, DropoutRate = 0.0,
            DurationPredictorFilterChannels = 16, DecoderDim = 8, MelChannels = 8, SegmentFrames = 12, NumDiffusionSteps = 2,
        };
        var names = new List<string> { nameof(options.SampleRate) };
        if (!older) names.Add(nameof(options.MelMaxFrequency));
        ((AiDotNet.Models.ISavedOptionsUpgrade)options).UpgradeSaved(names);
        static GradTTS<double> Create(GradTTSOptions options) => new(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8) { RandomSeed = 3 }, options);

        // Saved again and loaded, the file still tells where its weights come from.
        using var first = Create(options);
        using var model = Create(new GradTTSOptions(options));
        ((AiDotNet.Models.ISavedOptionsUpgrade)model.GetOptions()).UpgradeSaved([nameof(options.MelMaxFrequency)]);
        model.Deserialize(first.Serialize());
        var sample = new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>([1.0, 2, 3], [3]),
            Audio = new Tensor<double>(Enumerable.Range(0, 3072).Select(i => 0.3 * Math.Sin(0.05 * i)).ToArray(), [3072]),
            Mel = ownMel ? new Tensor<double>(Enumerable.Range(0, 96).Select(i => Math.Sin(0.3 * i)).ToArray(), [12, 8]) : null,
        };

        using var warnings = new Warnings("This GradTTS");
        System.Diagnostics.Trace.Listeners.Add(warnings);
        try
        {
            model.Train(sample);
            model.Train(sample);
        }
        finally { System.Diagnostics.Trace.Listeners.Remove(warnings); }
        Assert.Equal(expected, warnings.Count);
    }

    /// <summary>Every model whose mel changed remembers it, also in a copy of its options.</summary>
    [Fact]
    public void OptionsFromAnOlderFile_RememberItsMel()
    {
        static void Check(AiDotNet.Models.Options.ModelOptions options, Func<AiDotNet.Models.Options.ModelOptions> copy)
        {
            var saved = Assert.IsAssignableFrom<AiDotNet.Models.ISavedOptionsUpgrade>(options);
            Assert.False(Assert.IsAssignableFrom<IMelHistory>(options).TrainedOnOlderMel);
            saved.UpgradeSaved(["SampleRate"]);
            Assert.True(Assert.IsAssignableFrom<IMelHistory>(copy()).TrainedOnOlderMel);
            saved.UpgradeSaved(["SampleRate", "MelMaxFrequency"]);
            Assert.False(Assert.IsAssignableFrom<IMelHistory>(copy()).TrainedOnOlderMel);
        }

        var cosy = new CosyVoice2Options(); Check(cosy, () => new CosyVoice2Options(cosy));
        var dit = new DiTToTTSOptions(); Check(dit, () => new DiTToTTSOptions(dit));
        var grad = new GradTTSOptions(); Check(grad, () => new GradTTSOptions(grad));
        var como = new CoMoSpeechOptions(); Check(como, () => new CoMoSpeechOptions(como));
        var matcha = new MatchaTTSOptions(); Check(matcha, () => new MatchaTTSOptions(matcha));
        var tacotron = new NonAttentiveTacotronOptions(); Check(tacotron, () => new NonAttentiveTacotronOptions(tacotron));
    }

    [Fact]
    public void Bark_IsRefusedBeforeTheModelChanges()
    {
        using var model = new BarkModel<float>(BarkOptions.TinyForTests(), seed: 9);
        int[] prompt = [1, 2, 3];
        var before = model.PredictSemanticLogits(prompt).ToArray();
        byte[] state = model.Serialize();

        Load(Saved("Bark"), path =>
        {
            var error = Assert.Throws<NotSupportedException>(() => model.LoadModel(path));
            Assert.Contains("0.236", error.Message);
        });

        Assert.Equal(before, model.PredictSemanticLogits(prompt).ToArray());
        Assert.Equal(state, model.Serialize());
    }

    [Fact]
    public void BarkSavedByThisRelease_Loads()
    {
        using var model = new BarkModel<float>(BarkOptions.TinyForTests(), seed: 9);
        int[] prompt = [1, 2, 3];
        // Deserialization starts in inference mode. Compare the same attention path on both sides.
        model.SetTrainingMode(false);
        var expected = model.PredictSemanticLogits(prompt).ToArray();
        var weights = model.GetParameters().ToArray();
        using var loaded = new BarkModel<float>(BarkOptions.TinyForTests(), seed: 4);
        loaded.Deserialize(model.Serialize());
        Assert.NotEmpty(weights);
        Assert.Equal(weights, loaded.GetParameters().ToArray());
        Assert.Equal(expected, loaded.PredictSemanticLogits(prompt).ToArray());
    }
}
