using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>
/// XTTS-v2 against the statements of its paper (Casanova et al. 2024, arXiv:2406.04904) and of Tortoise's (arXiv:2305.07243).
/// Nothing here comes from the authors' program.
/// </summary>
public class XTTSv2PaperTests
{
    private static XTTSv2Options Small() => new()
    {
        FftSize = 64, HopSize = 16, MelChannels = 8, HiddenDim = 16, NumEncoderLayers = 1, NumDecoderLayers = 2, NumHeads = 2, VocabSize = 10,
        MaxTextLength = 6, MaxAudioCodes = 80, TrainedCodes = 12, KeptCodes = 5, CodeWidth = 4, AutoencoderTopWidth = 6, AutoencoderBottomWidth = 8,
        ConditioningVectors = 3, ResamplerLayers = 1, DecoderWidth = 8, UpsampleRates = new[] { 4, 4 }, UpsampleKernels = new[] { 8, 8 },
        ResidualKernels = new[] { 3 }, ResidualDilations = new[] { 1 }, SpeakerEmbeddingWidth = 6, SpeakerEncoderChannels = new[] { 2, 2, 2, 2 },
        DiscriminatorWidthDivisor = 32, DecoderSegmentSamples = 3200, LearningRate = 1e-2, AutoencoderLearningRate = 1e-2, DecoderLearningRate = 1e-3,
        BatchSize = 1, GradientAccumulationSteps = 1,
    };

    private static XTTSv2<double> Create(XTTSv2Options options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1) { RandomSeed = 5 },
        options);

    private static Tensor<double> Wave(int samples, double pitch = 0.09) => new(
        Enumerable.Range(0, samples).Select(i => 0.4 * Math.Sin(pitch * i) + 0.2 * Math.Sin(0.31 * i + 0.0001 * i * i)).ToArray(), new[] { samples });

    private static Tensor<double> Ids(params int[] ids) => new(ids.Select(i => (double)i).ToArray(), new[] { ids.Length });

    internal static TtsTrainingSample<double> Sample() => new() { Tokens = Ids(1, 4, 7), Audio = Wave(4000), SpeakerReference = Wave(3000, 0.07) };

    internal static double[] Values(IEnumerable<LayerBase<double>> layers) => layers.SelectMany(l => l.GetParameters().ToArray()).ToArray();

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new XTTSv2Options();
        o.Validate();
        Assert.Equal((8192, 1024), (o.TrainedCodes, o.KeptCodes));                                    // Sec. 2
        Assert.Equal((6681, 6, 16, 32, 1024), (o.VocabSize, o.NumEncoderLayers, o.NumHeads, o.ConditioningVectors, o.HiddenDim)); // Sec. 2
        Assert.Equal((22050, 24000), (o.AnalysisSampleRate, o.SampleRate));                           // Sec. 2
        Assert.Equal(21.53, (double)o.AnalysisSampleRate / o.CodeSamples, 2);                         // Sec. 2: codes per second
        Assert.Equal((0.75, 50, 0.85, 10.0), (o.Temperature, o.TopK, o.TopP, o.RepetitionPenalty));   // Sec. 4
        Assert.Equal((5e-5, 0.01, 0.5), (o.LearningRate, o.WeightDecay, o.LearningRateFactor));       // Sec. 3.3
        Assert.Equal(0.999, o.AutoencoderWeightAveraging);                                            // Tortoise, Table 1
        Assert.Equal((4, 16), (o.BatchSize, o.GradientAccumulationSteps));                            // Sec. 3.3
        Assert.Equal(new[] { 5000, 150000, 300000 }, o.LearningRateMilestones);                       // Sec. 3.3
        Assert.Equal((30, 402, 604), (o.NumDecoderLayers, o.MaxTextLength, o.MaxAudioCodes));         // Tortoise, App. B.2
    }

    [Fact]
    public void Defaults_HaveAboutThePapersParameterCounts()
    {
        var o = new XTTSv2Options();
        long d = o.HiddenDim;
        long attention = 4 * (d * d + d), norm = 2 * d, feedForward = d * 4 * d + 4 * d + 4 * d * d + d;
        long conditioning = o.MelChannels * d + d + o.NumEncoderLayers * (norm + attention)
            + o.ConditioningVectors * d + o.ResamplerLayers * (3 * norm + attention + feedForward);
        long decoder = (o.VocabSize + 2 + o.KeptCodes + 2 + o.MaxTextLength + 2 + o.MaxAudioCodes + 2) * d
            + o.NumDecoderLayers * (2 * norm + attention + feedForward) + norm + (o.VocabSize + 2 + o.KeptCodes + 2) * (d + 1);
        Assert.InRange((conditioning + decoder) / 443e6, 0.98, 1.02);                                 // Sec. 2: 443M

        long t = o.AutoencoderTopWidth, b = o.AutoencoderBottomWidth, c = o.CodeWidth, m = o.MelChannels;
        long half = m * t * 4 + t * b * 4 + b * c + o.AutoencoderResidualBlocks * (3 * b * b + b * b);
        Assert.InRange(2 * half / 13e6, 0.9, 1.1);                                                    // Sec. 2: 13M
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    public void Conditioning_HasTheSameSizeForEveryLength(int frames)
    {
        var random = new Random(1);
        var encoder = new SpeechConditioningEncoder<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), 4, 8, 2, 2, 3, 1, random);
        var mel = new Tensor<double>(Enumerable.Range(0, 4 * frames).Select(i => Math.Sin(i)).ToArray(), new[] { 1, frames, 4 });
        Assert.Equal(new[] { 1, 3, 8 }, encoder.Forward(mel).Shape.ToArray());
    }

    private static CausalSpeechDecoder<double> Decoder() => new(AiDotNetEngine.Current, new List<LayerBase<double>>(),
        new CausalSpeechDecoderConfiguration { Width = 8, Layers = 2, Heads = 2, TextTokens = 5, AudioCodes = 4, MaxTextLength = 6, MaxAudioLength = 6 }, new Random(3));

    [Fact]
    public void Decoder_DoesNotSeeLaterCodes()
    {
        var decoder = Decoder();
        var a = decoder.Forward(decoder.EmbedAudio(new[] { 0, 1, 2, 3 })).ToArray();
        var b = decoder.Forward(decoder.EmbedAudio(new[] { 0, 1, 3, 0 })).ToArray();
        for (int i = 0; i < 16; i++) Assert.Equal(a[i], b[i], 12);
        Assert.Contains(Enumerable.Range(16, 16), i => Math.Abs(a[i] - b[i]) > 1e-8);
    }

    [Fact]
    public void Decoder_WithItsCache_GivesTheSameActivations()
    {
        var decoder = Decoder();
        var whole = decoder.Forward(decoder.EmbedAudio(new[] { 0, 1, 2, 3, 1 })).ToArray();
        var cache = new CausalSpeechDecoderCache<double>();
        var steps = decoder.Forward(decoder.EmbedAudio(new[] { 0, 1 }), cache).ToArray()
            .Concat(decoder.Forward(decoder.EmbedAudio(new[] { 2, 3 }, 2), cache).ToArray())
            .Concat(decoder.Forward(decoder.EmbedAudio(new[] { 1 }, 4), cache).ToArray()).ToArray();
        Assert.Equal(whole.Length, steps.Length);
        for (int i = 0; i < whole.Length; i++) Assert.Equal(whole[i], steps[i], 10);
    }

    [Fact]
    public void Decoder_RefusesTokensAndLengthsItHasNoRowFor()
    {
        var decoder = Decoder();
        Assert.Throws<ArgumentException>(() => decoder.WrapText(new[] { 5 }));
        Assert.Throws<ArgumentException>(() => decoder.WrapAudio(new[] { -1 }));
        Assert.Throws<ArgumentException>(() => decoder.WrapText(new int[7]));
        Assert.Equal(new[] { 5, 0, 4, 6 }, decoder.WrapText(new[] { 0, 4 }));
        Assert.Equal(new[] { 4, 3, 5 }, decoder.WrapAudio(new[] { 3 }));
    }

    private static MelVqVae<double> Autoencoder(out List<LayerBase<double>> layers, double averaging = 0)
    {
        layers = new List<LayerBase<double>>();
        return new MelVqVae<double>(AiDotNetEngine.Current, layers,
            new MelVqVaeConfiguration { MelChannels = 4, TopWidth = 5, BottomWidth = 6, CodeWidth = 2, Codes = 3, KeptCodes = 2, WeightAveraging = averaging }, new Random(2));
    }

    [Fact]
    public void Autoencoder_WritesOneCodeForFourFrames()
    {
        var mel = new Tensor<double>(Enumerable.Range(0, 4 * 18).Select(i => Math.Cos(i)).ToArray(), new[] { 18, 4 });
        var (codes, vectors) = Autoencoder(out _).Assign(mel);
        Assert.Equal(4, codes.Length);
        Assert.Equal(new[] { 4, 2 }, vectors.Shape.ToArray());
    }

    [Fact]
    public void Codebook_IsTheMovingAverageOfItsVectors()
    {
        var autoencoder = Autoencoder(out var layers);
        var tables = layers.OfType<BiasFreeLinearLayer<double>>().ToArray();                          // codebook, counts, sums, kept codes
        var before = tables[0].Weights.ToArray();
        autoencoder.UpdateCodebook(new[] { 1, 1 }, new Tensor<double>(new[] { 1.0, 2.0, 3.0, 6.0 }, new[] { 2, 2 }), 0.75);
        var after = tables[0].Weights.ToArray();
        // Count 0.75 * 1 + 0.25 * 2, sum 0.75 * code + 0.25 * (4, 8).
        Assert.Equal((0.75 * before[2] + 1) / 1.25, after[2], 10);
        Assert.Equal((0.75 * before[3] + 2) / 1.25, after[3], 10);
        foreach (int i in new[] { 0, 1, 4, 5 }) Assert.Equal(before[i], after[i], 10);
    }

    [Fact]
    public void Codebook_KeepsCodesNobodyUses()
    {
        var autoencoder = Autoencoder(out var layers);
        var table = layers.OfType<BiasFreeLinearLayer<double>>().First();
        var before = table.Weights.ToArray();
        for (int i = 0; i < 200; i++) autoencoder.UpdateCodebook(new[] { 1 }, new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 1, 2 }), 0.5);
        var after = table.Weights.ToArray();
        foreach (int i in new[] { 0, 1, 4, 5 }) Assert.Equal(before[i], after[i], 8);
        Assert.Equal(1.0, after[2], 8);
    }

    [Fact]
    public void WeightAverage_IsAMeanFirstAndThenDecays()
    {
        var autoencoder = Autoencoder(out var layers, 0.5);
        var trained = autoencoder.TrainedLayers;
        var averaged = layers.Skip(trained.Count).Take(trained.Count).ToArray();
        Assert.Equal(Values(trained), Values(averaged));
        void Fill(double value)
        {
            foreach (var layer in trained)
                layer.SetParameters(new Vector<double>(Enumerable.Repeat(value, layer.GetParameters().Length).ToArray()));
            autoencoder.AverageWeights();
        }
        foreach (var (value, expected) in new[] { (4.0, 4.0), (8.0, 6.0), (2.0, 4.0), (0.0, 2.0) })   // first value, mean, then halves
        {
            Fill(value);
            Assert.All(Values(averaged), v => Assert.Equal(expected, v, 10));
        }
    }

    [Fact]
    public void Keep_KeepsTheMostUsedCodes()
    {
        var autoencoder = Autoencoder(out _);
        Assert.Null(autoencoder.KeptCodes);
        autoencoder.Keep(new long[] { 3, 1, 9 });
        Assert.Equal(new[] { 2, 0 }, autoencoder.KeptCodes);
    }

    [Fact]
    public void Draw_HoldsBackWrittenCodes()
    {
        var o = Small();
        o.TopK = 1;
        var model = Create(o);
        var logits = new[] { 1.0, 0.9, -5.0, -5.0, -5.0, 0.0, 0.5 };                                  // five codes, begin, end
        Assert.Equal(0, model.Draw(logits, Array.Empty<int>(), true, new Random(0)));
        Assert.Equal(1, model.Draw(logits, new[] { 0 }, true, new Random(0)));
        Assert.Equal(6, model.Draw(logits, new[] { 0, 1 }, true, new Random(0)));                     // 0.1, 0.09, end 0.5
        Assert.Equal(0, model.Draw(logits, new[] { 0, 1 }, false, new Random(0)));
    }

    [Fact]
    public void Seed_OfTheBaseOptionsReachesTheModel()
    {
        double[] Weights(int? seed)
        {
            var o = Small();
            ((ModelOptions)o).Seed = seed;
            return Values(Create(new XTTSv2Options(o)).ComponentParts()["language"]);
        }
        var seven = Weights(7);
        Assert.Equal(seven, Weights(7));
        Assert.NotEqual(seven, Weights(8));
        Assert.Equal(Weights(null), Weights(5));                                                      // the architecture's seed is 5
    }

    [Fact]
    public void Frames_FollowTheTwoSampleRates()
    {
        var model = Create(new XTTSv2Options(Small()));
        // 100 codes last 100 * 64 / 22050 s, which are 435.4 hops of 16 samples at 24 kHz.
        Assert.Equal(435, model.FrameCount(100));
    }

    [Fact]
    public void Write_ReturnsTheActivationsThatAFullReadGives()
    {
        var model = Create(Small());
        using var _ = new NoGradScope<double>();
        var conditioning = model.Condition(Wave(3000));
        var (codes, activations) = model.Write(conditioning, new[] { 1, 4 }, new Random(1));
        Assert.InRange(codes.Length, 1, 80);
        var (_, read) = model.Read(conditioning, new[] { 1, 4 }, codes);
        double[] expected = read.ToArray(), actual = activations.ToArray();
        Assert.Equal(codes.Length * 16, actual.Length);
        for (int i = 0; i < actual.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Fact]
    public void Predict_SpeaksInTheGivenVoice_AndNeedsOne()
    {
        var model = Create(Small());
        Assert.ThrowsAny<Exception>(() => model.Predict(Ids(1, 4)));
        model.Voice = new TtsVoice<double> { ReferenceAudio = Wave(3000) };
        var audio = model.Predict(Ids(1, 4));
        Assert.Equal(1, audio.Rank);
        Assert.Equal(0, audio.Length % 16);
        Assert.All(audio.ToArray(), v => Assert.InRange(v, -1.0, 1.0));
        Assert.Equal(audio.ToArray(), model.Predict(Ids(1, 4)).ToArray());
    }

    [Fact]
    public void LanguageStage_NeedsTheReducedCodebook()
    {
        var model = Create(Small());
        model.TrainingStage = XTTSv2TrainingStage.LanguageModel;
        var error = Assert.Throws<InvalidOperationException>(() => model.EvaluateTrainingObjective(Sample()));
        Assert.Contains(nameof(XTTSv2<double>.KeepMostUsedCodes), error.Message);
    }

    [Theory]
    [InlineData(XTTSv2TrainingStage.AudioCodes)]
    [InlineData(XTTSv2TrainingStage.LanguageModel)]
    public void Training_LowersTheStagesLoss(XTTSv2TrainingStage stage)
    {
        var model = Create(Small());
        model.KeepMostUsedCodes(new[] { Wave(4000) });
        model.TrainingStage = stage;
        double before = model.EvaluateTrainingObjective(Sample());
        for (int i = 0; i < 15; i++) model.Train(Sample());
        Assert.True(model.EvaluateTrainingObjective(Sample()) < before);
    }

    internal static XTTSv2<double> LanguageStage(int batch, int accumulation)
    {
        var o = Small();
        (o.BatchSize, o.GradientAccumulationSteps) = (batch, accumulation);
        var model = Create(o);
        model.KeepMostUsedCodes(new[] { Wave(4000) });
        model.TrainingStage = XTTSv2TrainingStage.LanguageModel;
        return model;
    }

    [Fact]
    public void Accumulation_StepsOnTheMeanGradient()
    {
        XTTSv2<double> once = LanguageStage(1, 1), four = LanguageStage(2, 2);
        var start = Values(four.ComponentParts()["language"]);
        double loss = once.Train(Sample());
        for (int i = 0; i < 3; i++) four.Train(Sample());
        Assert.Equal(start, Values(four.ComponentParts()["language"]));
        Assert.Equal(loss, four.Train(Sample()), 8);
        double[] expected = Values(once.ComponentParts()["language"]), actual = Values(four.ComponentParts()["language"]);
        Assert.NotEqual(start, actual);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 7);
    }

    [Fact]
    public void Accumulation_UsesTheSamplesLeftOver()
    {
        XTTSv2<double> once = LanguageStage(1, 1), four = LanguageStage(2, 2);
        once.Train(Sample());
        four.Train(Sample());
        four.CompleteTrainingStep();
        double[] expected = Values(once.ComponentParts()["language"]), actual = Values(four.ComponentParts()["language"]);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 7);
        Assert.Equal(0.0, four.CompleteTrainingStep());
    }

    [Fact]
    public void DecoderStage_TrainsTheDecoderAndTheDiscriminatorsOnly()
    {
        var model = Create(Small());
        model.KeepMostUsedCodes(new[] { Wave(4000) });
        model.TrainingStage = XTTSv2TrainingStage.Decoder;
        model.Train(Sample());
        var layers = model.ComponentParts();
        var before = layers.ToDictionary(p => p.Key, p => Values(p.Value));
        model.Train(Sample());
        foreach (var part in new[] { "autoencoder", "language", "speaker" }) Assert.Equal(before[part], Values(layers[part]));
        foreach (var part in new[] { "decoder", "discriminators" }) Assert.NotEqual(before[part], Values(layers[part]));
    }

    [Fact]
    public void Training_RefusesATokenAndMelPair() =>
        Assert.ThrowsAny<NotSupportedException>(() => Create(Small()).Train(Ids(1, 4), Ids(1, 4)));

    [Fact]
    public void Validate_NamesTheWrongSetting()
    {
        foreach (var (change, name) in new (Action<XTTSv2Options>, string)[]
        {
            (o => o.KeptCodes = 9000, nameof(XTTSv2Options.KeptCodes)), (o => o.UpsampleRates = new[] { 8, 8, 2, 4 }, nameof(XTTSv2Options.UpsampleRates)),
            (o => o.NumHeads = 7, nameof(XTTSv2Options.NumHeads)), (o => o.DecoderSegmentSamples = 100, nameof(XTTSv2Options.DecoderSegmentSamples)),
            (o => o.TopP = 0, nameof(XTTSv2Options.TopP)), (o => o.AutoencoderWeightAveraging = 1, nameof(XTTSv2Options.AutoencoderWeightAveraging)), (o => o.DropoutRate = 0.1, nameof(XTTSv2Options.DropoutRate)),
        })
        {
            var options = new XTTSv2Options();
            change(options);
            Assert.Contains(name, Assert.Throws<ArgumentException>(options.Validate).Message);
        }
    }
}
