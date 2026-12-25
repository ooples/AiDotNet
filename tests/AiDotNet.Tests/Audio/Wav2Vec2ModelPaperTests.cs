using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// wav2vec 2.0 for speech recognition (Baevski et al. 2020) against transformers' Wav2Vec2ForCTC, its tokenizer and its
/// long-audio windows (tools/reference-data/wav2vec2_ctc_reference.py), in the BASE and LARGE-LV60 forms.
/// </summary>
public class Wav2Vec2ModelPaperTests
{
    private static readonly JsonElement Reference = Load();

    [Fact]
    public void FineTuningSchedule_MatchesFairseqAtPhaseBoundariesAndMidpoints()
    {
        const double peak = 0.002;
        var scheduler = Wav2Vec2Model<double>.FineTuningSchedule(peak, 100);
        Assert.True(FusedLrScheduleMapper.TryMap(scheduler, out var fused));
        Assert.Equal(0.01 * peak, scheduler.CurrentLearningRate, 14);
        foreach (var (step, scale) in new[] { (0, 0.01), (5, 0.505), (10, 1.0), (49, 1.0), (50, 1.0),
            (75, Math.Sqrt(0.05)), (100, 0.05), (101, 0.05) })
        {
            Assert.Equal(scale * peak, scheduler.GetLearningRateAtStep(step), 14);
            Assert.Equal(scale * peak, fused!.GetLr(step + 1), 14);
        }

        scheduler.Step();
        scheduler.Reset();
        Assert.Equal(0.01 * peak, scheduler.CurrentLearningRate, 14);
        var linear = TriStageScheduler.FromFractions(peak, 100, 0.1, 0.4, 0.05 * peak);
        Assert.Equal(0.525 * peak, linear.GetLearningRateAtStep(75), 14);
    }

    private static JsonElement Load()
    {
        string relative = Path.Combine("Audio", "ReferenceData", "wav2vec2_ctc_reference.json");
        string copied = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(copied)) return JsonDocument.Parse(File.ReadAllText(copied)).RootElement;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "tests", "AiDotNet.Tests", relative))).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    // The generator's weight(name, count).
    private static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        bool scale = name.EndsWith("original0", StringComparison.Ordinal) || name.EndsWith("norm.weight", StringComparison.Ordinal);
        double size = name.Contains("conv_layers") ? 0.05 : 0.3;
        var values = new double[count];
        for (int k = 0; k < count; k++)
        {
            double v = Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97)));
            values[k] = scale ? 1 + (0.2 * v) : size * v;
        }

        return values;
    }

    private static double Sample(int row, int t)
        => (0.2 * Math.Sin(0.05 * t * (row + 1))) + (0.1 * Math.Sin(1e-5 * t * t)) + (0.05 * Math.Cos(0.31 * t)) + 0.02;

    private static Tensor<double> Recording(int rows, int samples)
    {
        var x = new Tensor<double>(rows == 1 ? new[] { samples } : new[] { rows, samples });
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < samples; t++) x[(r * samples) + t] = Sample(r, t);
        return x;
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.OneDimensional,
        NeuralNetworkTaskType.SequenceToSequence, inputSize: 3200, outputSize: 32);

    private static Wav2Vec2Model<double> Create(bool large = false, Action<Wav2Vec2ModelOptions>? change = null, bool load = true)
    {
        var options = new Wav2Vec2ModelOptions
        {
            HiddenDim = 16, NumTransformerLayers = 2, NumHeads = 2, FfDim = 32, PositionalConvGroups = 4, StableLayerNorm = large,
            ActivationDropout = 0, LayerDrop = 0, MaskTimeProbability = 0, MaskFeatureProbability = 0,
        };
        change?.Invoke(options);
        var model = new Wav2Vec2Model<double>(Architecture(), options);
        if (load) model.LoadTorchWeights((name, shape) => Weight(name, shape.Aggregate(1, (a, b) => a * b)));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}] {expected[i]} against {actual[i]}");
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Logits_MatchTransformers(int index)
    {
        await Task.Yield();
        var expected = Reference.GetProperty("cases")[index];
        using var model = Create(expected.GetProperty("large").GetBoolean());

        var logits = model.Predict(Recording(2, 3200));

        Assert.Equal(new[] { 2, expected.GetProperty("frames").GetInt32(), 32 }, logits.Shape.ToArray());
        AssertClose(Values(expected.GetProperty("logits")), logits.ToArray(), 1e-9);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task EncoderCheckpoint_NeedsNeitherPrefixNorHead(bool pretraining)
    {
        await Task.Yield();
        void Configure(Wav2Vec2ModelOptions options)
        {
            options.FeatureEncoderDim = 8;
            if (pretraining)
                options.Pretraining = new Wav2Vec2PretrainingOptions
                {
                    QuantizationCodebookSize = 8, CodevectorDim = 8, ProjectedCodevectorDim = 8,
                };
        }

        using var complete = Create(change: Configure);
        using var encoderOnly = Create(change: Configure, load: false);
        var head = encoderOnly.Layers.Last().GetParameters().ToArray();
        encoderOnly.LoadEncoderWeights((name, shape) =>
        {
            Assert.DoesNotContain("wav2vec2.", name);
            Assert.DoesNotContain("lm_head.", name);
            Assert.DoesNotContain("quantizer.", name);
            return Weight("wav2vec2." + name, shape.Aggregate(1, (a, b) => a * b));
        });
        var audio = Recording(1, 3200);
        AssertClose(complete.ExtractEmbeddings(audio).ToArray(), encoderOnly.ExtractEmbeddings(audio).ToArray(), 1e-9);
        Assert.Equal(head, encoderOnly.Layers.Last().GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task HeldOutTranscripts_UseUnregularizedCtcLoss(int index)
    {
        await Task.Yield();
        var reference = Reference.GetProperty("cases")[index];
        using var model = Create(reference.GetProperty("large").GetBoolean(), options => options.FinalDropout = 0.3);
        var input = Recording(2, 3200);
        var labels = new Tensor<double>(new double[] { 11, 5, 15, 15, 8, 7, 20, -100, -100, -100 }, new[] { 2, 5 });
        double expected = reference.GetProperty("losses")[0].GetDouble();
        double actual = model.EvaluateHeldOutLoss(input, labels, model.DefaultLossFunction);
        Assert.InRange(actual - expected, -1e-7, 1e-7);

        // Per-frame targets still use the requested loss, without dropout.
        var logits = model.Predict(input);
        var frameLoss = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>();
        Assert.Equal(0.0, model.EvaluateHeldOutLoss(input, logits, frameLoss), 10);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0.0)]
    [InlineData(1e-5)]
    public async Task TranscriptStep_UsesConfiguredModelClipWithDefaultOptimizer(double limit)
    {
        await Task.Yield();
        using var model = Create(change: options =>
        {
            options.FeatureEncoderDim = 8;
            options.MaxGradNorm = limit;
            options.LayerDrop = 0.05; // Exercise the eager step, which reports the pre-clip norm.
        });
        var labels = new Tensor<double>(new double[] { 11, 5, 15, 15, 8, 7, 20, -100, -100, -100 }, new[] { 2, 5 });
        model.Train(Recording(2, 3200), labels);
        Assert.Equal(limit > 0 ? 1L : 0L, model.GradientClipCount);
        if (limit > 0) Assert.True(model.TryGetLastGradientNorm(allowDeviceRead: true) > limit);
    }

    [Theory(Timeout = 240000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task ThreeAdamSteps_MatchPyTorch(int index)
    {
        await Task.Yield();
        var expected = Reference.GetProperty("cases")[index];
        bool large = expected.GetProperty("large").GetBoolean();
        using var model = Create(large);
        using var trained = new Wav2Vec2Model<double>(Architecture(), (Wav2Vec2ModelOptions)model.GetOptions(),
            optimizer: new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            { InitialLearningRate = 1e-3, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-8, UseAdaptiveLearningRate = false, UseAdaptiveBetas = false, EnableGradientClipping = false }));
        trained.LoadTorchWeights((name, shape) => Weight(name, shape.Aggregate(1, (a, b) => a * b)));
        var x = Recording(2, 3200);
        var labels = new Tensor<double>(new double[] { 11, 5, 15, 15, 8, 7, 20, -100, -100, -100 }, new[] { 2, 5 });

        var losses = new double[3];
        for (int step = 0; step < 3; step++)
        {
            trained.Train(x, labels);
            losses[step] = trained.GetLastLoss();
        }

        AssertClose(Values(expected.GetProperty("losses")), losses, 1e-7);
        AssertClose(Values(expected.GetProperty("trained")), trained.Predict(x).ToArray(), 1e-6);
    }

    [Theory(Timeout = 240000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Transcribe_ReadsLongRecordingsInWindows(int index)
    {
        await Task.Yield();
        var expected = Reference.GetProperty("cases")[index];
        using var model = Create(expected.GetProperty("large").GetBoolean(), o => o.MaxAudioLengthSeconds = 1);

        var logits = model.WindowedLogits(Recording(1, 56000));

        Assert.Equal(new[] { expected.GetProperty("window_frames").GetInt32(), 32 }, logits.Shape.ToArray());
        AssertClose(Values(expected.GetProperty("windows")), logits.ToArray().Where((_, i) => i % 7 == 0).ToArray(), 1e-9);
        var result = model.Transcribe(Recording(1, 56000));
        Assert.Equal(model.Decode(logits).Text, result.Text);
        Assert.Equal(3.5, result.DurationSeconds, 9);
        Assert.Empty(result.Segments);
        using var timed = Create(expected.GetProperty("large").GetBoolean(), o => { o.MaxAudioLengthSeconds = 1; o.ReturnTimestamps = true; });
        Assert.Equal(model.Decode(logits).Words.Select(w => w.Text), timed.Transcribe(Recording(1, 56000)).Segments.Select(w => w.Text));
    }

    [Fact(Timeout = 120000)]
    public async Task AWindowWithoutLength_IsRefused()
    {
        await Task.Yield();
        Assert.Throws<ArgumentException>(() => Create(change: o => o.MaxAudioLengthSeconds = 0));
        Wav2Vec2ModelOptions? kept = null;
        using var model = Create(change: o => kept = o);
        Assert.NotNull(kept);
        kept.MaxAudioLengthSeconds = 0;
        Assert.Throws<InvalidOperationException>(() => model.Transcribe(Recording(1, 3200)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FinalLayerAndWeightedFeatures_UseTheEncoderOutput(bool stable)
    {
        using var model = Create(large: stable);
        var input = Recording(1, 3200);
        var expected = model.ExtractEmbeddings(input).ToArray();
        Assert.Equal(expected, model.ExtractLayerFeatures(input, -1).ToArray());
        Assert.Equal(expected, model.ExtractLayerFeatures(input, 1).ToArray());
        Assert.Equal(expected, model.ExtractWeightedFeatures(input, new[] { 0.0, 1.0 }).ToArray());
        var first = model.ExtractLayerFeatures(input, 0).ToArray();
        Assert.NotEqual(expected, first);
        Assert.Equal(first, model.ExtractWeightedFeatures(input, new[] { 1.0, 0.0 }).ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ShortInputs_ProduceOneFramePerRowAcrossPredictionAndExtraction(bool stable)
    {
        using var model = Create(large: stable);
        var batch = Recording(2, 100);
        Assert.Equal(new[] { 2, 1, 32 }, model.Predict(batch).Shape.ToArray());
        foreach (var extract in new Func<Tensor<double>, Tensor<double>>[]
        {
            model.ExtractEmbeddings, x => model.ExtractLayerFeatures(x, 0), x => model.ExtractWeightedFeatures(x)
        })
        {
            var grouped = extract(batch);
            Assert.Equal(new[] { 2, 1, 16 }, grouped.Shape.ToArray());
            for (int i = 0; i < 2; i++)
            {
                var row = new Tensor<double>(batch.ToArray().Skip(i * 100).Take(100).ToArray(), new[] { 100 });
                var single = extract(row);
                Assert.Equal(new[] { 1, 16 }, single.Shape.ToArray());
                AssertClose(single.ToArray(), grouped.ToArray().Skip(i * 16).Take(16).ToArray(), 1e-9);
            }
        }
    }

    [Fact]
    public void EncoderCheckpoint_UsesBareNamesAndPreservesSingletonBatch()
    {
        using var model = Create(load: false);
        int reads = 0;
        model.LoadEncoderWeights((name, shape) =>
        {
            Assert.DoesNotMatch(@"^(wav2vec2|lm_head|quantizer|project_q|project_hid)\.", name);
            reads++;
            return Weight("wav2vec2." + name, shape.Aggregate(1, (a, b) => a * b));
        });
        Assert.True(reads > 0);
        var audio = Recording(1, 3200);
        var batch = new Tensor<double>(audio.ToArray(), new[] { 1, 3200 });
        foreach (var extract in new Func<Tensor<double>, Tensor<double>>[]
        {
            model.ExtractEmbeddings, x => model.ExtractLayerFeatures(x), x => model.ExtractWeightedFeatures(x)
        })
        {
            var single = extract(audio);
            var grouped = extract(batch);
            Assert.Equal(2, single.Rank);
            Assert.Equal(new[] { 1, single.Shape[0], single.Shape[1] }, grouped.Shape.ToArray());
            Assert.Equal(single.ToArray(), grouped.ToArray());
        }
    }

    /// <summary>The network's own last state is its output, which HuBERT's layer features read too.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LastLayerState_IsTheEncoderOutput(bool stableLayerNorm)
    {
        var network = new AiDotNet.Audio.Foundations.Wav2Vec2Network<double>(AiDotNetEngine.Current,
            new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>(), new AiDotNet.Audio.Foundations.Wav2Vec2Configuration
            {
                ConvDims = new[] { 8, 8 }, ConvKernels = new[] { 10, 3 }, ConvStrides = new[] { 5, 2 }, HiddenSize = 16, Layers = 2,
                Heads = 2, IntermediateSize = 32, PositionalConvKernel = 8, PositionalConvGroups = 4, StableLayerNorm = stableLayerNorm,
            });
        network.InitializeLikeReference(new Random(3));
        var output = network.Forward(Recording(1, 400), training: false, new Random(5));
        Assert.Equal(3, output.LayerStates.Count);
        Assert.Equal(output.Hidden.ToArray(), output.LayerStates[2].ToArray());
    }

    /// <summary>fairseq's require_same_masks: the utterances of a batch have as many masked frames, and channels, as each other.</summary>
    [Fact]
    public void Masks_CoverAsMuchOfEveryUtterance()
    {
        var network = new Wav2Vec2CtcStack<double>(AiDotNetEngine.Current, new Wav2Vec2ModelOptions
        {
            HiddenDim = 16, NumTransformerLayers = 1, NumHeads = 2, FfDim = 32, PositionalConvGroups = 4, MaskFeatureProbability = 0.5,
        }.ToConfiguration(), 32, 1).Network;
        var random = new Random(5);
        bool overlapped = false;
        for (int draw = 0; draw < 20; draw++)
        {
            var frames = network.DrawMask(4, 200, 0.5, random);
            var frameCounts = Enumerable.Range(0, 4).Select(b => Enumerable.Range(0, 200).Count(t => frames[b, t])).ToArray();
            var channelCounts = network.DrawFeatureMask(4, 768, random).Select(row => row.Count(m => m)).ToArray();
            Assert.Single(frameCounts.Distinct());
            Assert.Single(channelCounts.Distinct());
            Assert.InRange(frameCounts[0], 1, 110);
            Assert.InRange(channelCounts[0], 1, 7 * 64);
            overlapped |= channelCounts[0] % 64 != 0;
        }
        Assert.True(overlapped);
    }

    [Fact]
    public void Decoding_MatchesTheTokenizer_WithWordTimesAndConfidences()
    {
        using var model = Create(load: false);
        var expected = Reference.GetProperty("decoding");
        int[] path = expected.GetProperty("path").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        // Every frame's symbol has the odds e^margin against each of the other 31.
        double Margin(int frame) => 3 + (0.1 * frame);
        double Probability(int frame) => 1 / (1 + (31 * Math.Exp(-Margin(frame))));
        double Mean(int from, int to) => Math.Exp(Enumerable.Range(from, to - from).Average(f => Math.Log(Probability(f))));
        var logits = new Tensor<double>(new[] { path.Length + 2, 32 });
        for (int f = 0; f < path.Length; f++) logits[(f * 32) + path[f]] = Margin(f);
        // A closing </s> is not text.
        for (int f = path.Length; f < path.Length + 2; f++) logits[(f * 32) + 2] = Margin(f);

        var (text, confidence, words) = model.Decode(logits);

        Assert.Equal(expected.GetProperty("text").GetString(), text);
        Assert.Equal(Mean(0, path.Length + 2), confidence, 12);
        var spans = expected.GetProperty("words").EnumerateArray().ToArray();
        Assert.Equal(spans.Length, words.Count);
        for (int w = 0; w < spans.Length; w++)
        {
            int start = spans[w][1].GetInt32(), end = spans[w][2].GetInt32();
            Assert.Equal(spans[w][0].GetString(), words[w].Text);
            Assert.Equal(start * 0.02, words[w].StartTime, 12);
            Assert.Equal(end * 0.02, words[w].EndTime, 12);
            Assert.Equal(Mean(start, end), words[w].Confidence, 12);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreTheReleasedBaseModel()
    {
        await Task.Yield();
        using var model = new Wav2Vec2Model<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.SequenceToSequence, inputSize: 16000, outputSize: 32));
        // The mask embedding is a parameter of wav2vec2-base-960h too.
        Assert.Equal(Reference.GetProperty("parameters").GetInt64(),
            AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(model.Layers).Sum(p => (long)p.Length));
    }

    /// <summary>transformers' Wav2Vec2PreTrainedModel._init_weights and fairseq's encoder: the untrained weights' spread.</summary>
    [Fact(Timeout = 120000)]
    public async Task UntrainedWeights_AreDrawnLikeTheOfficialCode()
    {
        await Task.Yield();
        var layers = new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>();
        var network = new Wav2Vec2Network<double>(AiDotNetEngine.Current, layers, new Wav2Vec2ModelOptions
        { HiddenDim = 128, NumTransformerLayers = 1, NumHeads = 4, FfDim = 256, FeatureEncoderDim = 64 }.ToConfiguration());
        network.InitializeLikeReference(new Random(3));
        static double Deviation(Tensor<double> w) => Math.Sqrt(w.ToArray().Average(v => v * v));
        Tensor<double> Weight(AiDotNet.NeuralNetworks.Layers.LayerBase<double> layer) =>
            AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(new[] { layer }).OrderByDescending(p => p.Length).First();
        void Near(double expected, double actual) => Assert.InRange(actual / expected, 0.93, 1.07);

        // The second convolution: Kaiming normal over 64 channels times 3 taps.
        Near(Math.Sqrt(2.0 / (64 * 3)), Deviation(Weight(network.ConvLayers[1].Conv)));
        // The projection into the encoder: uniform within the root of 1/64.
        Near(Math.Sqrt(1.0 / 64 / 3), Deviation(Weight(network.Projection)));
        Near(0.02, Deviation(Weight(network.EncoderLayers[0].Query)));
        Near(0.02, Deviation(Weight(network.EncoderLayers[0].Intermediate)));
        // The mask embedding: uniform between 0 and 1.
        Assert.InRange(Weight(network.MaskEmbedding).ToArray().Average(), 0.4, 0.6);
    }

    [Fact(Timeout = 120000)]
    public async Task SampleRate_IsTheRecordings()
    {
        await Task.Yield();
        using var native = Create();
        using var telephone = Create(change: o => o.SampleRate = 8000);
        // The same slow tone at both rates.
        static Tensor<double> Tone(int rate) => new(Enumerable.Range(0, rate).Select(t => 0.3 * Math.Sin(2 * Math.PI * 220 * t / rate)).ToArray(), new[] { rate });

        var expected = native.Predict(Tone(16000)).ToArray();
        var actual = telephone.Predict(Tone(8000)).ToArray();

        Assert.Equal(expected.Length, actual.Length);
        // The resampler's edges ring, so the frames in the middle are compared.
        for (int i = 10 * 32; i < 39 * 32; i++) Assert.Equal(expected[i], actual[i], 1);
        Assert.Equal(1.0, telephone.Transcribe(Tone(8000)).DurationSeconds, 9);
    }

    [Fact(Timeout = 120000)]
    public async Task ATranscriptLongerThanItsFrames_ChangesNothing()
    {
        await Task.Yield();
        using var model = Create();
        var x = Recording(1, 720);   // two frames
        var before = model.Predict(x).ToArray();

        model.Train(x, new Tensor<double>(new double[] { 5, 6, 7 }, new[] { 3 }));

        Assert.Equal(0, model.GetLastLoss());
        Assert.Equal(before, model.Predict(x).ToArray());
        Assert.Throws<ArgumentException>(() => model.Train(x, new Tensor<double>(new double[] { 0 }, new[] { 1 })));
        Assert.Throws<ArgumentException>(() => model.Train(x, new Tensor<double>(new double[] { 32 }, new[] { 1 })));
    }

    [Fact(Timeout = 240000)]
    public async Task AiModelBuilder_TrainsAndPredicts()
    {
        await Task.Yield();
        using var model = Create();
        var before = model.Predict(Recording(1, 3200)).ToArray();
        var x = Recording(12, 3200);
        var y = new Tensor<double>(Enumerable.Range(0, 24).Select(i => 5.0 + (i % 9)).ToArray(), new[] { 12, 2 });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 2, InitialLearningRate = 1e-3 }))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .BuildAsync();

        var one = Recording(1, 3200);
        var built = Assert.IsType<Wav2Vec2Model<double>>(result.Model);
        var direct = built.Predict(one);
        var predicted = result.Predict(one);
        Assert.Equal(new[] { 9, 32 }, direct.Shape.ToArray());
        AssertClose(direct.ToArray(), predicted.ToArray(), 1e-9);
        Assert.NotEqual(before, direct.ToArray());

        using var restored = Create(load: false);
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct.ToArray(), restored.Predict(one).ToArray());
        using var copy = Assert.IsType<Wav2Vec2Model<double>>(built.DeepCopy());
        Assert.Equal(direct.ToArray(), copy.Predict(one).ToArray());
    }
}
