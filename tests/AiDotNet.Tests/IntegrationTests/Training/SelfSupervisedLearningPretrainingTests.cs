using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.ActiveLearning.StoppingCriteria;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// Asserts that a self-supervised method configured via ConfigureSelfSupervisedLearningMethod runs a
/// default pretraining loop and surfaces the pretraining report (with collapse detection + linear probe).
/// </summary>
public class SelfSupervisedLearningPretrainingTests
{
    /// <summary>A minimal SSL method: decreasing loss, and a configurable encoder output for the tests.</summary>
    private sealed class FakeMethod : ISelfSupervisedLearningMethod<double>
    {
        private readonly bool _collapse;
        private int _step;
        public FakeMethod(bool collapse) => _collapse = collapse;
        public string Name => "fake-ssl";
        public SelfSupervisedLearningMethodCategory Category => default;
        public bool RequiresMemoryBank => false;
        public bool UsesMomentumEncoder => false;
        public INeuralNetwork<double> GetEncoder() => throw new NotImplementedException();
        public SelfSupervisedLearningStepResult<double> TrainStep(
            Tensor<double> batch, SelfSupervisedLearningAugmentationContext<double>? augmentationContext = null)
        {
            _step++;
            return new SelfSupervisedLearningStepResult<double> { Loss = 1.0 / _step };
        }
        public Tensor<double> Encode(Tensor<double> input)
        {
            if (!_collapse) return input; // identity → varied representations
            int rows = input.Shape[0];
            var collapsed = new Tensor<double>(new[] { rows, input.Length / rows });
            for (int i = 0; i < collapsed.Length; i++) collapsed[i] = 0.5; // all inputs → same point
            return collapsed;
        }
        public void Reset() { }
        public Vector<double> GetParameters() => new Vector<double>(0);
        public void SetParameters(Vector<double> parameters) { }
        public long ParameterCount => 0;
        public void OnEpochStart(int epoch) { }
        public void OnEpochEnd(int epoch) { }
    }

    private static NeuralNetwork<double> BuildModel(int inputSize, int outputSize)
    {
        var layers = new System.Collections.Generic.List<ILayer<double>>
        {
            new DenseLayer<double>(6, (IActivationFunction<double>)new ReLUActivation<double>()),
            new DenseLayer<double>(outputSize),
        };
        var arch = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputSize, outputSize: outputSize, layers: layers);
        return new NeuralNetwork<double>(arch);
    }

    private static (Tensor<double> X, Tensor<double> Y) BuildData(int rows = 40, int cols = 4, int outs = 2)
    {
        var x = new Tensor<double>(new[] { rows, cols });
        var y = new Tensor<double>(new[] { rows, outs });
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++) x[i, j] = Math.Sin((i + j) * 0.2);
            for (int o = 0; o < outs; o++) y[i, o] = Math.Cos((i + o) * 0.2);
        }

        return (x, y);
    }

    [Fact(Timeout = 120000)]
    public async Task ConfigureSelfSupervisedLearningMethod_RunsDefaultPretraining_AndSurfacesReport()
    {
        // Single-output targets so the linear probe (one target per sample) runs.
        var (x, y) = BuildData(outs: 1);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(BuildModel(4, 1))
            .ConfigureSelfSupervisedLearningMethod(new FakeMethod(collapse: false))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        var report = result.SelfSupervisedLearningPretrainingResult;
        Assert.NotNull(report);
        Assert.Equal("fake-ssl", report?.MethodName);
        Assert.True((report ?? throw new InvalidOperationException("report is null where it is required.")).StepsRun > 0, "no pretraining steps ran");
        Assert.False(report.CollapseDetected, "varied representations should not read as collapse");
        Assert.NotNull(report.LinearProbeR2); // one target per sample, so a probe runs
    }

    [Fact(Timeout = 120000)]
    public async Task DefaultPretraining_DetectsRepresentationCollapse()
    {
        var (x, y) = BuildData();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(BuildModel(4, 2))
            .ConfigureSelfSupervisedLearningMethod(new FakeMethod(collapse: true))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        Assert.NotNull(result.SelfSupervisedLearningPretrainingResult);
        Assert.True(result.SelfSupervisedLearningPretrainingResult?.CollapseDetected == true,
            "constant representations should be flagged as collapse");
    }

    [Fact(Timeout = 120000)]
    public async Task NoSelfSupervisedMethod_LeavesReportNull()
    {
        var (x, y) = BuildData();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(BuildModel(4, 2))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        Assert.Null(result.SelfSupervisedLearningPretrainingResult);
    }

    // ---- Without a configured model: the method's encoder is trained on pictures and is the result. ----

    private const int PictureSize = 8;
    private const int PictureChannels = 3;
    private const int EncoderOutputs = 16;
    private const int PatchSize = 2;
    private const int PatchValues = PictureChannels * PatchSize * PatchSize;

    public static IEnumerable<object[]> Methods() => new[]
    {
        new object[] { "BYOL" }, new object[] { "BarlowTwins" }, new object[] { "DINO" }, new object[] { "MAE" },
        new object[] { "MoCo" }, new object[] { "MoCoV2" }, new object[] { "MoCoV3" }, new object[] { "SimSiam" },
        new object[] { "iBOT" },
    };

    /// <summary>
    /// Pictures of two kinds, horizontal stripes (even rows) and vertical stripes (odd rows), each with its own phase,
    /// brightness and noise.
    /// </summary>
    private static Tensor<double> Pictures(int count, int seed)
    {
        var random = new Random(seed);
        var pictures = new Tensor<double>(new[] { count, PictureChannels, PictureSize, PictureSize });
        for (int n = 0; n < count; n++)
        {
            double phase = random.NextDouble() * 4, light = 0.3 + 0.4 * random.NextDouble();
            for (int channel = 0; channel < PictureChannels; channel++)
                for (int y = 0; y < PictureSize; y++)
                    for (int x = 0; x < PictureSize; x++)
                    {
                        double wave = Math.Sin(((n % 2 == 0 ? y : x) + phase) * Math.PI / 2);
                        pictures[n, channel, y, x] = Math.Min(1, Math.Max(0, light + 0.25 * wave + 0.05 * random.NextDouble()));
                    }
        }

        return pictures;
    }

    /// <summary>An encoder of pictures. Every call gives the same weights, as a momentum copy needs.</summary>
    private static NeuralNetwork<double> PictureEncoder()
    {
        var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: PictureSize, inputWidth: PictureSize,
            inputDepth: PictureChannels, outputSize: EncoderOutputs,
            layers: new List<ILayer<double>>
            {
                new FlattenLayer<double>(),
                new DenseLayer<double>(32, activationFunction: new ReLUActivation<double>()),
                new DenseLayer<double>(EncoderOutputs, activationFunction: new IdentityActivation<double>()),
            }) { RandomSeed = 7 });
        _ = encoder.Predict(new Tensor<double>(new[] { 1, PictureChannels, PictureSize, PictureSize }));
        return encoder;
    }

    /// <summary>An encoder of patches [batch, patches, values], as MAE trains one. Without a decoder it gives patches.</summary>
    private static NeuralNetwork<double> PatchEncoder()
    {
        int patches = PictureSize / PatchSize * (PictureSize / PatchSize);
        var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional, NeuralNetworkTaskType.Regression, inputHeight: patches, inputWidth: PatchValues,
            outputSize: PatchValues,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(32, activationFunction: new ReLUActivation<double>()),
                new DenseLayer<double>(PatchValues, activationFunction: new IdentityActivation<double>()),
            }) { RandomSeed = 7 });
        _ = encoder.Predict(new Tensor<double>(new[] { 1, patches, PatchValues }));
        return encoder;
    }

    /// <summary>A small vision transformer that gives its class token and patch tokens, which iBOT's patch term reads.</summary>
    private static NeuralNetwork<double> TokenEncoder()
    {
        var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: PictureSize, inputWidth: PictureSize,
            inputDepth: PictureChannels, outputSize: EncoderOutputs,
            layers: new List<ILayer<double>>
            {
                new PatchEmbeddingLayer<double>(PatchSize, EncoderOutputs),
                new PrependCLSTokenLayer<double>(EncoderOutputs, seed: 7),
                new TransformerEncoderLayer<double>(2, 32, EncoderOutputs),
            }) { RandomSeed = 7 });
        _ = encoder.Predict(new Tensor<double>(new[] { 1, PictureChannels, PictureSize, PictureSize }));
        return encoder;
    }

    private static NeuralNetwork<double> Encoder(string method) => method switch
    {
        "MAE" => PatchEncoder(),
        "iBOT" => TokenEncoder(),
        _ => PictureEncoder(),
    };

    // The heads and the queue are small; everything else keeps the method's defaults.
    private static ISelfSupervisedLearningMethod<double> Method(string method)
    {
        var encoder = Encoder(method);
        return method switch
        {
            "BYOL" => BYOL<double>.Create(encoder, _ => PictureEncoder(), EncoderOutputs, projectionDim: 8, hiddenDim: 32),
            "BarlowTwins" => BarlowTwins<double>.Create(encoder, EncoderOutputs, projectionDim: 8, hiddenDim: 32),
            "DINO" => DINO<double>.Create(encoder, _ => PictureEncoder(), EncoderOutputs, projectionDim: 8, hiddenDim: 32, outputDim: 16),
            "MAE" => MAE<double>.Create(encoder, patchSize: PatchSize, imageSize: PictureSize),
            "MoCo" => MoCo<double>.Create(encoder, _ => PictureEncoder(), EncoderOutputs, projectionDim: 8, queueSize: 16),
            "MoCoV2" => MoCoV2<double>.Create(encoder, _ => PictureEncoder(), EncoderOutputs, projectionDim: 8, hiddenDim: 32, queueSize: 16),
            "MoCoV3" => MoCoV3<double>.Create(encoder, _ => PictureEncoder(), EncoderOutputs, projectionDim: 8, hiddenDim: 32),
            "SimSiam" => SimSiam<double>.Create(encoder, EncoderOutputs, projectionDim: 8, hiddenDim: 32, predictorHiddenDim: 16),
            "iBOT" => iBOT<double>.Create(encoder, _ => TokenEncoder(), EncoderOutputs, outputDim: 16, hiddenDim: 32),
            _ => throw new ArgumentOutOfRangeException(nameof(method), method, "Unknown method."),
        };
    }

    /// <summary>
    /// The recipes turn the hue as well (SimCLR, arXiv 2002.05709, section 3.1): brightness and contrast alone move
    /// all channels alike and leave (red - green) / (green - blue) at 1 for this colour, whatever they draw.
    /// </summary>
    [Theory]
    [InlineData("SimCLR")]
    [InlineData("BYOL")]
    public void AView_ChangesTheHueOfAColour_ButNotOfGrey(string recipe)
    {
        double[] Colours(double red, double green, double blue)
        {
            const int Pixels = PictureSize * PictureSize;
            var picture = Enumerable.Repeat(red, Pixels).Concat(Enumerable.Repeat(green, Pixels)).Concat(Enumerable.Repeat(blue, Pixels));
            var batch = new Tensor<double>(
                Enumerable.Repeat(picture.ToArray(), 16).SelectMany(p => p).ToArray(), new[] { 16, 3, PictureSize, PictureSize });
            var policies = new SelfSupervisedLearningAugmentationPolicies<double>(5);
            var view = (recipe == "SimCLR" ? policies.ApplySimCLR(batch) : policies.ApplyBYOL(batch)).view1.ToArray();
            return Enumerable.Range(0, 16).Select(i =>
            {
                double r = view[i * 3 * Pixels], g = view[(i * 3 + 1) * Pixels], b = view[(i * 3 + 2) * Pixels];
                return (r - g) - (g - b);
            }).ToArray();
        }

        Assert.Contains(Colours(0.5, 0.45, 0.4), difference => Math.Abs(difference) > 1e-3);
        Assert.All(Colours(0.45, 0.45, 0.45), difference => Assert.True(Math.Abs(difference) < 1e-9));
    }

    /// <summary>
    /// A batch that holds one picture several times does not get one view for all of them, nor the same views on both
    /// sides; the same seed gives the same views.
    /// </summary>
    [Theory]
    [InlineData("SimCLR")]
    [InlineData("BYOL")]
    [InlineData("MoCoV2")]
    [InlineData("DINO")]
    public void EveryPictureOfABatch_GetsItsOwnViews(string recipe)
    {
        const int Copies = 4;
        var one = Pictures(1, seed: 1).ToArray();
        var batch = new Tensor<double>(
            Enumerable.Range(0, Copies).SelectMany(_ => one).ToArray(), new[] { Copies, PictureChannels, PictureSize, PictureSize });

        double[][] Views(int seed)
        {
            var policies = new SelfSupervisedLearningAugmentationPolicies<double>(seed);
            Tensor<double>[] sides;
            if (recipe == "DINO")
            {
                var (globalViews, localViews) = policies.ApplyDINO(batch, 2, 2);
                sides = globalViews.Concat(localViews).ToArray();
            }
            else
            {
                var (first, second) = recipe switch
                {
                    "SimCLR" => policies.ApplySimCLR(batch),
                    "BYOL" => policies.ApplyBYOL(batch),
                    _ => policies.ApplyMoCoV2(batch),
                };
                sides = new[] { first, second };
            }

            Assert.All(sides, side => Assert.Equal(batch.Shape.ToArray(), side.Shape.ToArray()));
            return sides.SelectMany(side => Enumerable.Range(0, Copies)
                .Select(i => side.ToArray().Skip(i * one.Length).Take(one.Length).ToArray())).ToArray();
        }

        var views = Views(5);
        bool Differ(double[] a, double[] b) => a.Zip(b, (p, q) => Math.Abs(p - q)).Max() > 1e-6;
        for (int side = 0; side < views.Length; side += Copies)
        {
            Assert.True(Enumerable.Range(1, Copies - 1).Any(copy => Differ(views[side], views[side + copy])),
                $"{recipe}: view {side / Copies} is the same for every picture of the batch.");
            Assert.True(side == 0 || Enumerable.Range(0, Copies).Any(copy => Differ(views[copy], views[side + copy])),
                $"{recipe}: view {side / Copies} equals the first one.");
        }

        Assert.Equal(views, Views(5));
        Assert.NotEqual(views, Views(6));
    }

    /// <summary>
    /// MAE's encoder reads each patch together with its place: the encoder here treats every patch alike, so without the
    /// places two patches that swap would only swap their answers.
    /// </summary>
    [Fact]
    public void MAE_AnswersDifferently_WhenPatchesSwapPlaces()
    {
        var method = Method("MAE");
        var picture = Pictures(1, seed: 1);
        var swapped = new Tensor<double>(picture.ToArray(), picture.Shape.ToArray());
        // The first patch and the one two patches down and one to the right (patch 9 of a 4 x 4 grid).
        for (int channel = 0; channel < PictureChannels; channel++)
            for (int y = 0; y < PatchSize; y++)
                for (int x = 0; x < PatchSize; x++)
                {
                    swapped[0, channel, y, x] = picture[0, channel, 2 * PatchSize + y, PatchSize + x];
                    swapped[0, channel, 2 * PatchSize + y, PatchSize + x] = picture[0, channel, y, x];
                }

        var before = method.Encode(picture).ToArray();
        var after = method.Encode(swapped).ToArray();

        double[] Answer(double[] values, int patch) => values.Skip(patch * PatchValues).Take(PatchValues).ToArray();
        double Distance(double[] a, double[] b) => a.Zip(b, (p, q) => Math.Abs(p - q)).Max();
        Assert.True(Distance(Answer(before, 0), Answer(after, 9)) > 1e-6, "the first patch gives the same answer at its new place");
        Assert.True(Distance(Answer(before, 9), Answer(after, 0)) > 1e-6, "the other patch gives the same answer at its new place");
        // A patch that stayed keeps its answer: this encoder looks at one patch at a time.
        Assert.True(Distance(Answer(before, 5), Answer(after, 5)) < 1e-12);
    }

    /// <summary>
    /// A momentum encoder normalizes each training batch with that batch's statistics and keeps running averages of its
    /// own; it neither stays at the initial 0 and 1 nor takes the online encoder's.
    /// </summary>
    [Fact]
    public void AMomentumEncoder_KeepsItsOwnBatchNormAverages()
    {
        static (NeuralNetwork<double> Encoder, BatchNormalizationLayer<double> Norm) WithNorm()
        {
            var norm = new BatchNormalizationLayer<double>(12);
            var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: PictureSize, inputWidth: PictureSize,
                inputDepth: PictureChannels, outputSize: EncoderOutputs,
                layers: new List<ILayer<double>>
                {
                    new FlattenLayer<double>(),
                    new DenseLayer<double>(12, activationFunction: new IdentityActivation<double>()),
                    norm,
                    new DenseLayer<double>(EncoderOutputs, activationFunction: new IdentityActivation<double>()),
                }) { RandomSeed = 7 });
            _ = encoder.Predict(new Tensor<double>(new[] { 1, PictureChannels, PictureSize, PictureSize }));
            return (encoder, norm);
        }

        var online = WithNorm();
        var target = WithNorm();
        var method = MoCo<double>.Create(online.Encoder, _ => target.Encoder, EncoderOutputs, projectionDim: 8, queueSize: 16);

        method.TrainStep(Pictures(8, seed: 1));

        var own = target.Norm.GetRunningMean().ToArray();
        Assert.Contains(own, mean => Math.Abs(mean) > 1e-6);
        Assert.Contains(target.Norm.GetRunningVariance().ToArray(), variance => Math.Abs(variance - 1) > 1e-6);
        // The query and the key encoder saw different views, so their averages differ.
        Assert.Contains(own.Zip(online.Norm.GetRunningMean().ToArray(), (a, b) => Math.Abs(a - b)), gap => gap > 1e-9);

        // Encoding outside a training step reads the averages and leaves them alone.
        _ = new MomentumEncoder<double>(target.Encoder).Encode(Pictures(8, seed: 2));
        Assert.Equal(own, target.Norm.GetRunningMean().ToArray());
    }

    /// <summary>The rates a method made by Create trains at without any setting: its paper's, per 256 pictures.</summary>
    [Theory]
    [InlineData("BYOL", 0, 0.2 / 10)]
    [InlineData("BYOL", 9, 0.2)]
    [InlineData("BarlowTwins", 9, 0.2)]
    [InlineData("DINO", 9, 5e-4)]
    [InlineData("iBOT", 9, 5e-4)]
    [InlineData("MAE", 0, 1.5e-4 / 40)]
    [InlineData("MAE", 39, 1.5e-4)]
    [InlineData("MoCoV3", 39, 1.5e-4)]
    [InlineData("SimSiam", 0, 0.05 * 2)] // its default batch is 512
    [InlineData("MoCoV2", 0, 0.03)]
    [InlineData("MoCo", 0, 0.03)]
    [InlineData("MoCo", 119, 0.03)]
    [InlineData("MoCo", 120, 0.003)]
    [InlineData("MoCo", 160, 0.0003)]
    public void WithoutSettings_AMethodTrainsAtItsPapersRate(string name, int epoch, double rate)
    {
        var method = (SelfSupervisedLearningMethodBase<double>)Method(name);

        method.OnEpochStart(epoch);

        Assert.Equal(rate, method.GetEffectiveLearningRate(), 12);
    }

    private static InMemoryDataLoader<double, Tensor<double>, Tensor<double>> InMemory(Tensor<double> pictures) =>
        new(pictures, new Tensor<double>(new[] { pictures.Shape[0], 1 }));

    private static IAiModelBuilder<double, Tensor<double>, Tensor<double>> EncoderBuild(
        ISelfSupervisedLearningMethod<double> method, int epochs, int seed = 3) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureSelfSupervisedLearning(ssl =>
            {
                ssl.Method = method;
                ssl.PretrainingEpochs = epochs;
                ssl.BatchSize = 8;
                ssl.WarmupEpochs = 1;
                ssl.OptimizerType = SelfSupervisedLearningOptimizerType.Adam;
                ssl.LearningRate = 0.1; // per 256 pictures, so 0.003 for a batch of 8
                ssl.Seed = seed;
            });

    private static SelfSupervisedLearningPretrainingResult<double> Report(
        AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>> result) =>
        result.SelfSupervisedLearningPretrainingResult ?? throw new InvalidOperationException("The result has no pretraining report.");

    private static double Largest(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        return a.ToArray().Zip(b.ToArray(), (left, right) => Math.Abs(left - right)).Max();
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Methods))]
    public async Task WithoutAModel_TheMethodLearnsFromPictures_AndItsEncoderIsTheResult(string name)
    {
        var pictures = Pictures(32, seed: 1);
        var probe = Pictures(4, seed: 2);
        var method = Method(name);
        var untrained = method.Encode(probe);

        var result = await EncoderBuild(method, epochs: 16).ConfigureDataLoader(InMemory(pictures)).BuildAsync();

        var report = Report(result);
        Assert.Equal(16, report.EpochsRun);
        Assert.Equal(16 * 4, report.StepsRun);
        Assert.All(report.EpochLosses, loss => Assert.False(double.IsNaN(loss) || double.IsInfinity(loss)));
        // A queue starts with few negatives, which makes MoCo's first epoch easier than the ones after it.
        double early = report.EpochLosses[1], late = report.EpochLosses.Skip(12).Average();
        // The loss of DINO and iBOT is the entropy of the teacher's answer plus the distance to it, and that entropy
        // rises from near zero while the centre catches up (DINO, arXiv 2104.14294, section 5.3 and figure 7), so
        // their loss may rise: see ATeacher_DoesNotGiveEveryPictureOneAnswer. MoCo v2 stays at chance, ln(1 + queue),
        // for these 64 steps: see MoCoV2_FindsThePositiveAmongTheQueue_AfterEnoughSteps.
        if (name is not ("DINO" or "iBOT" or "MoCoV2"))
            Assert.True(late < early, $"{name}: the loss went from {early} to {late}.");

        var features = result.Predict(probe);
        Assert.Equal(4, features.Shape[0]);
        Assert.True(Largest(features, untrained) > 1e-6, $"{name}: the encoder did not change.");
        Assert.True(Largest(features, method.Encode(probe)) < 1e-9, $"{name}: the result is not the trained encoder.");
        if (method is MoCo<double> { MemoryBank: var queue }) Assert.True(queue.IsFull, "the queue was not filled");
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Methods))]
    public async Task ASavedEncoder_GivesTheSameNumbersWhenOpened(string name)
    {
        var probe = Pictures(4, seed: 2);
        var result = await EncoderBuild(Method(name), epochs: 2).ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync();

        var opened = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().DeserializeModel(result.Serialize());

        Assert.True(Largest(result.Predict(probe), opened.Predict(probe)) < 1e-12, $"{name}: the opened encoder answers differently.");
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Methods))]
    public async Task TheSameSeed_GivesTheSameEncoder(string name)
    {
        var probe = Pictures(4, seed: 2);
        async Task<(Tensor<double> Features, double Loss)> Train(int seed)
        {
            var result = await EncoderBuild(Method(name), epochs: 3, seed).ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync();
            return (result.Predict(probe), Report(result).FinalLoss);
        }

        var first = await Train(3);
        var again = await Train(3);
        var other = await Train(4);

        Assert.Equal(first.Loss, again.Loss);
        Assert.Equal(first.Features.ToArray(), again.Features.ToArray());
        Assert.NotEqual(first.Features.ToArray(), other.Features.ToArray());
    }

    // ---- What the encoders learn. ----
    //
    // Learning on small data not shown: BYOL, SimSiam and DINO. In a PyTorch imitation of these methods (32x32 textures
    // below, six kinds, batch 64, 3000 steps) nearest neighbours recognised 0.24 and 0.35 (BYOL), 0.24 (SimSiam) and
    // 0.32 (DINO) of the pictures, against 0.26 and 0.28 with the untrained encoder. That is no proof that they learn, so
    // no test here claims it. iBOT and MAE were not measured. SelfSupervisedTrainingContractTests compares one training
    // step of BYOL, SimSiam and DINO with PyTorch.
    //
    // The stripes above cannot show it either: the untrained encoder already tells them apart without a mistake.

    /// <summary>
    /// Textures of up to six kinds (row <c>n</c> is of kind <c>n % kinds</c>): horizontal and vertical stripes, a
    /// checkerboard, rings, a grid and diagonal waves, each with its own two colours, scale, phase and noise.
    /// </summary>
    private static Tensor<float> Textures(int count, int kinds, int size, int seed)
    {
        var random = new Random(seed);
        var values = new float[count * 3 * size * size];
        for (int n = 0; n < count; n++)
        {
            double scale = 0.6 + 0.8 * random.NextDouble();
            double p = 6.28 * random.NextDouble(), q = 6.28 * random.NextDouble();
            double centreX = size * (0.25 + 0.5 * random.NextDouble()), centreY = size * (0.25 + 0.5 * random.NextDouble());
            var one = new[] { random.NextDouble(), random.NextDouble(), random.NextDouble() };
            var other = new[] { random.NextDouble(), random.NextDouble(), random.NextDouble() };
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                {
                    double down = Math.Sin(y * scale + p), across = Math.Sin(x * scale + q);
                    double wave = (n % kinds) switch
                    {
                        0 => down,
                        1 => across,
                        2 => Math.Sign(down * across),
                        3 => Math.Sin(Math.Sqrt((y - centreY) * (y - centreY) + (x - centreX) * (x - centreX)) * scale + p),
                        4 => Math.Max(down, across),
                        _ => Math.Sin((x + y) * scale * 0.7 + p) * Math.Sin((x - y) * scale * 0.7 + q),
                    };
                    double mix = 0.5 + 0.5 * wave;
                    for (int channel = 0; channel < 3; channel++)
                    {
                        double noise = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
                        double value = one[channel] * mix + other[channel] * (1 - mix) + 0.1 * noise;
                        values[((n * 3 + channel) * size + y) * size + x] = (float)Math.Min(1, Math.Max(0, value));
                    }
                }
        }

        return new Tensor<float>(values, new[] { count, 3, size, size });
    }

    /// <summary>Convolutions of stride two with batch normalization and ReLU, averaged over the picture: 64 numbers.</summary>
    private static NeuralNetwork<float> ConvolutionalEncoder(int size, int seed, params int[] widths)
    {
        var layers = new List<ILayer<float>>();
        foreach (int width in widths)
        {
            layers.Add(new ConvolutionalLayer<float>(width, 3, stride: 2, padding: 1));
            layers.Add(new BatchNormalizationLayer<float>());
            layers.Add(new ActivationLayer<float>((IActivationFunction<float>)new ReLUActivation<float>()));
        }

        layers.Add(new GlobalPoolingLayer<float>(PoolingType.Average));
        layers.Add(new FlattenLayer<float>());
        return Materialized(layers, size, widths[widths.Length - 1], seed);
    }

    private static NeuralNetwork<float> Materialized(List<ILayer<float>> layers, int size, int outputs, int seed)
    {
        var encoder = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: size, inputWidth: size,
            inputDepth: 3, outputSize: outputs, layers: layers) { RandomSeed = seed });
        _ = encoder.Predict(new Tensor<float>(new[] { 1, 3, size, size }));
        return encoder;
    }

    /// <summary>Trains <paramref name="method"/> through the builder; <paramref name="rate"/> is the rate of a step.</summary>
    private static Task<AiDotNet.Models.Results.AiModelResult<float, Tensor<float>, Tensor<float>>> Pretrain(
        ISelfSupervisedLearningMethod<float> method, Tensor<float> pictures, int epochs, int warmup, int batch, double rate, int seed) =>
        new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureSelfSupervisedLearning(ssl =>
            {
                ssl.Method = method;
                ssl.PretrainingEpochs = epochs;
                ssl.BatchSize = batch;
                ssl.WarmupEpochs = warmup;
                ssl.UseCosineDecay = true;
                ssl.OptimizerType = SelfSupervisedLearningOptimizerType.Adam;
                ssl.LearningRate = rate * 256 / batch;
                ssl.Seed = seed;
            })
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(
                pictures, new Tensor<float>(new[] { pictures.Shape[0], 1 })))
            .BuildAsync();

    /// <summary>Unit-length features of every picture, encoded in batches of 256.</summary>
    private static double[][] Features(Func<Tensor<float>, Tensor<float>> encode, Tensor<float> pictures)
    {
        int count = pictures.Shape[0], stride = pictures.Length / count;
        var values = pictures.ToArray();
        var rows = new List<double[]>();
        for (int start = 0; start < count; start += 256)
        {
            int size = Math.Min(256, count - start);
            var batch = new Tensor<float>(values.Skip(start * stride).Take(size * stride).ToArray(),
                new[] { size, pictures.Shape[1], pictures.Shape[2], pictures.Shape[3] });
            var encoded = encode(batch).ToArray();
            int width = encoded.Length / size;
            for (int i = 0; i < size; i++)
            {
                var row = encoded.Skip(i * width).Take(width).Select(v => (double)v).ToArray();
                double length = Math.Sqrt(row.Sum(v => v * v)) + 1e-12;
                rows.Add(row.Select(v => v / length).ToArray());
            }
        }

        return rows.ToArray();
    }

    /// <summary>The share of new pictures whose kind the five nearest known pictures (cosine) name.</summary>
    private static double Recognised(
        Func<Tensor<float>, Tensor<float>> encode, Tensor<float> known, Tensor<float> unseen, int kinds)
    {
        var library = Features(encode, known);
        var queries = Features(encode, unseen);
        int right = 0;
        for (int n = 0; n < queries.Length; n++)
        {
            var query = queries[n];
            var votes = library.Select((row, index) => (Kind: index % kinds, Likeness: row.Zip(query, (a, b) => a * b).Sum()))
                .OrderByDescending(entry => entry.Likeness).Take(5).GroupBy(entry => entry.Kind);
            int answer = votes.OrderByDescending(group => group.Count()).ThenBy(group => group.Key).First().Key;
            if (answer == n % kinds) right++;
        }

        return (double)right / queries.Length;
    }

    private static ISelfSupervisedLearningMethod<float> TextureMethod(
        string name, NeuralNetwork<float> encoder, Func<NeuralNetwork<float>> another, int queueSize)
    {
        INeuralNetwork<float> Copy(INeuralNetwork<float> source)
        {
            var copy = another();
            copy.SetParameters(source.GetParameters());
            return copy;
        }

        return name switch
        {
            "MoCo" => MoCo<float>.Create(encoder, Copy, 64, projectionDim: 32, queueSize: queueSize),
            "MoCoV2" => MoCoV2<float>.Create(encoder, Copy, 64, projectionDim: 32, hiddenDim: 128, queueSize: queueSize),
            "MoCoV3" => MoCoV3<float>.Create(encoder, Copy, 64, projectionDim: 32, hiddenDim: 128),
            "BarlowTwins" => BarlowTwins<float>.Create(encoder, 64, projectionDim: 32, hiddenDim: 128),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No texture test for this method."),
        };
    }

    // The limits of the two tests below come from a PyTorch imitation with the same pictures, views, encoder, heads,
    // rate and number of steps, but its own random numbers. They are about half of its smallest gain, and a gain of 0.10
    // is over twice the standard error of the difference (0.04 for 300 pictures).
    private const double LeastGain = 0.10;

    /// <summary>
    /// Nearest neighbours recognise unseen textures better with the trained encoder than with the untrained one of the
    /// same seed. Imitation, untrained to trained for seeds 0 and 1: MoCo 0.26 to 0.65 and 0.28 to 0.60, MoCo v2 0.26 to
    /// 0.45 and 0.28 to 0.56, MoCo v3 0.26 to 0.55 and 0.28 to 0.55, Barlow Twins 0.26 to 0.65 and 0.28 to 0.51.
    /// </summary>
    [Theory(Timeout = 3_600_000)]
    [Trait("Category", "HeavyTimeout")]
    [InlineData("MoCo", 0)]
    [InlineData("MoCo", 1)]
    [InlineData("MoCoV2", 0)]
    [InlineData("MoCoV2", 1)]
    [InlineData("MoCoV3", 0)]
    [InlineData("MoCoV3", 1)]
    [InlineData("BarlowTwins", 0)]
    [InlineData("BarlowTwins", 1)]
    public async Task ATrainedEncoder_RecognisesTexturesBetterThanTheUntrainedOne(string name, int seed)
    {
        const int Kinds = 6, Size = 32;
        var known = Textures(2048, Kinds, Size, seed + 100);
        var unseen = Textures(300, Kinds, Size, seed + 900);
        NeuralNetwork<float> Build() => ConvolutionalEncoder(Size, seed + 7, 16, 32, 64);
        var encoder = Build();
        double before = Recognised(encoder.Predict, known, unseen, Kinds);

        // 94 epochs of 32 steps: 3008 steps.
        var result = await Pretrain(TextureMethod(name, encoder, Build, queueSize: 256), known,
            epochs: 94, warmup: 9, batch: 64, rate: 0.002, seed);

        double after = Recognised(result.Predict, known, unseen, Kinds);
        Assert.True(after > before + LeastGain, $"{name}, seed {seed}: recognised {before} before and {after} after training.");
    }

    /// <summary>
    /// The fast form of the test above: MoCo, three kinds of 16x16 textures, about 1000 steps, the mean of two seeds.
    /// Imitation, eight seeds: six gained 0.25 or more, two 0.14 and 0.07, hence the mean of two.
    /// </summary>
    [Fact(Timeout = 900000)]
    public async Task MoCo_RecognisesSmallTexturesBetterThanTheUntrainedEncoder()
    {
        const int Kinds = 3, Size = 16;
        double before = 0, after = 0;
        for (int seed = 3; seed < 5; seed++)
        {
            int own = seed;
            var known = Textures(512, Kinds, Size, own + 100);
            var unseen = Textures(300, Kinds, Size, own + 900);
            NeuralNetwork<float> Build() => ConvolutionalEncoder(Size, own + 7, 16, 64);
            var encoder = Build();
            before += Recognised(encoder.Predict, known, unseen, Kinds) / 2;

            var result = await Pretrain(TextureMethod("MoCo", encoder, Build, queueSize: 256), known,
                epochs: 63, warmup: 6, batch: 32, rate: 0.003, own);
            after += Recognised(result.Predict, known, unseen, Kinds) / 2;
        }

        Assert.True(after > before + LeastGain, $"recognised {before} before and {after} after training.");
    }

    /// <summary>
    /// MoCo's loss is a choice between the picture's other view and the queue, so an encoder that has learned nothing
    /// scores ln(1 + queue), ln 17 here, once the queue is full. The first steps have fewer choices and score lower
    /// without having learned anything. Imitation, four seeds: 2.57 to 2.61 in the last quarter of 500 steps.
    /// </summary>
    [Fact(Timeout = 600000)]
    public async Task MoCoV2_FindsThePositiveAmongTheQueue_AfterEnoughSteps()
    {
        const int Queue = 16;
        NeuralNetwork<float> Build() => ConvolutionalEncoder(16, 7, 16, 64);
        var method = TextureMethod("MoCoV2", Build(), Build, Queue);

        var result = await Pretrain(method, Textures(256, 3, 16, seed: 100), epochs: 32, warmup: 3, batch: 16, rate: 0.003, seed: 3);

        var report = result.SelfSupervisedLearningPretrainingResult ?? throw new InvalidOperationException("The result has no pretraining report.");
        double late = report.EpochLosses.Skip(24).Average();
        Assert.True(late < Math.Log(1 + Queue), $"the loss is {late}; chance is {Math.Log(1 + Queue)}.");
    }

    /// <summary>
    /// Self-distillation collapses in two ways: the teacher gives every picture the same sharp answer, or the same flat
    /// one (DINO, arXiv 2104.14294, section 5.3). Against the first, the mean of the teacher's answers must stay near
    /// the largest entropy; against the second, a single answer must stay below it.
    /// </summary>
    /// <remarks>
    /// Shares of the largest entropy in a PyTorch imitation after 64 steps, five seeds. DINO: single answers 0.87 to
    /// 0.97, their mean 0.99 or more. iBOT: single answers 0.984 to 0.999, their mean 1.00; that is so close to flat
    /// that no limit on its single answers would tell learning from collapse, so only the first way is checked for it,
    /// and this test does not show that iBOT learns.
    /// </remarks>
    [Theory(Timeout = 600000)]
    [InlineData("DINO")]
    [InlineData("iBOT")]
    public async Task ATeacher_DoesNotGiveEveryPictureOneAnswer(string name)
    {
        const int Size = 16, Answers = 16, Epochs = 8;
        bool dino = name == "DINO";
        int width = dino ? 64 : 32;
        NeuralNetwork<float> Build() => dino
            ? ConvolutionalEncoder(Size, 7, 16, 64)
            : Materialized(new List<ILayer<float>>
            {
                new PatchEmbeddingLayer<float>(4, width),
                new PrependCLSTokenLayer<float>(width, seed: 7),
                new TransformerEncoderLayer<float>(2, 64, width),
            }, Size, width, seed: 7);
        var student = Build();
        var teacher = Build();
        teacher.SetParameters(student.GetParameters());
        int bottleneck = dino ? 32 : 256;
        var studentHead = UnnormalizedProjector<float>.Dino(width, 64, bottleneck, Answers, seed: 7);
        var teacherHead = UnnormalizedProjector<float>.Dino(width, 64, bottleneck, Answers, seed: 8);
        teacherHead.SetParameters(studentHead.GetParameters());
        var start = teacher.GetParameters().ToArray();
        var config = new SelfSupervisedLearningConfig<float> { Seed = 3 };
        ISelfSupervisedLearningMethod<float> method = dino
            ? new DINO<float>(student, new MomentumEncoder<float>(teacher, 0.996), studentHead, teacherHead, Answers, config)
            : new iBOT<float>(student, new MomentumEncoder<float>(teacher, 0.996), studentHead, teacherHead, Answers, config: config);
        var pictures = Textures(256, 3, Size, seed: 100);

        await Pretrain(method, pictures, Epochs, warmup: 1, batch: 32, rate: 0.003, seed: 3);

        Assert.NotEqual(start, teacher.GetParameters().ToArray());
        var encoded = teacher.Predict(pictures).ToArray();
        int stride = encoded.Length / 256; // iBOT: the class token comes first
        var tokens = new Tensor<float>(
            Enumerable.Range(0, 256).SelectMany(i => encoded.Skip(i * stride).Take(width)).ToArray(), new[] { 256, width });
        var scores = teacherHead.Project(tokens).ToArray();
        // The centre is the running mean of these scores. The class token's temperature: DINO's rises from 0.04 to 0.07
        // over 30 epochs, iBOT's stays 0.04.
        double temperature = dino ? 0.04 + 0.03 * (Epochs - 1) / 29 : 0.04;
        var centre = Enumerable.Range(0, Answers).Select(k => Enumerable.Range(0, 256).Average(i => (double)scores[i * Answers + k])).ToArray();
        var answers = Enumerable.Range(0, 256).Select(i =>
        {
            var powers = Enumerable.Range(0, Answers).Select(k => Math.Exp((scores[i * Answers + k] - centre[k]) / temperature)).ToArray();
            double total = powers.Sum();
            return powers.Select(v => v / total).ToArray();
        }).ToArray();
        double Entropy(double[] answer) => -answer.Sum(v => v * Math.Log(v + 1e-30)) / Math.Log(Answers);

        double single = answers.Average(Entropy);
        double mean = Entropy(Enumerable.Range(0, Answers).Select(k => answers.Average(answer => answer[k])).ToArray());
        Assert.True(mean > 0.95, $"{name}: the mean answer has {mean} of the largest entropy.");
        if (dino) Assert.True(single < 0.99, $"{name}: a single answer has {single} of the largest entropy.");
    }

    [Fact(Timeout = 120000)]
    public async Task AStreamingLoader_TrainsTheEncoder_InTheBatchesOfTheRun()
    {
        var pictures = Pictures(20, seed: 1);
        var loader = StreamOf(pictures, batchSize: 5);

        var result = await EncoderBuild(Method("SimSiam"), epochs: 2).ConfigureDataLoader(loader).BuildAsync();

        Assert.Equal(2 * 2, Report(result).StepsRun); // 20 pictures in batches of 8; the last 4 do not fill one
        Assert.Equal(5, loader.BatchSize);
        Assert.Equal(4, result.Predict(Pictures(4, seed: 2)).Shape[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task OnAStreamingLoader_AMethodRunsBeforeTheSupervisedFit()
    {
        var network = PictureEncoder();
        var result = await EncoderBuild(SimSiam<double>.Create(network, EncoderOutputs, 8, 32, 16), epochs: 2)
            .ConfigureModel(network)
            .ConfigureDataLoader(StreamOf(Pictures(16, seed: 1), batchSize: 4))
            .BuildAsync();

        Assert.Equal(2 * 2, Report(result).StepsRun);
        Assert.NotNull(result.Predict(Pictures(2, seed: 2)));
    }

    private static StreamingDataLoader<double, Tensor<double>, Tensor<double>> StreamOf(Tensor<double> pictures, int batchSize)
    {
        int stride = pictures.Length / pictures.Shape[0];
        var values = pictures.ToArray();
        return new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(pictures.Shape[0], (i, _) => Task.FromResult((
            new Tensor<double>(values.Skip(i * stride).Take(stride).ToArray(), new[] { PictureChannels, PictureSize, PictureSize }),
            new Tensor<double>(new[] { EncoderOutputs }))), batchSize);
    }

    private sealed class Watcher : ITrainingCallback<double>
    {
        private readonly Func<int, bool> _onEpoch;
        public Watcher(Func<int, bool>? onEpoch = null) => _onEpoch = onEpoch ?? (_ => true);
        public List<double> Losses { get; } = new();
        public int Begun { get; private set; }
        public int Ended { get; private set; }
        public int PlannedEpochs { get; private set; }
        public void OnTrainBegin(TrainingProgress<double> progress) => Begun++;
        public bool OnEpochEnd(TrainingProgress<double> progress)
        {
            PlannedEpochs = progress.TotalEpochs;
            if (progress.NoLossReason is null) Losses.Add(progress.Loss);
            return _onEpoch(progress.Epoch);
        }
        public void OnTrainEnd(TrainingProgress<double> progress) => Ended++;
    }

    [Fact(Timeout = 120000)]
    public async Task CallbacksGetEveryEpochWithItsLoss()
    {
        var watcher = new Watcher();
        var result = await EncoderBuild(Method("SimSiam"), epochs: 3).ConfigureTrainingCallback(watcher)
            .ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync();

        Assert.Equal(1, watcher.Begun);
        Assert.Equal(1, watcher.Ended);
        Assert.Equal(3, watcher.PlannedEpochs);
        Assert.Equal(Report(result).EpochLosses, watcher.Losses);
        Assert.False(result.EarlyStopTriggered);
    }

    [Fact(Timeout = 120000)]
    public async Task ACancelledRun_StopsAtTheNextStep_AndReturnsTheEncoderSoFar()
    {
        using var source = new CancellationTokenSource();
        var pictures = Pictures(32, seed: 1);
        var watcher = new Watcher(epoch =>
        {
            if (epoch == 1) source.Cancel();
            return true;
        });

        var result = await EncoderBuild(Method("BYOL"), epochs: 100000).ConfigureTrainingCallback(watcher)
            .ConfigureDataLoader(InMemory(pictures)).BuildAsync(source.Token);

        Assert.Equal(2 * 4, Report(result).StepsRun);
        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("cancellation requested", result.StopReason);
        Assert.Equal(4, result.Predict(Pictures(4, seed: 2)).Shape[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task ARunCancelledWithinAnEpoch_EndsWithinSeconds()
    {
        using var source = new CancellationTokenSource();
        var clock = new System.Diagnostics.Stopwatch();
        source.Token.Register(clock.Start);
        // The first epoch is over when the clock starts, so there is a model to return.
        var watcher = new Watcher(epoch =>
        {
            if (epoch == 0) source.CancelAfter(TimeSpan.FromMilliseconds(50));
            return true;
        });

        var result = await EncoderBuild(Method("SimSiam"), epochs: 100000).ConfigureTrainingCallback(watcher)
            .ConfigureDataLoader(InMemory(Pictures(256, seed: 1))).BuildAsync(source.Token);

        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("cancellation requested", result.StopReason);
        // One small step and the closing of the build; the margin is for a busy test machine.
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10), $"the build ended {clock.Elapsed} after it was cancelled");
    }

    [Fact(Timeout = 120000)]
    public async Task ARunCancelledBeforeItStarts_Throws()
    {
        using var source = new CancellationTokenSource();
        source.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => EncoderBuild(Method("SimSiam"), epochs: 2)
            .ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync(source.Token));
    }

    [Fact(Timeout = 120000)]
    public async Task ATimeBudget_EndsTheRun()
    {
        var result = await EncoderBuild(Method("SimSiam"), epochs: 100000)
            .ConfigureStoppingCriterion(new TimeBudgetCriterion<double>(TimeSpan.FromMilliseconds(1)))
            .ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync();

        Assert.Equal(1, Report(result).EpochsRun);
        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("Time Budget", result.StopReason);
    }

    [Fact(Timeout = 120000)]
    public async Task AnOptionThatNeedsLabels_IsRefusedByName()
    {
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => EncoderBuild(Method("SimSiam"), epochs: 1)
            .ConfigureContinualLearning().ConfigureDataLoader(InMemory(Pictures(16, seed: 1))).BuildAsync());
        Assert.Contains("ConfigureContinualLearning", refused.Message);
    }
}
