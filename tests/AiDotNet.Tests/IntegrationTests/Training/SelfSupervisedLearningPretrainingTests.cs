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

    /// <summary>Mean distance between pictures of one kind, over that between pictures of different kinds.</summary>
    private static double Spread(Tensor<double> features)
    {
        int rows = features.Shape[0], width = features.Length / rows;
        var values = features.ToArray();
        var same = new List<double>();
        var different = new List<double>();
        for (int a = 0; a < rows; a++)
            for (int b = a + 1; b < rows; b++)
            {
                double sum = 0;
                for (int k = 0; k < width; k++) sum += Math.Pow(values[a * width + k] - values[b * width + k], 2);
                ((a - b) % 2 == 0 ? same : different).Add(Math.Sqrt(sum));
            }

        return same.Average() / different.Average();
    }

    [Theory(Timeout = 300000)]
    [InlineData("BYOL")]
    [InlineData("BarlowTwins")]
    [InlineData("MoCoV3")]
    public async Task PicturesOfOneKind_EndUpCloserTogetherThanWithAnUntrainedEncoder(string name)
    {
        var unseen = Pictures(24, seed: 9);
        double before = Spread(Encoder(name).Predict(unseen));

        var result = await EncoderBuild(Method(name), epochs: 40).ConfigureDataLoader(InMemory(Pictures(64, seed: 1))).BuildAsync();

        double after = Spread(result.Predict(unseen));
        Assert.True(after < before, $"{name}: same kind over other kind went from {before} to {after}.");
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
