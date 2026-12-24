using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Segmentation.Interactive;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.Enums;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Models whose training step makes choices on the host from the step's own values (target assignment, query matching,
/// hard-pixel selection, sampled prompts, path signatures) train on a compiled plan that makes them again on every step.
/// Each model trains on three different batches, compiled and eager, from the same weights: a plan that replayed the first
/// batch's choices would give the later batches another loss and another update, and a silent eager fallback fails the
/// fused-step count. Each whole-batch compiled step uses the corresponding eager starting weights, so each step is compared on its
/// own: from weights that differ by 1e-10, two eager YOLO26-Seg runs are already 0.7% of an update apart after one step.
/// Models with dropout get a seed, without which two eager runs differ too.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class HostDependentCompiledTrainingTests
{
    [Fact]
    public void ClassIndexMap_RequiresOneMaskPerImage()
    {
        var target = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 4, 5 });
        Assert.Equal(new[] { 1, 4, 5 }, OpenVocabOps.ClassIndexMap(target, 1, 3).Shape.ToArray());
        Assert.Throws<ArgumentException>(() => OpenVocabOps.ClassIndexMap(target, 2, 3));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OpenVocabularyLoss_RequiresOneTargetPerImage(bool outputsScores)
    {
        var loss = new OpenVocabularyPaperLoss<double>(2, null, outputsScores);
        var batch = new Tensor<double>(new[] { 2, 2, 3, 3 });
        var labels = new Tensor<double>(new[] { 3, 3 });
        Assert.Throws<ArgumentException>("target", () => loss.ComputeTapeLoss(batch, labels));
        Assert.Throws<ArgumentException>("target", () => OpenVocabOps.ClassIndexMap(labels, 2, 2));
        var single = new Tensor<double>(new[] { 1, 2, 3, 3 });
        double singleLoss = loss.ComputeTapeLoss(single, labels).ToArray().Single();
        double batchLoss = loss.ComputeTapeLoss(batch, new Tensor<double>(new[] { 2, 3, 3 })).ToArray().Single();
        Assert.False(double.IsNaN(singleLoss) || double.IsInfinity(singleLoss));
        Assert.Equal(singleLoss, batchLoss, 10);
    }

    private const int Steps = 3;

    // The largest difference of any update, relative to the step's largest update.
    private const double UpdateTolerance = 1e-5;
    private const double LossTolerance = 1e-9;

    private sealed record Run(double[] Losses, double[][] Parameters, long FusedSteps, string Miss,
        long CompiledMicroBatches, string? AccumulationMiss);

    private sealed record Case(Func<NeuralNetworkBase<double>> Build, Action<NeuralNetworkBase<double>, int> Train);

    private static NeuralNetworkArchitecture<double> Architecture(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    // The centres and radii of a step's objects: their number and places differ between steps.
    private static readonly (double X, double Y, double Radius)[][] Objects =
    {
        new[] { (0.35, 0.4, 0.22), (0.75, 0.7, 0.18) },
        new[] { (0.6, 0.35, 0.27) },
        new[] { (0.3, 0.7, 0.2), (0.7, 0.3, 0.24) },
    };

    private static bool Inside((double X, double Y, double Radius) o, int x, int y, int size)
    {
        double dx = (x + 0.5) / size - o.X, dy = (y + 0.5) / size - o.Y;
        return dx * dx + dy * dy <= o.Radius * o.Radius;
    }

    private static Tensor<double> Image(int step, int size, double scale = 1.0)
    {
        var values = new double[3 * size * size];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    values[(c * size + y) * size + x] = scale * (0.4 + 0.15 * Math.Sin(0.31 * x * (c + 1) + 0.17 * y + step)
                        + (Objects[step].Any(o => Inside(o, x, y, size)) ? 0.25 + 0.05 * c : 0.0));
        return new Tensor<double>(values, new[] { 1, 3, size, size });
    }

    // Object k of a step is class k + 1 + step (modulo the class count) on background class 0.
    private static Tensor<double> Labels(int step, int size, int classes)
    {
        var values = new double[size * size];
        for (int k = 0; k < Objects[step].Length; k++)
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    if (Inside(Objects[step][k], x, y, size)) values[y * size + x] = 1 + (k + step) % (classes - 1);
        return new Tensor<double>(values, new[] { 1, size, size });
    }

    private static Tensor<double> OneHot(int step, int size, int classes)
    {
        var labels = Labels(step, size, classes).ToArray();
        var values = new double[classes * size * size];
        for (int p = 0; p < labels.Length; p++) values[(int)labels[p] * size * size + p] = 1.0;
        return new Tensor<double>(values, new[] { 1, classes, size, size });
    }

    private static Tensor<double> Mask(int step, int size)
        => new(Labels(step, size, 4).ToArray().Select(v => v > 0 ? 1.0 : 0.0).ToArray(), new[] { size * size });

    private static IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<double>>> Instances(int step, int size, int classes)
        => new[]
        {
            Objects[step].Select((o, k) =>
            {
                var mask = new double[size * size];
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                        if (Inside(o, x, y, size)) mask[y * size + x] = 1.0;
                return new InstanceSegmentationTrainingTarget<double>(
                    new DetectionTrainingTarget<double>((k + step) % classes, o.X, o.Y, 2 * o.Radius, 2 * o.Radius),
                    new Tensor<double>(mask, new[] { size, size }));
            }).ToArray(),
        };

    private static Tensor<double> Prices(int step, int steps, int assets)
    {
        var values = new double[steps * assets];
        for (int t = 0; t < steps; t++)
            for (int a = 0; a < assets; a++)
                values[t * assets + a] = 100 + 5 * a + 3 * Math.Sin(0.4 * t * (1 + 0.3 * a) + step) + 0.2 * (a - step) * t;
        return new Tensor<double>(values, new[] { steps, assets });
    }

    private static Case Segmenter(Func<NeuralNetworkBase<double>> build, int size, int classes, bool oneHot = false)
        => new(build, (m, step) => m.Train(Image(step, size), oneHot ? OneHot(step, size, classes) : Labels(step, size, classes)));

    private static Case Promptable(Func<NeuralNetworkBase<double>> build)
        => new(build, (m, step) => m.Train(Image(step, 32, 255.0), Mask(step, 32)));

    private static Case Yolo<TModel>(Func<NeuralNetworkArchitecture<double>, TModel> build, int classes,
        Action<TModel, Tensor<double>, IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<double>>>> train)
        where TModel : NeuralNetworkBase<double>
        => new(() => build(Architecture(64, classes)),
            (m, step) => train(Assert.IsType<TModel>(m), Image(step, 64), Instances(step, 64, classes)));

    private static DeterministicTextEncoder<double> Text() => new(8);

    // Compare the gradient of the objective directly. Plain SGD also compiles in double on
    // the published Tensors runtime, which only provides a float kernel for momentum SGD.
    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> FixedSgd(double rate)
        => new(null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = rate,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    private static Case Of(string model) => model switch
    {
        "PIDNet" => Segmenter(() => new PIDNet<double>(Architecture(64, 4), optimizer: FixedSgd(0.001), options: new PIDNetOptions { NumClasses = 4 }), 64, 4),
        "SAN" => Segmenter(() => new SAN<double>(Architecture(32, 4), Text(), options: OpenVocabularyTinyOptions.San(4)), 32, 4),
        "CATSeg" => Segmenter(() => new CATSeg<double>(Architecture(32, 4), Text(), options: OpenVocabularyTinyOptions.CatSeg(4)), 32, 4),
        "SED" => Segmenter(() => new SED<double>(Architecture(32, 4), Text(), options: OpenVocabularyTinyOptions.Sed(4)), 32, 4),
        "MaskAdapter" => Segmenter(() => new MaskAdapter<double>(Architecture(32, 4), Text(), options: OpenVocabularyTinyOptions.MaskAdapter(4)), 32, 4),
        "SEEM" => Segmenter(() => new SEEM<double>(Architecture(64, 3), options: new SEEMOptions
        {
            NumClasses = 3, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
        }), 64, 3, oneHot: true),
        "BiomedParse" => Segmenter(() => new BiomedParse<double>(Architecture(64, 3), options: new BiomedParseOptions
        {
            DropRate = 0, Seed = 42, NumClasses = 3, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
        }), 64, 3, oneHot: true),
        "OpenVocabSAM" => Segmenter(() => new OpenVocabSAM<double>(Architecture(64, 3), Text(), options: new OpenVocabSAMOptions
        {
            NumClasses = 3, ChannelDimensions = new[] { 16, 32, 64, 128 }, StageDepths = new[] { 1, 1, 1, 1 },
            NeckEmbeddingDimension = 32, DecoderDimension = 16,
        }), 64, 3, oneHot: true),
        "SAM" => Promptable(() => new SAM<double>(Architecture(32, 1), options: new SAMOptions
        {
            NumClasses = 1, EncoderDim = 32, EncoderDepth = 1, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 0 },
        })),
        "EdgeSAM" => Promptable(() => new EdgeSAM<double>(Architecture(32, 1))),
        "EfficientSAM" => Promptable(() => new EfficientSAM<double>(Architecture(32, 1), options: new EfficientSAMOptions { EncoderDepth = 2 })),
        "MobileSAM" => Promptable(() => new MobileSAM<double>(Architecture(32, 1))),
        "SlimSAM" => Promptable(() => new SlimSAM<double>(Architecture(32, 1), options: new SlimSAMOptions
        {
            EncoderDepth = 2, GlobalAttentionBlocks = new[] { 1 },
        })),
        "MedSAM" => Promptable(() => new MedSAM<double>(Architecture(32, 1), options: new MedSAMOptions
        {
            EncoderDim = 32, EncoderDepth = 1, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 0 }, BoxShift = 4,
        })),
        "FastSAM" => Yolo(a => new FastSAM<double>(a, options: new FastSAMOptions { ModelSize = FastSAMModelSize.S }), 1, (m, x, t) => m.TrainInstances(x, t)),
        "YOLOv8Seg" => Yolo(a => new YOLOv8Seg<double>(a, optimizer: FixedSgd(1e-5), options: new YOLOv8SegOptions { Seed = 42, NumClasses = 4 }), 4, (m, x, t) => m.TrainInstances(x, t)),
        "YOLOv9Seg" => Yolo(a => new YOLOv9Seg<double>(a, optimizer: FixedSgd(1e-5), options: new YOLOv9SegOptions { Seed = 42, NumClasses = 4 }), 4, (m, x, t) => m.TrainInstances(x, t)),
        "YOLO11Seg" => Yolo(a => new YOLO11Seg<double>(a, optimizer: FixedSgd(1e-5), options: new YOLO11SegOptions { Seed = 42, NumClasses = 4 }), 4, (m, x, t) => m.TrainInstances(x, t)),
        "YOLOv12Seg" => Yolo(a => new YOLOv12Seg<double>(a, optimizer: FixedSgd(1e-5), options: new YOLOv12SegOptions { Seed = 42, NumClasses = 4 }), 4, (m, x, t) => m.TrainInstances(x, t)),
        // An epoch per step moves the one-to-many weight on every step too.
        "YOLO26Seg" => Yolo(a => new YOLO26Seg<double>(a, optimizer: FixedSgd(1e-5), options: new YOLO26SegOptions { Seed = 42, NumClasses = 4, TrainingEpochs = 3, StepsPerEpoch = 1 }), 4, (m, x, t) => m.TrainInstances(x, t)),
        "SignatureInformedTransformer" => new Case(
            () => new SignatureInformedTransformer<double>(new SignatureInformedTransformerOptions<double> { NumAssets = 4, LookbackWindow = 12, DropoutRate = 0, Seed = 42 }),
            (m, step) => m.Train(Prices(step, 12, 4), new Tensor<double>(Enumerable.Range(0, 4).Select(a => Math.Cos(a + 2.0 * step)).ToArray(), new[] { 4 }))),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No training case."),
    };

    // With stepStarts, step k + 1 starts from stepStarts[k] instead of this run's own weights after step k.
    private static Run Train(Case model, bool compile, ref double[]? initial, double[][]? stepStarts = null)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            using var network = model.Build();
            if (network is SignatureInformedTransformer<double>)
            {
                // Resolve the attention stack's input shape before snapshotting either set of weights.
                network.Predict(Prices(0, 12, 4));
                network.SetBaseTrainOptimizer(FixedSgd(0.001));
            }
            if (initial is null) initial = network.GetParameters().ToArray();
            else
            {
                network.SetParameters(new Vector<double>((double[])initial.Clone()));
                Assert.Equal(initial, network.GetParameters().ToArray());
            }
            var losses = new double[Steps];
            var parameters = new double[Steps][];
            for (int step = 0; step < Steps; step++)
            {
                if (step > 0 && stepStarts is not null) network.SetParameters(new Vector<double>(stepStarts[step - 1]));
                network.SetTrainingMode(true);
                model.Train(network, step);
                losses[step] = network.GetLastLoss();
                parameters[step] = network.GetParameters().ToArray();
            }

            bool custom = network.CustomFusedStepCount + network.CustomEagerStepCount + network.CustomOutsidePlanStepCount > 0;
            return new Run(losses, parameters, custom ? network.CustomFusedStepCount : CompiledTapeTrainingStep<double>.GetFusedStepCount(),
                network.LastObjectiveMissReason ?? CompiledTapeTrainingStep<double>.GetLastFallbackException()?.ToString() ?? "none recorded",
                network.CompiledAccumulationMicroBatches, network.LastCompiledAccumulationMiss);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Theory(Timeout = 600000)]
    [InlineData("PIDNet")]
    [InlineData("SAN")]
    [InlineData("CATSeg")]
    [InlineData("SED")]
    [InlineData("MaskAdapter")]
    [InlineData("SEEM")]
    [InlineData("BiomedParse")]
    [InlineData("OpenVocabSAM")]
    [InlineData("SAM")]
    [InlineData("EdgeSAM")]
    [InlineData("EfficientSAM")]
    [InlineData("MobileSAM")]
    [InlineData("SlimSAM")]
    [InlineData("MedSAM")]
    [InlineData("FastSAM")]
    [InlineData("YOLOv8Seg")]
    [InlineData("YOLOv9Seg")]
    [InlineData("YOLO11Seg")]
    [InlineData("YOLOv12Seg")]
    [InlineData("YOLO26Seg")]
    [InlineData("SignatureInformedTransformer")]
    public async Task CompiledTraining_MatchesEagerOnEveryBatch(string model)
    {
        await Task.Yield();
        double[]? initial = null;
        var eager = Train(Of(model), compile: false, ref initial);
        var compiled = Train(Of(model), compile: true, ref initial, eager.Parameters);
        double[] start = initial ?? throw new InvalidOperationException("The eager run recorded no weights.");

        Assert.Equal(0, eager.FusedSteps);
        // PIDNet and YOLOv9-Seg train with momentum, which AiDotNet.Tensors 0.156.0 compiles for float only (double comes
        // with 0.157.0). Until then their step must run uncompiled, for exactly that reason, with the same result below.
        // Once the kernel exists the reason is gone and this asks for three compiled steps again.
        bool noDoubleMomentum = (model is "PIDNet" or "YOLOv9Seg") && compiled.FusedSteps == 0
            && compiled.Miss.Contains("Optimizer type SGDMomentum is not yet supported");
        Assert.True(noDoubleMomentum || compiled.FusedSteps == Steps,
            $"{model} ran {compiled.FusedSteps} of {Steps} steps on a compiled plan; last miss: {compiled.Miss}");
        RequireSameTraining(model, start, eager.Losses, eager.Parameters, compiled.Losses, compiled.Parameters, sameStart: true);
    }

    /// <summary>
    /// Accumulated micro-batches score the model's output with its loss function rather than through its own step.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData("CATSeg")]
    [InlineData("MaskAdapter")]
    public async Task CompiledAccumulation_MatchesEagerOnEveryBatch(string model)
    {
        await Task.Yield();
        var ordinary = Of(model);
        var accumulated = ordinary with
        {
            // Make the parameter delta proportional to the accumulated gradient. AdamW's
            // normalization magnifies roundoff near zero and is covered by the ordinary steps.
            Build = () =>
            {
                var network = ordinary.Build();
                network.SetBaseTrainOptimizer(FixedSgd(0.01));
                return network;
            },
            Train = (m, step) => m.TrainWithTapeAccumulated(new[]
            {
                (Image(step, 32), Labels(step, 32, 4)), (Image((step + 1) % Steps, 32), Labels((step + 1) % Steps, 32, 4)),
            }),
        };
        double[]? initial = null;
        var eager = Train(accumulated, compile: false, ref initial);
        var compiled = Train(accumulated, compile: true, ref initial);
        double[] start = initial ?? throw new InvalidOperationException("The eager run recorded no weights.");
        Assert.Equal(0L, eager.CompiledMicroBatches);
        Assert.True(compiled.CompiledMicroBatches == 2 * Steps,
            $"{model} compiled {compiled.CompiledMicroBatches} of {2 * Steps} micro-batches. Last miss: {compiled.AccumulationMiss}");
        RequireSameTraining(model, start, eager.Losses, eager.Parameters, compiled.Losses, compiled.Parameters);
    }

    private static void RequireSameTraining(string model, double[] start, IReadOnlyList<double> eagerLosses,
        IReadOnlyList<double[]> eagerParameters, IReadOnlyList<double> compiledLosses, IReadOnlyList<double[]> compiledParameters, bool sameStart = false)
    {
        for (int step = 0; step < Steps; step++)
        {
            Assert.False(double.IsNaN(eagerLosses[step]) || double.IsInfinity(eagerLosses[step]), $"{model} step {step}: the loss is not finite.");
            double lossScale = Math.Max(1.0, Math.Abs(eagerLosses[step]));
            // The weights of the steps before agree only to UpdateTolerance of an update, which a loss may magnify.
            double tolerance = (sameStart || step == 0) ? LossTolerance : UpdateTolerance;
            Assert.True(Math.Abs(compiledLosses[step] - eagerLosses[step]) <= tolerance * lossScale,
                $"{model} step {step}: compiled loss {compiledLosses[step]:R}, eager {eagerLosses[step]:R}");

            double[] eagerFrom = step == 0 ? start : eagerParameters[step - 1];
            double[] compiledFrom = sameStart ? eagerFrom : (step == 0 ? start : compiledParameters[step - 1]);
            double[] eagerTo = eagerParameters[step], compiledTo = compiledParameters[step];
            Assert.Equal(start.Length, eagerTo.Length);
            Assert.Equal(eagerTo.Length, compiledTo.Length);
            double scale = 0, worst = 0;
            int index = 0;
            for (int i = 0; i < eagerTo.Length; i++)
            {
                double update = eagerTo[i] - eagerFrom[i];
                scale = Math.Max(scale, Math.Abs(update));
                double difference = Math.Abs(compiledTo[i] - compiledFrom[i] - update);
                if (difference > worst) index = i;
                worst = Math.Max(worst, difference);
            }
            Assert.True(scale > 0, $"{model} step {step} did not move the parameters.");
            Assert.True(worst <= UpdateTolerance * scale,
                $"{model} step {step}, parameter {index}: the compiled update differs from the eager one by {worst:G6} (update scale {scale:G6}).");
        }
    }

    [Fact]
    public void PackedHostNumbers_KeepTheirValueInANarrowType()
    {
        // A double needs three floats; the counts and coordinates of a target need fewer.
        double[] values = { 0.0, 1.0, 1023.6180339887, 1.0 / 3.0, -57.29577951308232, 8191.0 };
        var single = CompiledStepHostObjective<float>.Unpack(CompiledStepHostObjective<float>.Pack(values));
        for (int i = 0; i < values.Length; i++) Assert.Equal(values[i], single[i], 14 - (int)Math.Ceiling(Math.Log10(Math.Max(1.0, Math.Abs(values[i])))));
        Assert.Equal(values, CompiledStepHostObjective<double>.Unpack(CompiledStepHostObjective<double>.Pack(values)));
    }

    [Fact]
    public void YoloTargets_KeepObjectNumbersANarrowTypeCannotHold()
    {
        // Half has no value for 2049.
        const int objectCount = 2051;
        var masks = new[] { new[] { 2049, 0, objectCount, 1 } };
        var targets = new YoloSegmentationTargets(8, 8, 2, 2, new[] { new int[objectCount] }, new[] { new double[4 * objectCount] }, masks);
        var (objects, maps) = targets.ToTensors<Half>();
        Assert.Equal(masks[0], YoloSegmentationTargets.FromTensors(objects, maps).Masks[0]);
    }

    [Fact]
    public void YoloTargets_SurviveTheirTensorForm()
    {
        int size = 64;
        var masks = new[] { Enumerable.Range(0, 256).Select(i => i % 3).ToArray(), new int[256], Enumerable.Range(0, 256).Select(i => i % 2).ToArray() };
        var targets = new YoloSegmentationTargets(size, size, 16, 16,
            new[] { new[] { 3, 1 }, Array.Empty<int>(), new[] { 2 } },
            new[] { new[] { 1.1, 2.2, 30.3, 40.4, 5.5, 6.6, 27.7, 28.8 }, Array.Empty<double>(), new[] { 0.1, 0.2, 63.9, 61.7 } }, masks);
        var (objects, maps) = targets.ToTensors<double>();
        var restored = YoloSegmentationTargets.FromTensors(objects, maps);
        Assert.Equal(targets.ImageHeight, restored.ImageHeight);
        for (int b = 0; b < 3; b++)
        {
            Assert.Equal(targets.Classes[b], restored.Classes[b]);
            Assert.Equal(targets.Boxes[b], restored.Boxes[b]);
            Assert.Equal(targets.Masks[b], restored.Masks[b]);
        }
        // Two sizes and three counts, then four (three rounded up) entries of a class and a box.
        Assert.Equal(new[] { 4, 5 + 4 * 5 }, objects.Shape.ToArray());
    }
}
