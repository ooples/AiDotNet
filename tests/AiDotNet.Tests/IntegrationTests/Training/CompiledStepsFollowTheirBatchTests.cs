using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Audio.Enhancement;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Audio.Speaker;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A compiled training step replays a recorded graph, so everything a loss reads from the batch has to be read again on
/// every replay. A label, mask or index the recording copied to the host stays the first batch's for the whole run:
/// nothing fails, and the model trains on the wrong targets. Every loss of the library therefore trains here on three
/// different batches, compiled and uncompiled, and must end with the same weights. The losses are found by reflection, so
/// a new one is covered without being named.
/// </summary>
public sealed class CompiledStepsFollowTheirBatchTests
{
    private const int Rows = 6, Features = 5, Outputs = 4, Batches = 3;

    /// <summary>How a batch's targets are laid out for an output of [rows, outputs].</summary>
    public enum Layout { Values, Distribution, OneHot, Signs, ClassIndex, ClassIndexSomeIgnored, Boxes }

    public static IEnumerable<object[]> Losses()
        => LossTypes().Select(type => new object[] { type.FullName ?? type.Name });

    private static IEnumerable<Type> LossTypes()
        => typeof(LossFunctionBase<>).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false, IsNested: false, IsGenericTypeDefinition: true }
                && type.GetGenericArguments().Length == 1 && DerivesFromLossBase(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal);

    private static bool DerivesFromLossBase(Type type)
    {
        for (var b = type.BaseType; b is not null; b = b.BaseType)
            if (b.IsGenericType && b.GetGenericTypeDefinition() == typeof(LossFunctionBase<>)) return true;
        return false;
    }

    /// <summary>What one loss trains on when none of the layouts fits it: images, spectra, sequences or a network.</summary>
    private sealed record Setup(string Name, Func<LossFunctionBase<double>> Loss, int Width, int[] OutputShape,
        Func<int, Tensor<double>> Target, int Samples = Rows);

    private static readonly int[] Image = { 2, 2, 2 };   // [classes, height, width]

    private static Tensor<double> LabelMap(int batch, bool ignoreSome)
        => Fill(new[] { Rows, 2, 2 }, i => ignoreSome && (i + batch) % 5 == 0 ? 255 : (i * i + batch * (i + 1)) % 2);

    private static Setup Segmentation(string name, Func<LossFunctionBase<double>> loss, bool ignoreSome = false)
        => new(name, loss, 8, Image, batch => LabelMap(batch, ignoreSome));

    private static double Wave(int i, int batch) => 0.6 * Math.Sin(1.9 * i + 1.3 * batch + 0.4);

    // A four-point real FFT gives three bins. Each example has real and imaginary parts and five frames.
    private static Setup[] Spectrum(Func<LossFunctionBase<double>> loss)
        => new[] { new Setup("spectrum", loss, 30, new[] { 2, 3, 5 }, batch => Fill(new[] { Rows, 2, 3, 5 }, i => Wave(i, batch))) };

    private static Setup[] Notes(Func<LossFunctionBase<double>> loss)
        => new[] { new Setup("notes", loss, Outputs, Array.Empty<int>(), batch => Target(Layout.OneHot, batch)) };

    private static readonly Dictionary<string, Setup[]> OwnSetups = new(StringComparer.Ordinal)
    {
        ["CMGANLoss`1"] = Spectrum(() => new CMGANLoss<double>(4, 2, 0.3)),
        ["MPSENetLoss`1"] = Spectrum(() => new MPSENetLoss<double>(4, 2, 0.3)),
        ["FRCRNLoss`1"] = Spectrum(() => new FRCRNLoss<double>(4, 2)),
        ["SpikingFullSubNetLoss`1"] = Spectrum(() => new SpikingFullSubNetLoss<double>(4, 2)),
        ["SourceRatioLoss`1"] = Spectrum(() => new SourceRatioLoss<double>(4, 2, 2)),
        ["BandRoFormerLoss`1"] = Spectrum(() => new BandRoFormerLoss<double>(4, 2, new[] { 4 }, 2)),
        ["BandSplitRNNEnhancerLoss`1"] = Spectrum(() => new BandSplitRNNEnhancerLoss<double>(4, 2, 4, 200)),
        ["BasicPitchLoss`1"] = Notes(() => new BasicPitchLoss<double>(1, 2)),
        ["OnsetsAndFramesLoss`1"] = Notes(() => new OnsetsAndFramesLoss<double>(2)),
        ["PowersetDiarizationLoss`1"] = new[]
        {
            new Setup("speaker sets", () => new PowersetDiarizationLoss<double>(new SpeakerPowerset(2)),
                Outputs, Array.Empty<int>(), batch => Target(Layout.OneHot, batch)),
        },
        ["APNet2GeneratorLoss`1"] = new[]
        {
            // [frames, 3 * bins]: log amplitude, real and imaginary part of the 5 bins of an 8-point transform.
            new Setup("spectrum", () => new APNet2GeneratorLoss<double>(fftSize: 8, hopSize: 2, sampleRate: 8000, melChannels: 3),
                15, Array.Empty<int>(), batch => Fill(new[] { Rows, 15 }, i => Wave(i, batch))),
        },
        ["AdversarialLoss`1"] = new[]
        {
            new Setup("logits", () => new AdversarialLoss<double>(Discriminator()), Outputs, Array.Empty<int>(),
                batch => Target(Layout.Values, batch)),
        },
        ["CTCLoss`1"] = new[]
        {
            // Two sequences of three steps; the targets are [batch, length, labels..., length, labels...].
            new Setup("sequences", () => new CTCLoss<double>(Outputs), Outputs, Array.Empty<int>(), batch =>
            {
                double[] encoded = { 2, 2, 1 + batch, 1 + (batch + 1) % 3, 1, 1 + (batch + 2) % 3 };
                return Fill(new[] { encoded.Length }, i => encoded[i]);
            }),
        },
        ["DistillationLossAdapter`1"] = new[]
        {
            new Setup("teacher outputs", () => new DistillationLossAdapter<double>(new DistillationLoss<double>()), Outputs,
                Array.Empty<int>(), batch => Target(Layout.Values, batch)),
        },
        ["FactorVAEObjective`1"] = new[]
        {
            new Setup("values", () => new FactorVAEObjective<double>(new MeanSquaredErrorLoss<double>(),
                () => Fill(new[] { 1 }, _ => 0.3), klWeight: 0.5), Outputs, Array.Empty<int>(),
                batch => Target(Layout.Values, batch)),
        },
        ["FlowLoss`1"] = new[]
        {
            new Setup("frames", () => new FlowLoss<double>(FlowEstimator()), 3 * 16 * 16, new[] { 3, 16, 16 },
                batch => Fill(new[] { 2, 3, 16, 16 }, i => 0.5 + Wave(i, batch)), Samples: 2),
        },
        ["IgnoreIndexCrossEntropyLoss`1"] = new[]
        {
            Segmentation("some ignored", () => new IgnoreIndexCrossEntropyLoss<double>(2, 255), ignoreSome: true),
        },
        ["NnUNetDiceCrossEntropyLoss`1"] = new[]
        {
            Segmentation("all labelled", () => new NnUNetDiceCrossEntropyLoss<double>(2, 2)),
            Segmentation("some ignored", () => new NnUNetDiceCrossEntropyLoss<double>(2, 2, ignoreIndex: 255), ignoreSome: true),
        },
        ["NoiseContrastiveEstimationLoss`1"] = new[]
        {
            new Setup("noise scores", () => new NoiseContrastiveEstimationLoss<double>(3), 1, Array.Empty<int>(),
                batch => Fill(new[] { Rows, 3 }, i => Wave(i, batch))),
        },
        ["OpenVocabularyPaperLoss`1"] = new[]
        {
            Segmentation("logits", () => new OpenVocabularyPaperLoss<double>(2, null, outputsScores: false)),
            Segmentation("logits, some ignored", () => new OpenVocabularyPaperLoss<double>(2, 255, outputsScores: false), ignoreSome: true),
            Segmentation("scores", () => new OpenVocabularyPaperLoss<double>(2, null, outputsScores: true)),
            Segmentation("scores, some ignored", () => new OpenVocabularyPaperLoss<double>(2, 255, outputsScores: true), ignoreSome: true),
        },
        ["ParaformerObjective`1"] = new[]
        {
            new Setup("tokens", () => new ParaformerObjective<double>(new CrossEntropyWithLogitsLoss<double>(),
                () => Fill(new[] { Rows }, i => i)), Outputs, Array.Empty<int>(), batch => Target(Layout.OneHot, batch)),
        },
        ["PerceptualLoss`1"] = new[]
        {
            new Setup("features", Perceptual, Outputs, Array.Empty<int>(), batch => Target(Layout.Values, batch)),
        },
        ["SwinUNETRDiceCrossEntropyLoss`1"] = new[]
        {
            Segmentation("all labelled", () => new SwinUNETRDiceCrossEntropyLoss<double>(2, 2)),
            Segmentation("some ignored", () => new SwinUNETRDiceCrossEntropyLoss<double>(2, 2, 255), ignoreSome: true),
        },
        ["TransUNetDiceCrossEntropyLoss`1"] = new[]
        {
            Segmentation("all labelled", () => new TransUNetDiceCrossEntropyLoss<double>(2)),
            Segmentation("some ignored", () => new TransUNetDiceCrossEntropyLoss<double>(2, 255), ignoreSome: true),
        },
        ["UniverSegSoftDiceLoss`1"] = new[]
        {
            new Setup("masks", () => new UniverSegSoftDiceLoss<double>(), 8, Image,
                batch => Fill(new[] { Rows, 2, 2, 2 }, i => (i * i + batch * (i + 1)) % 3 == 0 ? 1 : 0)),
        },
    };

    private static DenseLayer<double> Discriminator()
    {
        var layer = new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>());
        layer.Forward(new Tensor<double>(new[] { 1, Outputs }));
        layer.SetParameters(new Vector<double>(Enumerable.Range(0, Outputs + 1).Select(i => 0.3 * (i + 1)).ToArray()));
        return layer;
    }

    private static OpticalFlowBase<double> FlowEstimator()
    {
        var estimator = new RPKNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, inputDepth: 6, outputSize: 2),
            options: new RPKNetOptions { NumFeatures = 8, NumLayers = 2, Seed = 5 });
        estimator.EstimateFlow(new Tensor<double>(new[] { 3, 16, 16 }), new Tensor<double>(new[] { 3, 16, 16 }));
        return estimator;
    }

    private sealed class ScaledExtractor : FeedForwardNeuralNetwork<double>
    {
        public ScaledExtractor() : base(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: Outputs, outputSize: Outputs, layers: new List<ILayer<double>>
            {
                new InputLayer<double>(Outputs),
                new DenseLayer<double>(Outputs, activationFunction: new IdentityActivation<double>()),
            }), options: new FeedForwardNeuralNetworkOptions { Seed = 23 }) { }

        public override Tensor<double> Predict(Tensor<double> input)
            => AiDotNetEngine.Current.TensorAdd(input, input);
    }

    [Fact]
    public void PerceptualLoss_RecordsTheExtractorsPublicPrediction()
    {
        using var features = new ScaledExtractor();
        var loss = new PerceptualLoss<double>(_ => new Vector<Vector<double>>(0), new Vector<double>(0));
        loss.SetFeatureExtractorNetwork(features);
        var prediction = new Tensor<double>(new[] { 1, Outputs });
        prediction[0] = 1.0;
        var target = new Tensor<double>(new[] { 1, Outputs });
        using var tape = new GradientTape<double>();
        var value = loss.ComputeTapeLoss(prediction, target);
        var gradients = tape.ComputeGradients(value, new[] { prediction, target });
        Assert.Equal(4.0 / Outputs, value.ToArray()[0], 10);
        Assert.Equal(8.0 / Outputs, gradients[prediction].ToArray()[0], 10);
        if (gradients.TryGetValue(target, out var targetGradient))
            Assert.All(targetGradient.ToArray(), component => Assert.Equal(0.0, component));
    }

    private static LossFunctionBase<double> Perceptual() => Perceptual(out _);

    private static PerceptualLoss<double> Perceptual(out FeedForwardNeuralNetwork<double> features)
    {
        var loss = new PerceptualLoss<double>(_ => new Vector<Vector<double>>(0), new Vector<double>(0));
        features = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: Outputs, outputSize: 3, layers: new List<ILayer<double>>
            {
                new InputLayer<double>(Outputs),
                new DenseLayer<double>(3, activationFunction: new TanhActivation<double>()),
            }), options: new FeedForwardNeuralNetworkOptions { Seed = 23 });
        features.Predict(new Tensor<double>(new[] { 1, Outputs }));
        loss.SetFeatureExtractorNetwork(features);
        return loss;
    }

    private static NeuralNetworkBase<double> ImageFeatures(string network)
    {
        const int size = 32, classes = 3;
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: size, inputWidth: size, inputDepth: 3,
            outputSize: classes);
        return network switch
        {
            "VGG" => new VGGNetwork<double>(architecture, new VGGConfiguration(VGGVariant.VGG11, classes, size, size)),
            "ResNet" => new ResNetNetwork<double>(architecture, new ResNetConfiguration(ResNetVariant.ResNet18, classes, size, size)),
            "MobileNetV2" => new MobileNetV2Network<double>(architecture,
                new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha035, classes, size, size)),
            _ => throw new ArgumentOutOfRangeException(nameof(network), network, "Unknown feature network."),
        };
    }

    [Theory]
    [InlineData("VGG")]
    [InlineData("ResNet")]
    [InlineData("MobileNetV2")]
    public void PerceptualLoss_WithAnImageNetwork_GivesThePredictionAGradient(string network)
    {
        using var features = ImageFeatures(network);
        var loss = new PerceptualLoss<double>(_ => new Vector<Vector<double>>(0), new Vector<double>(0));
        loss.SetFeatureExtractorNetwork(features);
        var prediction = Fill(new[] { 1, 3, 32, 32 }, i => Wave(i, 0));
        var target = Fill(new[] { 1, 3, 32, 32 }, i => Wave(i, 1));
        features.Predict(target);

        using (var direct = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>())
        {
            var sum = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(features.PredictWithGradients(prediction), null);
            Assert.True(direct.ComputeGradients(sum, new[] { prediction }).ContainsKey(prediction),
                "PredictWithGradients recorded nothing.");
        }

        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var value = loss.ComputeTapeLoss(prediction, target);
        var gradients = tape.ComputeGradients(value, new[] { prediction });

        Assert.True(value.ToArray()[0] > 0.0);
        Assert.True(gradients.TryGetValue(prediction, out var gradient), "The prediction received no gradient.");
        Assert.Contains(gradient.ToArray(), component => component != 0.0);

        // A plain prediction still records nothing.
        using var plainTape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var plain = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(features.Predict(prediction), null);
        var none = plainTape.ComputeGradients(plain, new[] { prediction });
        if (none.TryGetValue(prediction, out var plainGradient))
            Assert.All(plainGradient.ToArray(), component => Assert.Equal(0.0, component));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PerceptualLoss_RestoresFeatureNetworkMode(bool training)
    {
        var loss = Perceptual(out var features);
        using (features)
        {
            features.SetTrainingMode(training);
            loss.ComputeTapeLoss(Target(Layout.Values, 0), Target(Layout.Values, 1));
            Assert.Equal(training, features.IsTrainingMode);
        }
    }

    // Their gradient does not contain the targets: the mean of (target - output), losses of the outputs alone, and one
    // that adds a term of the noise scores.
    private static readonly HashSet<string> GradientIgnoresTargets = new(StringComparer.Ordinal)
    {
        "MeanBiasErrorLoss`1", "TripletLoss`1", "AdversarialLoss`1", "NoiseContrastiveEstimationLoss`1",
    };

    // Select layouts before training so an exception in a supported case always fails the test.
    private static IEnumerable<Layout> Layouts(Type type)
    {
        if (type.Name == "SparseCategoricalCrossEntropyLoss`1")
        {
            yield return Layout.ClassIndex;
            yield break;
        }

        yield return Layout.Values;
        yield return Layout.Distribution;
        yield return Layout.OneHot;
        if (type.Name == "MarginLoss`1") yield break; // Margin targets must be in [0, 1].
        yield return Layout.Signs;
        yield return Layout.Boxes;

        switch (type.Name)
        {
            case "BinaryCrossEntropyLoss`1":
            case "CategoricalCrossEntropyLoss`1":
            case "ChannelwiseDiceLoss`1":
            case "CrossEntropyLoss`1":
            case "FocalLoss`1":
            case "WeightedCrossEntropyLoss`1":
                yield return Layout.ClassIndex;
                break;
            case "CrossEntropyWithLogitsLoss`1":
            case "MaskedRowLoss`1":
            case "MultiResolutionStftLoss`1":
            case "TripletLoss`1":
                yield return Layout.ClassIndex;
                yield return Layout.ClassIndexSomeIgnored;
                break;
        }
    }

    [Theory]
    [MemberData(nameof(Losses))]
    public void CompiledSteps_TrainOnEachBatchsOwnTargets(string lossName)
    {
        var type = LossTypes().Single(t => t.FullName == lossName).MakeGenericType(typeof(double));
        bool readsTargets = false;
        if (OwnSetups.TryGetValue(type.Name, out var setups))
        {
            foreach (var setup in setups)
            foreach (bool accumulated in new[] { false, true })
            {
                double[] Run(bool compiled, bool repeatFirst) => Train(setup.Loss(), setup, compiled, accumulated, repeatFirst);
                readsTargets |= RequireSameSteps(type, setup.Name, accumulated, Run(false, false), Run(false, true), () => Run(true, false));
            }

            Assert.Equal(!GradientIgnoresTargets.Contains(type.Name), readsTargets);
            return;
        }

        foreach (Layout layout in Layouts(type))
        foreach (bool accumulated in new[] { false, true })
        {
            double[] Run(bool compiled, bool repeatFirst) => Train(CreateLoss(type), layout, compiled, accumulated, repeatFirst);
            readsTargets |= RequireSameSteps(type, layout.ToString(), accumulated, Run(false, false), Run(false, true), () => Run(true, false));
        }

        // Only a step that depends on the targets can show a stale one.
        Assert.Equal(!GradientIgnoresTargets.Contains(type.Name), readsTargets);
    }

    // Whether the uncompiled steps depend on the targets; fails when the compiled ones end elsewhere.
    private static bool RequireSameSteps(Type loss, string targets, bool accumulated, double[] eager, double[] stale, Func<double[]> compile)
    {
        Assert.All(eager, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"{loss.Name}, {targets}: the uncompiled step is not finite"));
        double tolerance = 1e-9 * Math.Max(1.0, eager.Max(Math.Abs));
        var compiled = compile();
        double difference = Largest(eager, compiled);
        Assert.True(difference <= tolerance,
            $"{loss.Name} with {targets} targets, {(accumulated ? "accumulated" : "ordinary")} steps: the compiled weights "
            + $"differ from the uncompiled ones by {difference:G3} (training on the first batch's targets throughout "
            + $"would give {Largest(compiled, stale):G3} from here)");
        return Largest(eager, stale) > tolerance;
    }

    [Fact]
    public void ClassIndexLabels_TrainThroughARecordedPlan()
    {
        // Falling back to the uncompiled step would pass the comparison above without checking a replay.
        var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled: true);
        var batches = Enumerable.Range(0, Batches).Select(b => (Input(b), Target(Layout.ClassIndex, b))).ToList();
        network.Predict(batches[0].Item1);
        network.TrainWithTapeAccumulated(batches);
        Assert.Null(network.LastCompiledAccumulationMiss);
        Assert.Equal(Batches, network.CompiledAccumulationMicroBatches);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TiedReadout_TrainsOnEachBatchsOwnLabels(bool accumulated, bool ignoreSome)
    {
        double[] Run(bool compiled, bool repeatFirst)
        {
            var embedding = new EmbeddingLayer<double>(Outputs, Features);
            var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled, embedding,
                new DenseLayer<double>(Features, activationFunction: new TanhActivation<double>()),
                new TiedEmbeddingHeadLayer<double>(embedding));
            var layout = ignoreSome ? Layout.ClassIndexSomeIgnored : Layout.ClassIndex;
            var batches = Enumerable.Range(0, Batches)
                .Select(b => (Target(Layout.ClassIndex, b + 1), Target(layout, repeatFirst ? 0 : b))).ToList();
            network.Predict(batches[0].Item1);
            if (accumulated) network.TrainWithTapeAccumulated(batches);
            else foreach (var (input, target) in batches) network.Train(input, target);
            return network.GetParameters().ToArray();
        }

        double[] eager = Run(compiled: false, repeatFirst: false), compiled = Run(compiled: true, repeatFirst: false);
        Assert.True(Largest(eager, Run(compiled: false, repeatFirst: true)) > 1e-6, "the step does not depend on the labels");
        Assert.True(Largest(eager, compiled) < 1e-9, $"compiled and uncompiled weights differ by {Largest(eager, compiled):G3}");
    }

    private static readonly Dictionary<string, (Func<List<ILayer<double>>> Layers, int[] Input, int[] Output)> Kinds = new(StringComparer.Ordinal)
    {
        ["embedding"] = (() => new() { new EmbeddingLayer<double>(Outputs, Features), Hidden(), Readout() }, new[] { Rows }, new[] { Rows, Outputs }),
        ["embedding, layer normalization"] = (() => new()
        {
            new EmbeddingLayer<double>(Outputs, Features), new LayerNormalizationLayer<double>(), Hidden(), Readout(),
        }, new[] { Rows }, new[] { Rows, Outputs }),
        ["embedding, transformer"] = (() => new()
        {
            new EmbeddingLayer<double>(Outputs, 8), new TransformerEncoderLayer<double>(2, 12), Readout(),
        }, new[] { 2, 3 }, new[] { 2, 3, Outputs }),
        ["dense"] = (() => new() { Hidden(), Readout() }, new[] { Rows, Features }, new[] { Rows, Outputs }),
        ["batch normalization"] = (() => new() { Hidden(), new BatchNormalizationLayer<double>(), Readout() },
            new[] { Rows, Features }, new[] { Rows, Outputs }),
        ["convolution"] = (() => new() { new ConvolutionalLayer<double>(3, 3, 1, 1), new FlattenLayer<double>(), Readout() },
            new[] { 2, 1, 4, 4 }, new[] { 2, Outputs }),
        ["recurrent"] = (() => new() { new LSTMLayer<double>(6), Readout() }, new[] { 2, 3, Features }, new[] { 2, 3, Outputs }),
        ["attention"] = (() => new() { new MultiHeadAttentionLayer<double>(2, 4), Readout() }, new[] { 2, 3, 8 }, new[] { 2, 3, Outputs }),
    };

    public static IEnumerable<object[]> NetworkKinds() => Kinds.Keys.Select(kind => new object[] { kind });

    private static DenseLayer<double> Hidden() => new(7, activationFunction: new TanhActivation<double>());

    private static DenseLayer<double> Readout() => new(Outputs, activationFunction: new IdentityActivation<double>());

    /// <summary>
    /// The step that records the plan has to be the uncompiled one too. Up to 0.237 it wasn't for networks that start
    /// with an embedding: every later step was right, so only the first one, from equal weights, shows it.
    /// </summary>
    [Theory]
    [MemberData(nameof(NetworkKinds))]
    public void FirstCompiledStep_IsTheUncompiledOne(string kind)
    {
        var (layers, inputShape, outputShape) = Kinds[kind];
        bool tokens = kind.StartsWith("embedding", StringComparison.Ordinal);
        (double[] Start, double[] End) Step(bool compiled)
        {
            var type = inputShape.Length == 4 ? InputType.ThreeDimensional : inputShape.Length == 3 ? InputType.TwoDimensional : InputType.OneDimensional;
            var architecture = type switch
            {
                InputType.ThreeDimensional => new NeuralNetworkArchitecture<double>(type, NeuralNetworkTaskType.Regression,
                    inputHeight: inputShape[2], inputWidth: inputShape[3], inputDepth: inputShape[1], outputSize: Outputs, layers: layers()),
                InputType.TwoDimensional => new NeuralNetworkArchitecture<double>(type, NeuralNetworkTaskType.Regression,
                    inputHeight: inputShape[1], inputWidth: inputShape[2], outputSize: Outputs, layers: layers()),
                _ => new NeuralNetworkArchitecture<double>(type, NeuralNetworkTaskType.Regression,
                    inputSize: inputShape[inputShape.Length - 1], outputSize: Outputs, layers: layers()),
            };
            var network = Network(new MeanSquaredErrorLoss<double>(), compiled, architecture);
            var input = Fill(inputShape, i => tokens ? (i * i + 1) % Outputs : Math.Sin(1.7 * i + 0.3));
            network.Predict(input);
            var start = network.GetParameters().ToArray();
            network.Train(input, Fill(outputShape, i => Math.Cos(0.8 * i)));
            Assert.Equal(compiled, network.FusedSession.IsCommitted);
            return (start, network.GetParameters().ToArray());
        }

        var eager = Step(compiled: false);
        var compiledStep = Step(compiled: true);
        Assert.Equal(eager.Start, compiledStep.Start);
        Assert.True(Largest(eager.Start, eager.End) > 1e-6, "the step did not move the weights");
        double tolerance = 1e-9 * Math.Max(1.0, eager.End.Max(Math.Abs));
        Assert.True(Largest(eager.End, compiledStep.End) <= tolerance,
            $"{kind}: the first compiled step differs from the uncompiled one by {Largest(eager.End, compiledStep.End):G3}");
    }

    /// <summary>
    /// A loss that isn't zero has to move the weights. One that scores its values off the tape reports a loss and trains nothing.
    /// </summary>
    [Theory]
    [MemberData(nameof(Losses))]
    public void OneStep_MovesTheWeights(string lossName)
    {
        var type = LossTypes().Single(t => t.FullName == lossName).MakeGenericType(typeof(double));
        var cases = OwnSetups.TryGetValue(type.Name, out var setups)
            ? setups.Select(setup => (setup.Name, Run: (Func<bool, (double Loss, double Moved)>)(compiled => OneStep(
                SetupNetwork(setup.Loss(), setup, compiled), Input(0, setup.Samples), setup.Target(0))))).ToArray()
            : Layouts(type).Select(layout => (Name: layout.ToString(),
                Run: (Func<bool, (double Loss, double Moved)>)(compiled => OneStep(
                    Network(CreateLoss(type), compiled), Input(0), Target(layout, 0))))).ToArray();
        int trained = 0;
        foreach (var (name, run) in cases)
        {
            var eager = run(false);
            if (double.IsNaN(eager.Loss) || double.IsInfinity(eager.Loss) || eager.Loss == 0.0) continue;
            trained++;
            Assert.True(eager.Moved > 0.0, $"{type.Name} with {name} targets: the loss is {eager.Loss:G4}, but no weight changed");
            Assert.True(run(true).Moved > 0.0, $"{type.Name} with {name} targets: no weight changed in the compiled step");
        }

        Assert.True(trained > 0, $"{type.Name} never had a loss other than zero, so nothing checked it.");
    }

    private static (double Loss, double Moved) OneStep(Probe network, Tensor<double> input, Tensor<double> target)
    {
        network.Predict(input);
        var start = network.GetParameters().ToArray();
        network.Train(input, target);
        return (network.GetLastLoss(), Largest(start, network.GetParameters().ToArray()));
    }

    /// <summary>Networks that start from token ids took other compiled steps than uncompiled ones up to 0.237.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TokenNetworks_TrainLikeUncompiled(bool accumulated, bool normalized)
    {
        double[] Run(bool compiled)
        {
            var layers = new List<ILayer<double>> { new EmbeddingLayer<double>(Outputs, Features) };
            if (normalized) layers.Add(new LayerNormalizationLayer<double>());
            layers.Add(new DenseLayer<double>(7, activationFunction: new TanhActivation<double>()));
            layers.Add(new DenseLayer<double>(Outputs, activationFunction: new IdentityActivation<double>()));
            var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled, layers.ToArray());
            var batches = Enumerable.Range(0, Batches)
                .Select(b => (Target(Layout.ClassIndex, b + 1), Target(Layout.OneHot, b))).ToList();
            network.Predict(batches[0].Item1);
            if (accumulated) network.TrainWithTapeAccumulated(batches);
            else foreach (var (input, target) in batches) network.Train(input, target);
            return network.GetParameters().ToArray();
        }

        double[] eager = Run(compiled: false), compiled = Run(compiled: true);
        double tolerance = 1e-9 * Math.Max(1.0, eager.Max(Math.Abs));
        Assert.True(Largest(eager, compiled) <= tolerance, $"compiled and uncompiled weights differ by {Largest(eager, compiled):G3}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void IgnoredLabels_WeighMicroBatchesByTheirSupervisedRows(bool compiled)
    {
        double[] Run(bool accumulated)
        {
            var network = Network(new CrossEntropyWithLogitsLoss<double>(), compiled);
            var parts = Enumerable.Range(0, 2).Select(b => (Input(b),
                Fill(new[] { Rows }, r => b == 0 && r > 0 ? -1 : (r + b) % Outputs))).ToList();
            network.Predict(parts[0].Item1);
            if (accumulated) network.TrainWithTapeAccumulated(parts);
            else network.Train(
                Fill(new[] { 2 * Rows, Features }, i => parts[i / (Rows * Features)].Item1[i % (Rows * Features)]),
                Fill(new[] { 2 * Rows }, r => parts[r / Rows].Item2[r % Rows]));
            return network.GetParameters().ToArray();
        }

        Assert.True(Largest(Run(accumulated: false), Run(accumulated: true)) < 1e-9);
    }

    private static double Largest(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    private static LossFunctionBase<double> CreateLoss(Type type)
    {
        var constructor = type.GetConstructors(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .OrderBy(c => c.GetParameters().Count(p => !p.IsOptional)).ThenBy(c => c.GetParameters().Length).First();
        var arguments = constructor.GetParameters()
            .Select(p => p.IsOptional ? (p.DefaultValue is DBNull ? null : p.DefaultValue) : Argument(type, p)).ToArray();
        return (LossFunctionBase<double>)constructor.Invoke(arguments);
    }

    private static object Argument(Type loss, ParameterInfo parameter)
    {
        var wanted = parameter.ParameterType;
        if (wanted == typeof(int)) return Outputs;
        if (wanted == typeof(double)) return 0.5;
        if (wanted == typeof(bool)) return true;
        if (wanted == typeof(bool[])) return Enumerable.Range(0, Rows).Select(i => i % 3 != 1).ToArray();
        if (wanted == typeof(Vector<double>)) return new Vector<double>(Enumerable.Repeat(1.0, Outputs).ToArray());
        if (wanted == typeof((LossFunctionBase<double>, double)[]))
            return new (LossFunctionBase<double>, double)[] { (new MeanSquaredErrorLoss<double>(), 0.5), (new BinaryCrossEntropyLoss<double>(), 0.5) };
        if (wanted.IsAssignableFrom(typeof(MeanSquaredErrorLoss<double>))) return new MeanSquaredErrorLoss<double>();
        throw new InvalidOperationException(
            $"{loss.Name} needs a {wanted} ({parameter.Name}); add how to make one here so that its compiled steps are checked.");
    }

    private static double[] Train(LossFunctionBase<double> loss, Layout layout, bool compiled, bool accumulated, bool repeatFirstTargets)
    {
        var network = Network(loss, compiled);
        var batches = Enumerable.Range(0, Batches)
            .Select(b => (Input: Input(b), Target: Target(layout, repeatFirstTargets ? 0 : b))).ToList();
        network.Predict(batches[0].Input);
        if (accumulated) network.TrainWithTapeAccumulated(batches);
        else foreach (var (input, target) in batches) network.Train(input, target);
        return network.GetParameters().ToArray();
    }

    private static Probe SetupNetwork(LossFunctionBase<double> loss, Setup setup, bool compiled)
    {
        var layers = new List<ILayer<double>>
        {
            new InputLayer<double>(Features),
            new DenseLayer<double>(7, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(setup.Width, activationFunction: new IdentityActivation<double>()),
        };
        if (setup.OutputShape.Length > 0) layers.Add(new ReshapeLayer<double>(setup.OutputShape));
        return Network(loss, compiled, Features, setup.Width, layers);
    }

    private static double[] Train(LossFunctionBase<double> loss, Setup setup, bool compiled, bool accumulated, bool repeatFirstTargets)
    {
        var network = SetupNetwork(loss, setup, compiled);
        var batches = Enumerable.Range(0, Batches)
            .Select(b => (Input: Input(b, setup.Samples), Target: setup.Target(repeatFirstTargets ? 0 : b))).ToList();
        network.Predict(batches[0].Input);
        if (accumulated) network.TrainWithTapeAccumulated(batches);
        else foreach (var (input, target) in batches) network.Train(input, target);
        return network.GetParameters().ToArray();
    }

    private static Tensor<double> Input(int batch, int samples = Rows)
        => Fill(new[] { samples, Features }, i => Math.Sin(1.7 * (i + batch * Rows * Features) + 0.3));

    private static Tensor<double> Target(Layout layout, int batch)
    {
        int Class(int row) => (row * row + 2 * batch + batch * row) % Outputs;
        double Value(int i) => 0.5 + 0.45 * Math.Sin(2.3 * i + 1.1 * batch + 0.7);
        switch (layout)
        {
            case Layout.ClassIndex:
                return Fill(new[] { Rows }, r => Class(r));
            case Layout.ClassIndexSomeIgnored:
                return Fill(new[] { Rows }, r => (r + batch) % 4 == 0 ? -1 : Class(r));
            case Layout.OneHot:
                return Fill(new[] { Rows, Outputs }, i => Class(i / Outputs) == i % Outputs ? 1 : 0);
            case Layout.Signs:
                return Fill(new[] { Rows, Outputs }, i => Class(i / Outputs) == i % Outputs ? 1 : -1);
            case Layout.Distribution:
                return Fill(new[] { Rows, Outputs }, i =>
                    Value(i) / Enumerable.Range(i / Outputs * Outputs, Outputs).Sum(Value));
            case Layout.Boxes:
                return Fill(new[] { Rows, Outputs }, i => (i % Outputs < 2 ? 0 : 1) + 0.4 * Value(i));
            default:
                return Fill(new[] { Rows, Outputs }, Value);
        }
    }

    private static Tensor<double> Fill(int[] shape, Func<int, double> value)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = value(i);
        return tensor;
    }

    private static Probe Network(LossFunctionBase<double> loss, bool compiled, params ILayer<double>[] layers)
        => layers.Length > 0 ? Network(loss, compiled, Rows, Outputs, layers.ToList()) : Network(loss, compiled, Features, Outputs, new List<ILayer<double>>
        {
            new InputLayer<double>(Features),
            new DenseLayer<double>(7, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(Outputs, activationFunction: new IdentityActivation<double>()),
        });

    private static Probe Network(LossFunctionBase<double> loss, bool compiled, int inputSize, int outputSize, List<ILayer<double>> layers)
        => Network(loss, compiled, new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: inputSize, outputSize: outputSize, layers: layers));

    private static Probe Network(LossFunctionBase<double> loss, bool compiled, NeuralNetworkArchitecture<double> architecture)
    {
        var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.05,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });
        var network = new Probe(architecture, optimizer, loss, compiled);
        network.SetBaseTrainOptimizer(optimizer);
        return network;
    }

    private sealed class Probe : FeedForwardNeuralNetwork<double>
    {
        private readonly bool _compiled;

        public Probe(NeuralNetworkArchitecture<double> architecture,
            StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
            LossFunctionBase<double> loss, bool compiled)
            : base(architecture, optimizer: optimizer, lossFunction: loss,
                options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 1e9, Seed = 17 })
            => _compiled = compiled;

        protected override bool SupportsFusedCompiledTraining => _compiled;
    }
}
