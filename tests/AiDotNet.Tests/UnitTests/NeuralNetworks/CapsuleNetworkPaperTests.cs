using System.IO;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Checks <see cref="CapsuleNetwork{T}"/> against Sabour et al. 2017 written out in PyTorch
/// (tools/reference-data/capsule_network_reference.py), and files saved by earlier releases
/// (scripts/reference-fixtures/released_classic_networks).
/// </summary>
public class CapsuleNetworkPaperTests
{
    private static JsonElement Fixture(string name)
    {
        string relative = Path.Combine("UnitTests", "NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e, string name) => e.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static void Close(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what} {i}: expected {expected[i]}, got {actual[i]}");
    }

    private static NeuralNetworkArchitecture<T> Architecture<T>(int size, int classes) => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 1, outputSize: classes);

    private static CapsuleNetworkOptions SmallOptions() => new()
    {
        ConvolutionFilters = 4,
        ConvolutionKernelSize = 3,
        PrimaryCapsuleChannels = 2,
        PrimaryCapsuleDimension = 4,
        PrimaryCapsuleKernelSize = 3,
        ClassCapsuleDimension = 5,
        DecoderFirstHiddenSize = 6,
        DecoderSecondHiddenSize = 7,
    };

    private static (CapsuleNetwork<double> Network, Tensor<double> Images, JsonElement Reference) ReferenceNetwork()
    {
        var reference = Fixture("capsule_network_reference.json");
        var images = new Tensor<double>(new[] { 2, 1, 9, 9 }, new Vector<double>(Values(reference, "images")));
        var network = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: SmallOptions());
        network.Predict(images);
        network.SetParameters(new Vector<double>(Values(reference, "parameters")));
        return (network, images, reference);
    }

    [Fact(Timeout = 120000)]
    public async Task ScoresAndReconstruction_MatchPyTorch()
    {
        await Task.Yield();
        var (network, images, reference) = ReferenceNetwork();
        using (network)
        {
            var scores = network.Predict(images);
            Assert.Equal(new[] { 2, 3 }, scores.Shape.ToArray());
            Close(Values(reference, "scores"), scores.ToArray(), 1e-9, "score");

            var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(Values(reference, "labels")));
            var drawn = network.Reconstruct(images, labels);
            Assert.Equal(images.Shape.ToArray(), drawn.Shape.ToArray());
            Close(Values(reference, "reconstruction"), drawn.ToArray(), 1e-9, "pixel");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ZeroCapsulesHaveZeroScoresAndAZeroDerivative()
    {
        await Task.Yield();
        var (network, images, _) = ReferenceNetwork();
        using (network)
        {
            network.SetParameters(new Vector<double>(new double[network.GetParameters().Length]));
            Assert.All(network.Predict(images).ToArray(), score => Assert.Equal(0.0, score));

            var parameters = network.CollectModelTrainableTensors();
            using var tape = new GradientTape<double>();
            var scores = network.ForwardForTraining(images);
            var total = AiDotNetEngine.Current.ReduceSum(scores, new[] { 0, 1 }, keepDims: false);
            var gradients = tape.ComputeGradients(total, sources: parameters);
            Assert.NotEmpty(gradients);
            foreach (var gradient in gradients.Values)
                Assert.All(gradient.ToArray(), value => Assert.Equal(0.0, value));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OneTrainingStep_MatchesPyTorch(bool oneHot)
    {
        await Task.Yield();
        var (network, images, reference) = ReferenceNetwork();
        using (network)
        {
            var classes = Values(reference, "labels");
            var labels = oneHot ? new Tensor<double>(new[] { 2, 3 }) : new Tensor<double>(new[] { 2 }, new Vector<double>(classes));
            if (oneHot)
            {
                for (int i = 0; i < classes.Length; i++) labels[i, (int)classes[i]] = 1.0;
            }

            network.Train(images, labels);

            Assert.Equal(reference.GetProperty("loss").GetDouble(), network.GetLastLoss(), 9);
            Close(Values(reference, "afterOneStep"), network.GetParameters().ToArray(), 1e-8, "parameter");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Diagnostics_GiveThePartsOfTheTrainedLoss()
    {
        await Task.Yield();
        var (network, images, reference) = ReferenceNetwork();
        using (network)
        {
            var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(Values(reference, "labels")));
            network.Train(images, labels);
            network.SetParameters(new Vector<double>(Values(reference, "parameters")));
            var diagnostics = network.GetDiagnostics();
            double Read(string key) => double.Parse(diagnostics[key], System.Globalization.CultureInfo.InvariantCulture);
            Assert.Equal(reference.GetProperty("marginLoss").GetDouble(), Read("MarginLoss"), 9);
            Assert.Equal(reference.GetProperty("reconstructionLoss").GetDouble(), Read("ReconstructionLoss"), 8);
            Assert.Equal(0.0005, Read("ReconstructionWeight"), 12);
            Assert.Equal(reference.GetProperty("loss").GetDouble(), Read("TotalLoss"), 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task RestoringOptions_RefreshesOnlyTheDefaultMarginLoss()
    {
        await Task.Yield();
        var options = SmallOptions();
        options.PositiveMargin = 0.8;
        options.NegativeMargin = 0.15;
        options.AbsentClassWeight = 0.25;
        using var source = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: options);
        source.Predict(new Tensor<double>(new[] { 1, 1, 9, 9 }));
        var saved = source.Serialize();
        using var restored = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: SmallOptions());
        restored.Deserialize(saved);
        var scores = new Vector<double>(new[] { 0.4, 0.3, 0.5 });
        var labels = new Vector<double>(new[] { 1.0, 0.0, 0.0 });
        var expected = new MarginLoss<double>(0.8, 0.15, 0.25);
        Assert.Equal(expected.CalculateLoss(scores, labels), restored.DefaultLossFunction.CalculateLoss(scores, labels), 12);

        var custom = new MarginLoss<double>(0.7, 0.2, 0.1);
        using var configured = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: SmallOptions());
        configured.SetLossFunction(custom);
        configured.Deserialize(saved);
        Assert.Same(custom, configured.DefaultLossFunction);
        // Positive class: (0.7 - 0.4)^2. Absent classes: 0.1 * ((0.3 - 0.2)^2 + (0.5 - 0.2)^2).
        const double customMean = (0.09 + 0.1 * (0.01 + 0.09)) / 3;
        Assert.Equal(customMean, configured.DefaultLossFunction.CalculateLoss(scores, labels), 12);

        using var supplied = new CapsuleNetwork<double>(Architecture<double>(9, 3), lossFunction: custom, options: SmallOptions());
        supplied.Deserialize(saved);
        Assert.Same(custom, supplied.DefaultLossFunction);
        Assert.Equal(customMean, supplied.DefaultLossFunction.CalculateLoss(scores, labels), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task SaveLoadAndClone_KeepScoresAndDecoder()
    {
        await Task.Yield();
        var (network, images, reference) = ReferenceNetwork();
        using (network)
        using (var loaded = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: SmallOptions()))
        {
            loaded.Deserialize(network.Serialize());
            var copies = new[] { loaded, Assert.IsType<CapsuleNetwork<double>>(network.Clone()) };
            foreach (var copy in copies)
            {
                Close(Values(reference, "scores"), copy.Predict(images).ToArray(), 1e-9, "score");
                Close(network.Reconstruct(images).ToArray(), copy.Reconstruct(images).ToArray(), 1e-12, "pixel");
            }
        }
    }

    // The release generator uses a compact decoder and class capsules with four coordinates.
    private static CapsuleNetworkOptions ReleasedOptions()
    {
        var options = SmallOptions();
        options.ConvolutionFilters = 3;
        options.ClassCapsuleDimension = 4;
        options.DecoderSecondHiddenSize = 8;
        return options;
    }

    [Theory(Timeout = 120000)]
    [InlineData("0.236.1")]
    [InlineData("0.237.1")]
    public async Task AFileFromAnEarlierRelease_LoadsWithItsSettings(string release)
    {
        await Task.Yield();
        var file = Fixture($"released_classic_networks_{release}.json");
        var saved = file.GetProperty("capsuleNetwork");
        Assert.Equal(release, string.Join(".", (file.GetProperty("release").GetString() ?? string.Empty).Split('.').Take(3)));
        var options = ReleasedOptions();
        options.LearningRate = 0.02;
        using var network = new CapsuleNetwork<float>(Architecture<float>(8, 2), options: options);
        network.Deserialize(Convert.FromBase64String(saved.GetProperty("saved").GetString() ?? string.Empty));

        // The settings the file kept on the model.
        Assert.False(saved.GetProperty("useAuxiliaryLoss").GetBoolean());
        Assert.False(options.UseReconstruction);
        Assert.Equal(0.002, options.ReconstructionWeight, 8);
        Assert.Equal(0.001, options.LearningRate, 12);

        // Earlier releases fed all capsules to the decoder. Compare its saved weights on that same input.
        var images = new Tensor<float>(new[] { 2, 1, 8, 8 },
            new Vector<float>(Values(saved, "images").Select(v => (float)v).ToArray()));
        double[] capsules = Values(saved, "capsules");
        var lengths = Enumerable.Range(0, 4).Select(c => Math.Sqrt(capsules.Skip(c * 4).Take(4).Sum(v => v * v))).ToArray();
        Close(lengths, network.Predict(images).ToArray().Select(v => (double)v).ToArray(), 1e-5, "score");
        var allCapsules = new Tensor<float>(new[] { 2, 8 }, new Vector<float>(capsules.Select(v => (float)v).ToArray()));
        var reconstruction = network.Layers[^1].Forward(allCapsules);
        Close(Values(saved, "reconstruction"), reconstruction.ToArray().Select(v => (double)v).ToArray(), 1e-5, "pixel");
        // The current reconstruction selects the longest capsule in each image.
        var masked = allCapsules.ToArray();
        for (int row = 0; row < 2; row++)
        {
            int drop = lengths[2 * row] >= lengths[(2 * row) + 1] ? 1 : 0;
            Array.Clear(masked, (row * 8) + (drop * 4), 4);
        }
        var selected = network.Layers[^1].Forward(new Tensor<float>(new[] { 2, 8 }, new Vector<float>(masked)));
        Close(selected.ToArray().Select(v => (double)v).ToArray(),
            network.Reconstruct(images).ToArray().Select(v => (double)v).ToArray(), 1e-5, "selected pixel");

        // It trains on, and what it saves now loads again with the same settings.
        network.Train(images, new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 0f, 1f })));
        using var again = new CapsuleNetwork<float>(Architecture<float>(8, 2), options: ReleasedOptions());
        again.Deserialize(network.Serialize());
        Close(network.Predict(images).ToArray().Select(v => (double)v).ToArray(),
            again.Predict(images).ToArray().Select(v => (double)v).ToArray(), 1e-6, "score");
    }

    [Fact(Timeout = 120000)]
    public async Task WithoutReconstruction_ThereIsNoDecoder()
    {
        await Task.Yield();
        var options = SmallOptions();
        options.UseReconstruction = false;
        using var network = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: options);
        Assert.Equal(3, network.Layers.Count);
        Assert.Throws<InvalidOperationException>(() => network.Reconstruct(new Tensor<double>(new[] { 1, 9, 9 })));
    }

    [Theory(Timeout = 120000)]
    [InlineData(1.0, 1.0, 0.0)]
    [InlineData(0.0, 0.0, 0.0)]
    [InlineData(double.NaN, 1.0, 0.0)]
    [InlineData(0.5, 0.5, 0.0)]
    public async Task Reconstruction_RejectsMalformedOneHotRows(double a, double b, double c)
    {
        await Task.Yield();
        var (network, images, _) = ReferenceNetwork();
        using (network)
        {
            var labels = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.0, 0.0, 1.0, a, b, c }));
            Assert.Throws<ArgumentException>(() => network.Reconstruct(images, labels));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MultiLabelRows_MayMarkSeveralClasses()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiLabelClassification, inputHeight: 9, inputWidth: 9, inputDepth: 1, outputSize: 3);
        using var network = new CapsuleNetwork<double>(architecture, options: SmallOptions());
        var image = new Tensor<double>(new[] { 1, 1, 9, 9 });
        network.Train(image, new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 1.0, 0.0, 1.0 })));
        Assert.Throws<ArgumentException>(() => network.Train(
            image, new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 0.5, 0.5, 0.0 }))));
    }

    [Fact(Timeout = 120000)]
    public async Task WrongInputs_AreRejected()
    {
        await Task.Yield();
        using var network = new CapsuleNetwork<double>(Architecture<double>(9, 3), options: SmallOptions());
        Assert.Throws<ArgumentException>(() => network.Predict(new Tensor<double>(new[] { 1, 1, 8, 8 })));
        Assert.Throws<ArgumentException>(() => network.Train(
            new Tensor<double>(new[] { 1, 1, 9, 9 }), new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { 3.0 }))));
        Assert.Throws<ArgumentException>(() => new CapsuleNetwork<double>(Architecture<double>(4, 3), options: SmallOptions()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CapsuleNetwork<double>(
            Architecture<double>(9, 3), options: new CapsuleNetworkOptions { RoutingIterations = 0 }));
    }

    // With four filters the convolution's output is four wide as well, so its shape does not tell the layout.
    [Theory(Timeout = 120000)]
    [InlineData(4)]
    [InlineData(5)]
    public async Task PrimaryCapsules_ReadTheConvolutionChannelsFirst(int filters)
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 8, inputWidth: 6, inputDepth: 1, outputSize: 3);
        var options = SmallOptions();
        options.ConvolutionFilters = filters;
        options.PrimaryCapsuleStride = 1;
        using var network = new CapsuleNetwork<double>(architecture, options: options);
        var image = new Tensor<double>(new[] { 1, 1, 8, 6 },
            new Vector<double>(Enumerable.Range(0, 48).Select(i => Math.Sin(i * i + 1.0)).ToArray()));
        var scores = network.Predict(image).ToArray();
        var features = network.Layers[0].Forward(image);
        Assert.Equal(new[] { 1, filters, 6, 4 }, features.Shape.ToArray());

        var engine = AiDotNetEngine.Current;
        var parameters = network.Layers[1].GetParameters().ToArray();
        int weights = 8 * filters * 9;
        var kernel = new Tensor<double>(new[] { 8, filters, 3, 3 }, new Vector<double>(parameters.Take(weights).ToArray()));
        var bias = new Tensor<double>(new[] { 1, 8, 1, 1 }, new Vector<double>(parameters.Skip(weights).ToArray()));
        var rows = engine.TensorPermute(engine.TensorAdd(
            engine.Conv2D(features, kernel, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }), bias), new[] { 0, 2, 3, 1 }).ToArray();
        var expected = new double[rows.Length];
        for (int row = 0; row < rows.Length; row += 4)
        {
            double square = rows.Skip(row).Take(4).Sum(v => v * v);
            for (int i = row; i < row + 4; i++) expected[i] = rows[i] * Math.Sqrt(square) / (1 + square);
        }

        using var clone = Assert.IsType<CapsuleNetwork<double>>(network.Clone());
        using var restored = new CapsuleNetwork<double>(architecture, options: options);
        restored.Deserialize(network.Serialize());
        foreach (var copy in new[] { network, clone, restored })
        {
            var capsules = copy.Layers[1].Forward(features);
            Assert.Equal(new[] { 1, 4, 2, 2, 4 }, capsules.Shape.ToArray());
            Close(expected, capsules.ToArray(), 1e-6, "capsule");
            Close(scores, copy.Predict(image).ToArray(), 1e-12, "score");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OneClass_IsDrawnByItsIndexOrItsRow()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: 9, inputWidth: 9, inputDepth: 1, outputSize: 1);
        using var network = new CapsuleNetwork<double>(architecture, options: SmallOptions());
        var image = new Tensor<double>(new[] { 1, 1, 9, 9 },
            new Vector<double>(Enumerable.Range(0, 81).Select(i => Math.Cos(i)).ToArray()));
        double[] Drawn(double label, params int[] shape)
            => network.Reconstruct(image, new Tensor<double>(shape, new Vector<double>(new[] { label }))).ToArray();

        Assert.Equal(Drawn(1, 1, 1), Drawn(0, 1));
        Assert.NotEqual(Drawn(1, 1, 1), Drawn(0, 1, 1));
        // A target of 0 still trains the class as absent.
        network.Train(image, new Tensor<double>(new[] { 1, 1 }));
    }

    [Theory(Timeout = 120000)]
    [InlineData(0.5)]
    [InlineData(2.5)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    public async Task ClassIndices_MustBeWholeNumbersInRange(double index)
    {
        await Task.Yield();
        var (network, images, _) = ReferenceNetwork();
        using (network)
        {
            var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { index, 1.0 }));
            Assert.Throws<ArgumentException>(() => network.Reconstruct(images, labels));
            Assert.Throws<ArgumentException>(() => network.Train(images, labels));
        }
    }
}
