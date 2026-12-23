using System.IO;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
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

    [Theory(Timeout = 120000)]
    [InlineData("0.236.1")]
    [InlineData("0.237.1")]
    public async Task AFileFromAnEarlierRelease_LoadsWithItsSettings(string release)
    {
        await Task.Yield();
        var file = Fixture($"released_classic_networks_{release}.json");
        var saved = file.GetProperty("capsuleNetwork");
        Assert.Equal(release, string.Join(".", (file.GetProperty("release").GetString() ?? string.Empty).Split('.').Take(3)));
        var options = SmallOptions();
        options.LearningRate = 0.02;
        using var network = new CapsuleNetwork<float>(Architecture<float>(8, 2), options: options);
        network.Deserialize(Convert.FromBase64String(saved.GetProperty("saved").GetString() ?? string.Empty));

        // The settings the file kept on the model.
        Assert.False(saved.GetProperty("useAuxiliaryLoss").GetBoolean());
        Assert.False(options.UseReconstruction);
        Assert.Equal(0.002, options.ReconstructionWeight, 8);
        Assert.Equal(0.001, options.LearningRate, 12);

        // That release's class capsules, and its image from the longest one.
        var images = new Tensor<float>(new[] { 2, 1, 8, 8 },
            new Vector<float>(Values(saved, "images").Select(v => (float)v).ToArray()));
        double[] capsules = Values(saved, "capsules");
        var lengths = Enumerable.Range(0, 4).Select(c => Math.Sqrt(capsules.Skip(c * 4).Take(4).Sum(v => v * v))).ToArray();
        Close(lengths, network.Predict(images).ToArray().Select(v => (double)v).ToArray(), 1e-5, "score");
        Close(Values(saved, "reconstruction"), network.Reconstruct(images).ToArray().Select(v => (double)v).ToArray(), 1e-5, "pixel");

        // It trains on, and what it saves now loads again with the same settings.
        network.Train(images, new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 0f, 1f })));
        using var again = new CapsuleNetwork<float>(Architecture<float>(8, 2), options: SmallOptions());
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
}
