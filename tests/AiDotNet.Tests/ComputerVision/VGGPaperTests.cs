using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>VGG (Simonyan and Zisserman 2015) against torchvision.</summary>
public class VGGPaperTests
{
    private static VGGNetwork<T> Build<T>(VGGVariant variant, int size, int classes, VGGOptions? options = null, double dropout = 0.5, bool classifier = true) =>
        new(TorchvisionClassifierReference.Architecture<T>(size, classes),
            new VGGConfiguration(variant, classes, size, size, dropoutRate: dropout, includeClassifier: classifier), options: options);

    private static VGGOptions Narrow(string? file = null, bool final = true) =>
        new() { ClassifierPoolSize = 3, ClassifierWidth = 64, WeightsFile = file, LoadClassifier = final };

    [Theory(Timeout = 600000)]
    [InlineData(VGGVariant.VGG11, "vgg11")]
    [InlineData(VGGVariant.VGG13_BN, "vgg13_bn")]
    public async Task OutputLossGradientsAndSteps_MatchTorchvision(VGGVariant variant, string name)
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(() => Build<double>(variant, TorchvisionClassifierReference.Size,
            TorchvisionClassifierReference.Classes, Narrow(), dropout: 0), name, smoothing: 0);
    }

    [Theory(Timeout = 300000)]
    [InlineData(VGGVariant.VGG11, "11")]
    [InlineData(VGGVariant.VGG11_BN, "11_bn")]
    [InlineData(VGGVariant.VGG13, "13")]
    [InlineData(VGGVariant.VGG13_BN, "13_bn")]
    [InlineData(VGGVariant.VGG16, "16")]
    [InlineData(VGGVariant.VGG16_BN, "16_bn")]
    [InlineData(VGGVariant.VGG19, "19")]
    [InlineData(VGGVariant.VGG19_BN, "19_bn")]
    public async Task ParameterCount_MatchesTorchvision(VGGVariant variant, string name)
    {
        await Task.Yield();
        var network = Build<float>(variant, 32, TorchvisionClassifierReference.Classes, Narrow());
        network.Predict(new Tensor<float>(new[] { 1, 3, 32, 32 }));
        Assert.Equal(Count($"vgg{name}_narrow"), TorchvisionClassifierReference.TrainableCount(network));
    }

    [Fact(Timeout = 600000)]
    public async Task Defaults_AreThePublishedNetwork_AtAnyImageSize()
    {
        await Task.Yield();
        var network = Build<float>(VGGVariant.VGG16_BN, 32, 1000);
        Assert.Equal(new[] { 1, 1000 }, network.Predict(new Tensor<float>(new[] { 1, 3, 32, 32 })).Shape.ToArray());
        Assert.Equal(Count("vgg16_bn"), TorchvisionClassifierReference.TrainableCount(network));
        Assert.Equal(new[] { 1, 1000 }, network.Predict(new Tensor<float>(new[] { 1, 3, 48, 64 })).Shape.ToArray());
        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(new Tensor<float>(new[] { 1, 1, 32, 32 })));
    }

    private static long Count(string name) => TorchvisionClassifierReference.Load().GetProperty("parameter_counts").GetProperty(name).GetInt64();

    /// <summary>torchvision's starting weights: convolutions N(0, 2 / fan-out), linear layers N(0, 0.01²), biases 0.</summary>
    [Fact(Timeout = 300000)]
    public async Task StartingWeights_FollowTorchvision()
    {
        await Task.Yield();
        var network = Build<double>(VGGVariant.VGG11_BN, 32, 10, Narrow());
        network.Predict(new Tensor<double>(new[] { 1, 3, 32, 32 }));
        foreach (var layer in network.Layers)
        {
            if (layer is ConvolutionalLayer<double> convolution)
            {
                Spread(convolution.GetFilters(), Math.Sqrt(2.0 / (9 * convolution.OutputDepth)));
                Assert.All(Assert.IsType<Tensor<double>>(convolution.GetBiases()).ToArray(), b => Assert.Equal(0, b));
            }
            else if (layer is DenseLayer<double> dense)
            {
                Spread(dense.GetWeights(), 0.01);
                Assert.All(dense.GetBiases().ToArray(), b => Assert.Equal(0, b));
            }
        }

        // Five standard errors of the mean and of the deviation.
        static void Spread(Tensor<double> weights, double deviation)
        {
            var values = weights.ToArray();
            double mean = values.Average(), found = Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
            Assert.InRange(mean, -5 * deviation / Math.Sqrt(values.Length), 5 * deviation / Math.Sqrt(values.Length));
            Assert.InRange(found / deviation, 1 - 5 / Math.Sqrt(2.0 * values.Length), 1 + 5 / Math.Sqrt(2.0 * values.Length));
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Checkpoint_LoadsAllWeights_OrAllButTheFinalLayer()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsCheckpoints(
            (path, final, classes) => Build<float>(VGGVariant.VGG11_BN, 32, classes, Narrow(path, final)),
            path => Build<float>(VGGVariant.VGG13_BN, 32, TorchvisionClassifierReference.Classes, Narrow(path)));
    }

    /// <summary>Without its classifier the network gives the features, and a full checkpoint still loads.</summary>
    [Fact(Timeout = 300000)]
    public async Task WithoutClassifier_LoadsTheConvolutionsOfAFullCheckpoint()
    {
        await Task.Yield();
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"vgg_{Guid.NewGuid():N}.safetensors");
        try
        {
            var full = Build<float>(VGGVariant.VGG11, 32, 10, Narrow());
            TorchvisionClassifierReference.WriteCheckpoint(full, path);
            var features = Build<float>(VGGVariant.VGG11, 32, 10, Narrow(path), classifier: false);
            Assert.Equal(new[] { 2, 512 }, features.Predict(new Tensor<float>(new[] { 2, 3, 32, 32 })).Shape.ToArray());
            var a = full.Layers.OfType<ConvolutionalLayer<float>>().Select(c => c.GetFilters().ToArray()).ToList();
            var b = features.Layers.OfType<ConvolutionalLayer<float>>().Select(c => c.GetFilters().ToArray()).ToList();
            Assert.Equal(a, b);
        }
        finally
        {
            if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
        }
    }

    [Fact(Timeout = 600000)]
    public Task Builder_TrainsSavesLoadsAndCopies() => TorchvisionClassifierReference.RunsThroughTheBuilder(
        Build<double>(VGGVariant.VGG11_BN, 32, TorchvisionClassifierReference.Classes, Narrow()),
        Build<double>(VGGVariant.VGG11_BN, 32, TorchvisionClassifierReference.Classes, new VGGOptions { ClassifierPoolSize = 3, ClassifierWidth = 64, Seed = 9 }));

    [Fact(Timeout = 120000)]
    public async Task Options_AreCheckedAndUsed()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(VGGVariant.VGG11, 32, 4, new VGGOptions { ClassifierPoolSize = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(VGGVariant.VGG11, 32, 4, new VGGOptions { ClassifierWidth = 0 }));
        Assert.Throws<ArgumentException>(() => Build<float>(VGGVariant.VGG11, 32, 4, new VGGOptions { WeightsFile = " " }));
        var copy = new VGGOptions(new VGGOptions { ClassifierPoolSize = 2, ClassifierWidth = 8, LabelSmoothing = 0.1 });
        Assert.Equal((2, 8, 0.1), (copy.ClassifierPoolSize, copy.ClassifierWidth, copy.LabelSmoothing));

        float[] Weights(int seed)
        {
            var network = Build<float>(VGGVariant.VGG11, 32, 4, new VGGOptions { ClassifierPoolSize = 1, ClassifierWidth = 8, Seed = seed });
            network.Predict(new Tensor<float>(new[] { 1, 3, 32, 32 }));
            return network.GetParameters().ToArray();
        }
        var first = Weights(3);
        Assert.Equal(first, Weights(3));
        Assert.NotEqual(first, Weights(4));
    }
}
