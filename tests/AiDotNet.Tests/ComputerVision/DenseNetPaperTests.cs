using System;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>DenseNet (Huang et al. 2017) against torchvision.</summary>
public class DenseNetPaperTests
{
    private static DenseNetNetwork<T> Narrow<T>(int size, int classes, DenseNetOptions? options = null, params int[] blocks) =>
        new(TorchvisionClassifierReference.Architecture<T>(size, classes),
            new DenseNetConfiguration(DenseNetVariant.Custom, classes, size, size, growthRate: 8, customBlockLayers: blocks.Length > 0 ? blocks : new[] { 2, 3, 2 }),
            options: options);

    [Fact(Timeout = 600000)]
    public async Task OutputLossGradientsAndSteps_MatchTorchvision()
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(
            () => Narrow<double>(TorchvisionClassifierReference.Size, TorchvisionClassifierReference.Classes), "densenet_narrow", smoothing: 0);
    }

    [Theory(Timeout = 300000)]
    [InlineData(DenseNetVariant.DenseNet121, 32, 121)]
    [InlineData(DenseNetVariant.DenseNet169, 32, 169)]
    [InlineData(DenseNetVariant.DenseNet201, 32, 201)]
    [InlineData(DenseNetVariant.Custom, 48, 161)]
    public async Task ParameterAndLayerCounts_MatchTorchvision(DenseNetVariant variant, int growth, int layers)
    {
        await Task.Yield();
        var configuration = new DenseNetConfiguration(variant, 1000, 32, 32, growthRate: growth,
            customBlockLayers: variant == DenseNetVariant.Custom ? new[] { 6, 12, 36, 24 } : null);
        Assert.Equal(layers, configuration.GetExpectedLayerCount());
        Assert.Equal(TorchvisionClassifierReference.Load().GetProperty("parameter_counts").GetProperty($"densenet{layers}").GetInt64(),
            TorchvisionClassifierReference.TrainableCount(new DenseNetNetwork<float>(TorchvisionClassifierReference.Architecture<float>(32, 1000), configuration)));
    }

    [Fact(Timeout = 600000)]
    public async Task Checkpoint_LoadsAllWeights_OrAllButTheFinalLayer()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsCheckpoints(
            (path, final, classes) => Narrow<float>(32, classes, new DenseNetOptions { WeightsFile = path, LoadClassifier = final }),
            path => Narrow<float>(32, TorchvisionClassifierReference.Classes, new DenseNetOptions { WeightsFile = path }, 3, 3, 2));
    }

    /// <summary>The published files name the dense layers' parts <c>norm.1</c> where the module says <c>norm1</c>.</summary>
    [Fact(Timeout = 300000)]
    public async Task Checkpoint_WithThePublishedFilesNames_Loads()
    {
        await Task.Yield();
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"densenet_{Guid.NewGuid():N}.safetensors");
        try
        {
            var written = Narrow<float>(32, 10);
            TorchvisionClassifierReference.WriteCheckpoint(written, path, name => Regex.Replace(name, @"(denselayer\d+\.(?:norm|conv))([12]\.)", "$1.$2"));
            Assert.Contains("denselayer1.norm.1.weight", System.Text.Encoding.UTF8.GetString(System.IO.File.ReadAllBytes(path)));
            Assert.Equal(written.GetParameters().ToArray(), Narrow<float>(32, 10, new DenseNetOptions { WeightsFile = path }).GetParameters().ToArray());
        }
        finally
        {
            if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
        }
    }

    [Fact(Timeout = 600000)]
    public Task Builder_TrainsSavesLoadsAndCopies() => TorchvisionClassifierReference.RunsThroughTheBuilder(
        Narrow<double>(32, TorchvisionClassifierReference.Classes, new DenseNetOptions { DropRate = 0.2 }),
        Narrow<double>(32, TorchvisionClassifierReference.Classes, new DenseNetOptions { DropRate = 0.2, Seed = 9 }));

    [Fact(Timeout = 120000)]
    public async Task DropRate_DropsNewFeatures_OnlyWhileTraining()
    {
        await Task.Yield();
        var layer = new DenseBlockLayer<double>(growthRate: 8, dropRate: 0.5);
        var input = new Tensor<double>(new[] { 2, 4, 8, 8 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(i + 1);
        Zeros(layer, 0, 0);
        Zeros(layer.Clone(), 0.4, 0.6, training: true);
        // The block passes its rate on, also to a copy. Its output starts with the 4 input channels, which stay.
        var block = new DenseBlock<double>(1, 8, dropRate: 0.5);
        Zeros(block, 0, 0);
        Zeros(block.Clone(), 0.4 * 8 / 12, 0.6 * 8 / 12, training: true);

        void Zeros(AiDotNet.Interfaces.ILayer<double> tested, double least, double most, bool training = false)
        {
            tested.SetTrainingMode(training);
            var output = tested.Forward(input).ToArray();
            Assert.InRange(output.Count(v => v == 0) / (double)output.Length, least, most);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Stem_FollowsTheOptions()
    {
        await Task.Yield();
        var imageNet = (ConvolutionalLayer<float>)Narrow<float>(32, 4).Layers[0];
        Assert.Equal((16, 7, 2), (imageNet.OutputDepth, imageNet.KernelSize, imageNet.Stride));
        var small = Narrow<float>(32, 4, new DenseNetOptions { SmallImageStem = true, StemChannels = 10 });
        var cifar = (ConvolutionalLayer<float>)small.Layers[0];
        Assert.Equal((10, 3, 1), (cifar.OutputDepth, cifar.KernelSize, cifar.Stride));
        Assert.DoesNotContain(small.Layers, l => l is MaxPoolingLayer<float>);

        Assert.Throws<ArgumentOutOfRangeException>(() => Narrow<float>(32, 4, new DenseNetOptions { StemChannels = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Narrow<float>(32, 4, new DenseNetOptions { DropRate = 1 }));
        var copy = new DenseNetOptions(new DenseNetOptions { SmallImageStem = true, StemChannels = 10, DropRate = 0.2 });
        Assert.Equal((true, 10, 0.2), (copy.SmallImageStem, copy.StemChannels ?? 0, copy.DropRate));
    }
}
