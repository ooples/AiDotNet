using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>MobileNetV3 (Howard et al. 2019) against torchvision.</summary>
public class MobileNetV3PaperTests
{
    private static MobileNetV3Network<T> Build<T>(MobileNetV3Variant variant, int size, int classes, MobileNetV3Options? options = null,
        MobileNetV3WidthMultiplier width = MobileNetV3WidthMultiplier.Alpha100) =>
        new(TorchvisionClassifierReference.Architecture<T>(size, classes),
            new MobileNetV3Configuration(variant, classes, width, inputHeight: size, inputWidth: size), options: options);

    [Fact(Timeout = 600000)]
    public async Task Small_OutputLossGradientsAndSteps_MatchTorchvision()
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(() => Build<double>(MobileNetV3Variant.Small, TorchvisionClassifierReference.Size,
            TorchvisionClassifierReference.Classes, new MobileNetV3Options { DropoutRate = 0 }), "mobilenet_v3_small");
    }

    [Fact(Timeout = 600000)]
    public async Task LargeWithReducedTail_OutputLossGradientsAndSteps_MatchTorchvision()
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(() => Build<double>(MobileNetV3Variant.Large, TorchvisionClassifierReference.Size,
            TorchvisionClassifierReference.Classes, new MobileNetV3Options { DropoutRate = 0, ReducedTail = true },
            MobileNetV3WidthMultiplier.Alpha075), "mobilenet_v3_large_075_reduced");
    }

    [Theory(Timeout = 300000)]
    [InlineData(MobileNetV3Variant.Small, MobileNetV3WidthMultiplier.Alpha075, "small_075")]
    [InlineData(MobileNetV3Variant.Small, MobileNetV3WidthMultiplier.Alpha100, "small_100")]
    [InlineData(MobileNetV3Variant.Large, MobileNetV3WidthMultiplier.Alpha075, "large_075")]
    [InlineData(MobileNetV3Variant.Large, MobileNetV3WidthMultiplier.Alpha100, "large_100")]
    public async Task ParameterCount_MatchesTorchvision(MobileNetV3Variant variant, MobileNetV3WidthMultiplier width, string name)
    {
        await Task.Yield();
        Assert.Equal(TorchvisionClassifierReference.Load().GetProperty("parameter_counts").GetProperty("mobilenet_v3_" + name).GetInt64(),
            TorchvisionClassifierReference.TrainableCount(Build<float>(variant, 32, 1000, width: width)));
    }

    [Fact(Timeout = 600000)]
    public async Task Checkpoint_LoadsAllWeights_OrAllButTheFinalLayer()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsCheckpoints(
            (path, final, classes) => Build<float>(MobileNetV3Variant.Small, 32, classes, new MobileNetV3Options { WeightsFile = path, LoadClassifier = final }),
            path => Build<float>(MobileNetV3Variant.Large, 32, TorchvisionClassifierReference.Classes, new MobileNetV3Options { WeightsFile = path }));
    }

    [Fact(Timeout = 600000)]
    public Task Builder_TrainsSavesLoadsAndCopies() => TorchvisionClassifierReference.RunsThroughTheBuilder(
        Build<double>(MobileNetV3Variant.Small, 32, TorchvisionClassifierReference.Classes, new MobileNetV3Options { StemStride = 1 }),
        Build<double>(MobileNetV3Variant.Small, 32, TorchvisionClassifierReference.Classes, new MobileNetV3Options { StemStride = 1, Seed = 9 }));

    [Fact(Timeout = 120000)]
    public async Task FileOfRelease0236_PredictsAsItDidThere()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsAnOldFile(Build<double>(MobileNetV3Variant.Small, 32, 3), "mobilenet_v3");
    }

    [Fact(Timeout = 120000)]
    public async Task Options_AreCheckedAndUsed()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(MobileNetV3Variant.Small, 32, 4, new MobileNetV3Options { StemStride = 3 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(MobileNetV3Variant.Small, 32, 4, new MobileNetV3Options { DropoutRate = -0.1 }));
        var copy = new MobileNetV3Options(new MobileNetV3Options { StemStride = 1, ReducedTail = true, DropoutRate = 0.3, LabelSmoothing = 0.2 });
        Assert.Equal((1, true, 0.3, 0.2), (copy.StemStride, copy.ReducedTail, copy.DropoutRate, copy.LabelSmoothing));

        var image = new Tensor<float>(new[] { 1, 3, 32, 32 });
        foreach (int stride in new[] { 1, 2 })
        {
            var net = Build<float>(MobileNetV3Variant.Small, 32, 4, new MobileNetV3Options { StemStride = stride });
            Assert.Equal(32 / stride, net.GetLayer(0).Forward(image).Shape[2]);
        }
    }
}
