using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>MobileNetV2 (Sandler et al. 2018) against torchvision.</summary>
public class MobileNetV2PaperTests
{
    private static MobileNetV2Network<T> Build<T>(MobileNetV2WidthMultiplier width, int size, int classes, MobileNetV2Options? options = null) =>
        new(TorchvisionClassifierReference.Architecture<T>(size, classes), new MobileNetV2Configuration(width, classes, size, size), options: options);

    [Fact(Timeout = 600000)]
    public async Task OutputLossGradientsAndSteps_MatchTorchvision()
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(() => Build<double>(MobileNetV2WidthMultiplier.Alpha035, TorchvisionClassifierReference.Size,
            TorchvisionClassifierReference.Classes, new MobileNetV2Options { DropoutRate = 0 }), "mobilenet_v2_035");
    }

    [Theory(Timeout = 300000)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha035, "035")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha050, "050")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha075, "075")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha100, "100")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha125, "125")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha130, "130")]
    [InlineData(MobileNetV2WidthMultiplier.Alpha140, "140")]
    public async Task ParameterCount_MatchesTorchvision(MobileNetV2WidthMultiplier width, string name)
    {
        await Task.Yield();
        Assert.Equal(TorchvisionClassifierReference.Load().GetProperty("parameter_counts").GetProperty("mobilenet_v2_" + name).GetInt64(),
            TorchvisionClassifierReference.TrainableCount(Build<float>(width, 32, 1000)));
    }

    [Fact(Timeout = 600000)]
    public async Task Checkpoint_LoadsAllWeights_OrAllButTheFinalLayer()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsCheckpoints(
            (path, final, classes) => Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, classes, new MobileNetV2Options { WeightsFile = path, LoadClassifier = final }),
            path => Build<float>(MobileNetV2WidthMultiplier.Alpha100, 32, TorchvisionClassifierReference.Classes, new MobileNetV2Options { WeightsFile = path }));
    }

    [Fact(Timeout = 600000)]
    public Task Builder_TrainsSavesLoadsAndCopies() => TorchvisionClassifierReference.RunsThroughTheBuilder(
        Build<double>(MobileNetV2WidthMultiplier.Alpha035, 32, TorchvisionClassifierReference.Classes),
        Build<double>(MobileNetV2WidthMultiplier.Alpha035, 32, TorchvisionClassifierReference.Classes, new MobileNetV2Options { Seed = 9 }));

    [Fact(Timeout = 120000)]
    public async Task FileOfRelease0236_PredictsAsItDidThere()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsAnOldFile(Build<double>(MobileNetV2WidthMultiplier.Alpha100, 32, 3), "mobilenet_v2");
    }

    [Fact(Timeout = 120000)]
    public async Task Options_AreCheckedAndUsed()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, new MobileNetV2Options { DropoutRate = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, new MobileNetV2Options { LabelSmoothing = -0.1 }));
        Assert.Throws<ArgumentException>(() => Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, new MobileNetV2Options { WeightsFile = " " }));

        // The network keeps its own copy of the settings.
        var options = new MobileNetV2Options { Seed = 3 };
        var first = Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, options);
        options.Seed = 4;
        var second = Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, options);
        Assert.NotEqual(first.GetParameters().ToArray(), second.GetParameters().ToArray());
        var again = Build<float>(MobileNetV2WidthMultiplier.Alpha035, 32, 4, new MobileNetV2Options { Seed = 3 });
        Assert.Equal(first.GetParameters().ToArray(), again.GetParameters().ToArray());
        Assert.Equal(0.3, new MobileNetV2Options(new MobileNetV2Options { DropoutRate = 0.3 }).DropoutRate);
    }
}
