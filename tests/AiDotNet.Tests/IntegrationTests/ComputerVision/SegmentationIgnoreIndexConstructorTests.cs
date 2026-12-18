using System;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Models whose losses do not read class labels cannot leave an ignored label out, so their constructors reject a
/// non-null <c>IgnoreIndex</c> instead of silently scoring the pixels the caller meant to omit.
/// </summary>
public class SegmentationIgnoreIndexConstructorTests
{
    private static NeuralNetworkArchitecture<float> Arch()
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    [Fact]
    public void SegNeXt_RejectsAnIgnoredLabel()
        => Assert.Throws<ArgumentException>(() =>
            new SegNeXt<float>(Arch(), options: new SegNeXtOptions { NumClasses = 2, IgnoreIndex = 1 }));

    [Fact]
    public void SegFormer_RejectsAnIgnoredLabel()
        => Assert.Throws<ArgumentException>(() =>
            new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 2, IgnoreIndex = 255 }));

    [Fact]
    public void InternImage_RejectsAnIgnoredLabel()
        => Assert.Throws<ArgumentException>(() =>
            new InternImage<float>(Arch(), options: new InternImageOptions { NumClasses = 2, IgnoreIndex = 255 }));

    [Fact]
    public void DiffCut_RejectsAnIgnoredLabel()
        => Assert.Throws<ArgumentException>(() =>
            new DiffCut<float>(Arch(), options: new DiffCutOptions { NumClasses = 2, IgnoreIndex = 255 }));

    [Fact]
    public void UniVS_RejectsAnIgnoredLabel()
        => Assert.Throws<ArgumentException>(() =>
            new UniVS<float>(Arch(), options: new UniVSOptions { NumClasses = 2, IgnoreIndex = 255 }));

}
