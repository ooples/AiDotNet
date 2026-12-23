using System;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Video;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

public class SegmentationHeadOptionsTests
{
    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void GradientClipRejectsNonFiniteValues(double value)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new ODISESegmentationOptions { MaxGradNorm = value }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSOptions { MaxGradNorm = value }.Validate());
    }

    [Fact]
    public void NegativeFiniteGradientClipIsValid()
    {
        new ODISESegmentationOptions { MaxGradNorm = -1 }.Validate();
        new UniVSOptions { MaxGradNorm = -1 }.Validate();
    }

    [Fact]
    public void U2SegInstanceCountPreservesSemanticOnlyChoice()
    {
        var options = new U2SegOptions();
        Assert.Equal(800, options.NumInstanceClasses);
        options.NumInstanceClasses = 0;
        var copy = new U2SegOptions(options);
        copy.Validate();
        Assert.Equal(0, copy.NumInstanceClasses);
        options.NumInstanceClasses = -1;
        Assert.Throws<ArgumentOutOfRangeException>(options.Validate);
    }
}
