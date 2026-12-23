using System;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

public sealed class SegmentationObjectiveContractTests
{
    [Fact]
    public void MatchedPoints_UseTheirOwnCoordinatesEvenForRepeatedSegments()
    {
        double[][] images = { new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new double[] { 9, 10, 11, 12 } };
        var pairs = new[] { (0, 1), (1, 0), (0, 1) };
        double[] coords = { 0, 0, 0.25, 0.75, 0.5, 0.5, 1, 1, 0.75, 0.25, 0.75, 0.75 };
        double[] expanded = { 5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8 };
        Assert.Equal(MaskPointSampling.Sample(expanded, 3, 2, 2, coords, 2, false),
            MaskPointSampling.SampleMatched(images, pairs, 2, 2, coords, 2));
    }

    [Fact]
    public void MaskDinoFamily_OptionCopiesKeepTheConfiguredGradientLimit()
    {
        var mask = new MaskDINOOptions { MaxGradNorm = 0.125 };
        var mixed = new MixedQueryTransformerOptions { MaxGradNorm = 0.25 };
        var uninext = new UNINEXTOptions { MaxGradNorm = 0.375 };
        Assert.Equal(mask.MaxGradNorm, new MaskDINOOptions(mask).MaxGradNorm);
        Assert.Equal(mixed.MaxGradNorm, new MixedQueryTransformerOptions(mixed).MaxGradNorm);
        Assert.Equal(uninext.MaxGradNorm, new UNINEXTOptions(uninext).MaxGradNorm);
    }

    [Fact]
    public void U2Seg_ExposesOnlySupportedHeadSettings()
    {
        var options = new U2SegOptions();
        Assert.Null(typeof(U2SegOptions).GetProperty("DropRate"));
        Assert.Null(typeof(U2SegOptions).GetProperty("IgnoreIndex"));
        Assert.Equal(28, options.NumClasses);
        Assert.Equal(800, options.NumInstanceClasses);
        options.Validate();
        var copy = new U2SegOptions(new U2SegOptions { NumClasses = 5, NumInstanceClasses = 0 });
        copy.Validate();
        Assert.Equal(5, copy.NumClasses);
        Assert.Equal(0, copy.NumInstanceClasses);
        Assert.Throws<ArgumentException>(() => new U2SegOptions { NumClasses = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new U2SegOptions { NumInstanceClasses = -1 }.Validate());
    }
}
