using System;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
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
        Assert.Equal(mask.MaxGradNorm, new MaskDINOOptions(mask).MaxGradNorm);
        Assert.Equal(mixed.MaxGradNorm, new MixedQueryTransformerOptions(mixed).MaxGradNorm);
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

    [Fact]
    public void SamModels_RejectSplittingThePromptObjectiveAcrossMicroBatches()
    {
        static NeuralNetworkArchitecture<float> Architecture() => new(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
        var images = new Tensor<float>(new[] { 2, 3, 32, 32 });
        var masks = new Tensor<float>(new[] { 2, 1, 32, 32 });
        using var hq = new SAMHQ<float>(Architecture(), options: new SAMHQOptions
        {
            EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 }
        });
        using var rep = new RepViTSAM<float>(Architecture(), options: new RepViTSAMOptions
        {
            StageWidths = new[] { 16, 32, 64, 128 }, StageDepths = new[] { 1, 2, 2, 2 }
        });
        Assert.Throws<NotSupportedException>(() => hq.TrainWithGradientAccumulation(images, masks, 1));
        Assert.Throws<NotSupportedException>(() => rep.TrainWithGradientAccumulation(images, masks, 1));
    }
}
