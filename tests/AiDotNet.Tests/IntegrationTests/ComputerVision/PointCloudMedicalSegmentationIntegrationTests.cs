using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Integration tests for Point Cloud (PointTransformerV3, Sonata, Concerto) and
/// Medical (MedSAM, MedSAM2, MedNeXt, NnUNet, SwinUNETR, TransUNet, UMamba,
/// UniverSeg, SegMamba, BiomedParse, MedSegDiffV2) segmentation models.
/// </summary>
public class PointCloudMedicalSegmentationIntegrationTests
{
    private static NeuralNetworkArchitecture<double> Arch(int h = 32, int w = 32, int d = 3)
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
               NetworkComplexity.Deep, 0, h, w, d, 0);

    private static Tensor<double> Rand(params int[] shape)
    {
        int total = 1; foreach (int s in shape) total *= s;
        var data = new double[total];
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < total; i++) data[i] = rng.NextDouble();
        return new Tensor<double>(shape, new Vector<double>(data));
    }

    #region PointTransformerV3

    [Fact(Timeout = 120000)]
    public async Task PointTransformerV3_Construction_Succeeds()
    {
        var model = new PointTransformerV3<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallPtv3());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task PointTransformerV3_Predict_ReturnsOutput()
    {
        var model = new PointTransformerV3<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallPtv3());
        var output = model.Predict(Rand(1, 24, 9));
        Assert.Equal(new[] { 1, 24, 20 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task PointTransformerV3_Dispose_DoesNotThrow()
    {
        var model = new PointTransformerV3<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region Sonata

    [Fact(Timeout = 120000)]
    public async Task Sonata_Construction_Succeeds()
    {
        var model = new Sonata<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallSonata());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task Sonata_Predict_ReturnsOutput()
    {
        var model = new Sonata<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallSonata());
        var output = model.Predict(Rand(1, 24, 9));
        Assert.Equal(new[] { 1, 24, 20 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task Sonata_Dispose_DoesNotThrow()
    {
        var model = new Sonata<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region Concerto

    [Fact(Timeout = 120000)]
    public async Task Concerto_Construction_Succeeds()
    {
        var model = new Concerto<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallConcerto());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task Concerto_Predict_ReturnsOutput()
    {
        var model = new Concerto<double>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallConcerto());
        var output = model.Predict(Rand(1, 24, 9));
        Assert.Equal(new[] { 1, 24, 20 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task Concerto_Dispose_DoesNotThrow()
    {
        var model = new Concerto<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MedSAM

    [Fact(Timeout = 120000)]
    public async Task MedSAM_Construction_Succeeds()
    {
        // Yield first so xUnit's timeout race starts before the synchronous construction and inference.
        await Task.Yield();
        var model = new MedSAM<double>(Arch(), options: new MedSAMOptions { ModelSize = MedSAMModelSize.ViTBase });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_Predict_ReturnsOutput()
    {
        await Task.Yield();
        var model = new MedSAM<double>(Arch(), options: new MedSAMOptions { ModelSize = MedSAMModelSize.ViTBase });
        var output = model.Predict(Rand(1, 3, 32, 32));
        // The mask logits of the whole-image box, brought back to the image's size.
        Assert.Equal(new[] { 1, 1, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_SegmentWithBox_ReturnsTheMaskInsideTheBox()
    {
        await Task.Yield();
        var model = new MedSAM<double>(Arch(), options: new MedSAMOptions { ModelSize = MedSAMModelSize.ViTBase });
        var image = Rand(3, 32, 32);
        var result = model.SegmentWithBox(image, new Tensor<double>(new[] { 4 }, new Vector<double>(new[] { 4.0, 6.0, 20.0, 28.0 })));
        Assert.Equal(new[] { 32, 32 }, result.Labels.Shape.ToArray());
        Assert.Equal(new[] { 1, 32, 32 }, result.Probabilities.Shape.ToArray());
        Assert.All(result.Probabilities.ToArray(), p => Assert.InRange(p, 0.0, 1.0));
        // A different box is a different prompt.
        var other = model.SegmentWithBox(image, new Tensor<double>(new[] { 4 }, new Vector<double>(new[] { 0.0, 0.0, 8.0, 8.0 })));
        Assert.NotEqual(result.Probabilities.ToArray(), other.Probabilities.ToArray());
        Assert.Throws<ArgumentException>(() => model.SegmentWithBox(image, new Tensor<double>(new[] { 3 })));
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_Train_DoesNotThrow()
    {
        await Task.Yield();
        var model = new MedSAM<double>(Arch(), options: new MedSAMOptions { ModelSize = MedSAMModelSize.ViTBase });
        var input = Rand(1, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_Dispose_DoesNotThrow()
    {
        await Task.Yield();
        var model = new MedSAM<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MedSAM2

    // MedSAM2 is SAM2.1-Tiny at 512 px; these smoke tests scale its capacity through the public options.
    private static MedSAM2Options SmallMedSAM2() => new MedSAM2Options
        {
            ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
            HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 32, MemoryDimension = 16,
            DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32,
            MemoryFuserDimension = 32, CorrectionPoints = 1,
        };

    [Fact(Timeout = 120000)]
    public async Task MedSAM2_Construction_Succeeds()
    {
        var model = new MedSAM2<double>(Arch(), options: SmallMedSAM2());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM2_Predict_ReturnsOutput()
    {
        var model = new MedSAM2<double>(Arch(), options: SmallMedSAM2());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 1, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM2_Dispose_DoesNotThrow()
    {
        var model = new MedSAM2<double>(Arch(), options: SmallMedSAM2());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MedNeXt

    [Fact(Timeout = 120000)]
    public async Task MedNeXt_Construction_Succeeds()
    {
        var model = new MedNeXt<double>(Arch(), options: new MedNeXtOptions { ModelSize = MedNeXtModelSize.Small });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task MedNeXt_Predict_ReturnsOutput()
    {
        // The default is the paper's 3D network, which segments volumes.
        var model = new MedNeXt<double>(Arch(), options: new MedNeXtOptions { ModelSize = MedNeXtModelSize.Small });
        var output = model.Predict(Rand(1, 3, 16, 16, 16));
        Assert.Equal(new[] { 1, 14, 16, 16, 16 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task MedNeXt_Dispose_DoesNotThrow()
    {
        var model = new MedNeXt<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region NnUNet

    [Fact(Timeout = 120000)]
    public async Task NnUNet_Construction_Succeeds()
    {
        var model = new NnUNet<double>(Arch(), options: new NnUNetOptions { ModelSize = NnUNetModelSize.UNet2D });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_Predict_ReturnsOutput()
    {
        // The default is the 3D full-resolution network, which segments volumes.
        var model = new NnUNet<double>(Arch());
        var output = model.Predict(Rand(1, 3, 32, 32, 32));
        Assert.Equal(new[] { 1, 14, 32, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet2D_Predict_ReturnsOutput()
    {
        var model = new NnUNet<double>(Arch(), options: new NnUNetOptions { ModelSize = NnUNetModelSize.UNet2D });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 14, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_Dispose_DoesNotThrow()
    {
        var model = new NnUNet<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SwinUNETR

    [Fact(Timeout = 120000)]
    public async Task SwinUNETR_Construction_Succeeds()
    {
        var model = new SwinUNETR<double>(Arch(), options: new SwinUNETROptions { ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SwinUNETR_Predict_ReturnsOutput()
    {
        var model = new SwinUNETR<double>(Arch(), options: new SwinUNETROptions { ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 14, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task SwinUNETR_Dispose_DoesNotThrow()
    {
        var model = new SwinUNETR<double>(Arch(), options: new SwinUNETROptions { ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region TransUNet

    [Fact(Timeout = 120000)]
    public async Task TransUNet_Construction_Succeeds()
    {
        var model = new TransUNet<double>(Arch(), options: new TransUNetOptions { ModelSize = TransUNetModelSize.Base, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task TransUNet_Predict_ReturnsOutput()
    {
        var model = new TransUNet<double>(Arch(), options: new TransUNetOptions { ModelSize = TransUNetModelSize.Base, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        // Nine class logits at the input's resolution (the decoder restores it).
        Assert.Equal(new[] { 1, 9, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task TransUNet_Dispose_DoesNotThrow()
    {
        var model = new TransUNet<double>(Arch(), options: new TransUNetOptions { HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region UMamba

    [Fact(Timeout = 120000)]
    public async Task UMamba_Construction_Succeeds()
    {
        var model = new UMamba<double>(Arch());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task UMamba_Predict_ReturnsOutput()
    {
        // The default is U-Mamba_Bot's 3D network, which segments volumes.
        var model = new UMamba<double>(Arch());
        var output = model.Predict(Rand(1, 3, 32, 32, 32));
        Assert.Equal(new[] { 1, 14, 32, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task UMamba_Dispose_DoesNotThrow()
    {
        var model = new UMamba<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region UniverSeg

    [Fact(Timeout = 120000)]
    public async Task UniverSeg_Construction_Succeeds()
    {
        var model = new UniverSeg<double>(Arch());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task UniverSeg_Predict_ReturnsOutput()
    {
        await Task.Yield();
        var model = new UniverSeg<double>(Arch());
        // UniverSeg is defined only for a non-empty support set (Butoi et al. 2023).
        model.SetSupportSet(Rand(2, 3, 32, 32), Rand(2, 32, 32));
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 1, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task UniverSeg_PredictWithoutSupportSet_Throws()
    {
        await Task.Yield();
        var model = new UniverSeg<double>(Arch());
        Assert.Throws<System.InvalidOperationException>(() => model.Predict(Rand(1, 3, 32, 32)));
    }

    [Fact(Timeout = 120000)]
    public async Task UniverSeg_Dispose_DoesNotThrow()
    {
        await Task.Yield();
        var model = new UniverSeg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SegMamba

    [Fact(Timeout = 120000)]
    public async Task SegMamba_Construction_Succeeds()
    {
        var model = new SegMamba<double>(Arch());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SegMamba_Predict_ReturnsOutput()
    {
        var model = new SegMamba<double>(Arch());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.Equal(new[] { 14, 3, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task SegMamba_Dispose_DoesNotThrow()
    {
        var model = new SegMamba<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region BiomedParse

    [Fact(Timeout = 120000)]
    public async Task BiomedParse_Construction_Succeeds()
    {
        var model = new BiomedParse<double>(Arch(), options: new BiomedParseOptions { ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task BiomedParse_Predict_ReturnsOutput()
    {
        await Task.Yield();
        var model = new BiomedParse<double>(Arch(), options: new BiomedParseOptions { ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        // The decoder's 1/32-resolution logits (1x1 for a 32x32 image) are resampled to the image's size by
        // SegmentationModelBase.Predict, as the reference implementation upsamples its mask logits.
        Assert.Equal(new[] { 1, 1, 32, 32 }, output.Shape.ToArray());
        var values = output.ToArray();
        Assert.All(values, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        // Resampling a single cell yields that cell's value at every pixel.
        Assert.All(values, v => Assert.Equal(values[0], v, 12));
    }

    [Fact(Timeout = 120000)]
    public async Task BiomedParse_Dispose_DoesNotThrow()
    {
        var model = new BiomedParse<double>(Arch(), options: new BiomedParseOptions { ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MedSegDiffV2

    [Fact(Timeout = 120000)]
    public async Task MedSegDiffV2_Construction_Succeeds()
    {
        var model = new MedSegDiffV2<double>(Arch(), options: new MedSegDiffV2Options { NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task MedSegDiffV2_Predict_ReturnsOutput()
    {
        var model = new MedSegDiffV2<double>(Arch(), options: new MedSegDiffV2Options { NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        // The fused foreground probability of the one-class mask at the image size.
        Assert.Equal(new[] { 1, 1, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact(Timeout = 120000)]
    public async Task MedSegDiffV2_Dispose_DoesNotThrow()
    {
        var model = new MedSegDiffV2<double>(Arch(), options: new MedSegDiffV2Options { NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion
}
