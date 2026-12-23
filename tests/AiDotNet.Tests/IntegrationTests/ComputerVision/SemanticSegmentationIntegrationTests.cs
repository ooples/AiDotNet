using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Integration tests for Semantic segmentation models (excluding SegFormer which has its own tests):
/// SegNeXt, InternImage, ViTAdapter, ViTCoMer, DiffCut, DiffSeg.
/// </summary>
public class SemanticSegmentationIntegrationTests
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

    #region SegNeXt

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_Construction_Succeeds()
    {
        var model = new SegNeXt<double>(Arch(), options: new SegNeXtOptions { ModelSize = SegNeXtModelSize.Tiny });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_Predict_ReturnsOutput()
    {
        var model = new SegNeXt<double>(Arch(), options: new SegNeXtOptions { ModelSize = SegNeXtModelSize.Tiny });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_Train_DoesNotThrow()
    {
        var model = new SegNeXt<double>(Arch(), options: new SegNeXtOptions { ModelSize = SegNeXtModelSize.Tiny });
        var input = Rand(1, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_Dispose_DoesNotThrow()
    {
        var model = new SegNeXt<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region InternImage

    [Fact(Timeout = 120000)]
    public async Task InternImage_Construction_Succeeds()
    {
        var model = new InternImage<double>(Arch(), options: new InternImageOptions { ModelSize = InternImageModelSize.Tiny });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task InternImage_Predict_ReturnsOutput()
    {
        var model = new InternImage<double>(Arch(), options: new InternImageOptions { ModelSize = InternImageModelSize.Tiny });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task InternImage_Dispose_DoesNotThrow()
    {
        var model = new InternImage<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region ViTAdapter

    [Fact(Timeout = 120000)]
    public async Task ViTAdapter_Construction_Succeeds()
    {
        var model = new ViTAdapter<double>(Arch(), options: new ViTAdapterOptions { ModelSize = ViTAdapterModelSize.Base });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task ViTAdapter_Predict_ReturnsOutput()
    {
        var model = new ViTAdapter<double>(Arch(), options: new ViTAdapterOptions { ModelSize = ViTAdapterModelSize.Base });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ViTAdapter_Dispose_DoesNotThrow()
    {
        var model = new ViTAdapter<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region ViTCoMer

    [Fact(Timeout = 120000)]
    public async Task ViTCoMer_Construction_Succeeds()
    {
        var model = new ViTCoMer<double>(Arch(), options: new ViTCoMerOptions { ModelSize = ViTCoMerModelSize.Small });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task ViTCoMer_Predict_ReturnsOutput()
    {
        var model = new ViTCoMer<double>(Arch(), options: new ViTCoMerOptions { ModelSize = ViTCoMerModelSize.Small });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ViTCoMer_Dispose_DoesNotThrow()
    {
        var model = new ViTCoMer<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region DiffCut

    [Fact(Timeout = 120000)]
    public async Task DiffCut_Construction_Succeeds()
    {
        var model = new DiffCut<double>(Arch(), options: new DiffCutOptions { ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        Assert.NotNull(model);
        // Training-free in the paper: it segments a frozen diffusion model and never learns from masks.
        Assert.False(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task DiffCut_Predict_ReturnsOutput()
    {
        var model = new DiffCut<double>(Arch(), options: new DiffCutOptions { ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task DiffCut_Dispose_DoesNotThrow()
    {
        var model = new DiffCut<double>(Arch(), options: new DiffCutOptions { ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region DiffSeg

    [Fact(Timeout = 120000)]
    public async Task DiffSeg_Construction_Succeeds()
    {
        var model = new DiffSeg<double>(Arch(), options: new DiffSegOptions { ImageSize = 64, VaeBaseChannels = 32, BaseChannels = 32, ChannelMultipliers = new[] { 1, 2 }, AttentionHeadCount = 2, ContextDimension = 32, AnchorsPerSide = 4 });
        Assert.NotNull(model);
        // Training-free in the paper: it merges a frozen diffusion model's self-attention and never learns from masks.
        Assert.False(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task DiffSeg_Predict_ReturnsOutput()
    {
        var model = new DiffSeg<double>(Arch(), options: new DiffSegOptions { ImageSize = 64, VaeBaseChannels = 32, BaseChannels = 32, ChannelMultipliers = new[] { 1, 2 }, AttentionHeadCount = 2, ContextDimension = 32, AnchorsPerSide = 4 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task DiffSeg_Dispose_DoesNotThrow()
    {
        var model = new DiffSeg<double>(Arch(), options: new DiffSegOptions { ImageSize = 64, VaeBaseChannels = 32, BaseChannels = 32, ChannelMultipliers = new[] { 1, 2 }, AttentionHeadCount = 2, ContextDimension = 32, AnchorsPerSide = 4 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion
}
