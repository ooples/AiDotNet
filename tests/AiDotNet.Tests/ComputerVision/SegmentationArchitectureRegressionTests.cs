using System;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Regression tests for the paper-architecture segmentation models (#3064): training runs the network graph, targets
/// are checked and normalized, restores keep the graph and the weights in step, and the numerical guards hold.
/// </summary>
public class SegmentationArchitectureRegressionTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int height, int width, int channels, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: height, inputWidth: width, inputDepth: channels, outputSize: classes);

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    // Class indices floor(i * 7 / 5) % classes, with one value replaced.
    private static Tensor<double> Labels(int[] shape, int classes, double? bad = null)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = Math.Floor(i * 7.0 / 5.0) % classes;
        if (bad is double v) values[count / 2] = v;
        return new Tensor<double>(values, shape);
    }

    private static void AssertFinite(Tensor<double> tensor, string what)
    {
        foreach (var v in tensor.ToArray())
            Assert.True(!double.IsNaN(v) && !double.IsInfinity(v), $"{what} holds a non-finite value.");
    }

    // ---- training runs the graph, not the layer list in order ----

    [Fact]
    public void MedNeXt_TrainRunsTheGraph()
    {
        var model = new MedNeXt<double>(Architecture(32, 32, 1, 2),
            options: new MedNeXtOptions { NumClasses = 2, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 });
        var input = Pattern(1, 1, 32, 32);
        var before = model.Predict(input).ToArray();
        model.Train(input, SegmentationTargets.OneHot(Engine, new[] { 1, 2, 32, 32 }, Labels(new[] { 1, 32, 32 }, 2)));
        Assert.NotEqual(before, model.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(UMambaVariant.Bot)]
    [InlineData(UMambaVariant.Enc)]
    public void UMamba_TrainRunsTheGraph(UMambaVariant variant)
    {
        var model = new UMamba<double>(Architecture(32, 32, 1, 2),
            options: new UMambaOptions { NumClasses = 2, Variant = variant, SpatialDimensions = 2 });
        var input = Pattern(1, 1, 32, 32);
        var before = model.Predict(input).ToArray();
        Assert.Equal(2 * 32 * 32, before.Length);
        model.Train(input, SegmentationTargets.OneHot(Engine, new[] { 1, 2, 32, 32 }, Labels(new[] { 1, 32, 32 }, 2)));
        Assert.NotEqual(before, model.Predict(input).ToArray());
    }

    [Fact]
    public void NnUNet_TrainWithAnotherLossRunsTheGraph()
    {
        var model = new NnUNet<double>(Architecture(32, 32, 1, 2), lossFunction: new MeanSquaredErrorLoss<double>(),
            options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D });
        var input = Pattern(1, 1, 32, 32);
        var target = model.Predict(input);
        model.Train(input, Engine.TensorMultiplyScalar(target, 0.5));
        AssertFinite(model.Predict(input), "nnU-Net after a step");
    }

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    // ---- U-Mamba's Mamba layer is the mixer alone ----

    [Fact]
    public void UMamba_MambaBlocksApplyNoResidual()
    {
        var model = new UMamba<double>(Architecture(32, 32, 1, 2),
            options: new UMambaOptions { NumClasses = 2, Variant = UMambaVariant.Enc, SpatialDimensions = 2 });
        model.Predict(Pattern(1, 1, 32, 32));
        var blocks = model.Layers.OfType<MambaBlock<double>>().ToList();
        Assert.NotEmpty(blocks);
        Assert.All(blocks, b => Assert.False(((ISelfResidualLayer)b).AppliesOwnResidual));
    }

    [Fact]
    public void UMambaOptions_RejectAnUndefinedVariant()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new UMambaOptions { Variant = (UMambaVariant)42 }.Validate());
        new UMambaOptions { Variant = UMambaVariant.Enc }.Validate();
    }

    [Fact]
    public void NnUNetPlan_NeedsOneDownsampling()
    {
        Assert.Throws<ArgumentException>(() => PlainConvUNet<double>.Plan(2, new[] { 33, 33 }));
        var (features, _, _, _) = PlainConvUNet<double>.Plan(2, new[] { 8, 8 });
        Assert.Equal(2, features.Length);
    }

    [Fact]
    public void PlainConvUNetWrite_BumpsTheTensorVersion()
    {
        var tensor = new Tensor<double>(new[] { 2, 2 });
        int version = tensor.Version;
        UNetLayerFactory<double>.Write(new[] { 1.0, 2.0, 3.0, 4.0 }, tensor);
        Assert.True(tensor.Version > version, "Write did not bump the version.");
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, tensor.ToArray());
    }

    // ---- target checks ----

    [Fact]
    public void NnUNet_RejectsLabelsThatNameNoClass()
    {
        foreach (double bad in new[] { 3.0, -1.0, 0.5, double.NaN })
        {
            var model = new NnUNet<double>(Architecture(32, 32, 1, 3),
                options: new NnUNetOptions { NumClasses = 3, ModelSize = NnUNetModelSize.UNet2D });
            Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, bad)));
        }
    }

    [Fact]
    public void TransUNet_RejectsLabelsThatNameNoClass()
    {
        var model = new TransUNet<double>(Architecture(32, 32, 1, 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = 1, AttentionHeads = 4, MlpSize = 64 });
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 3.0)));
        model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3));
    }

    [Fact]
    public void SwinUNETR_NormalizesSingleImageTargets_AndRejectsLabelsThatNameNoClass()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 3),
            options: new SwinUNETROptions { NumClasses = 3, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        // A batched image with an unbatched mask, and an unbatched image with a batched one-hot mask.
        model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 32, 32 }, 3));
        var oneHot = SegmentationTargets.OneHot(Engine, new[] { 1, 3, 32, 32 }, Labels(new[] { 1, 32, 32 }, 3));
        model.Train(Pattern(1, 32, 32), oneHot);
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 3.0)));
    }

    [Fact]
    public void ViMUNet_TrainsOnClassIndexMasks_AndItsProbabilitiesAreTheSigmoidOutput()
    {
        var model = new ViMUNet<double>(Architecture(32, 32, 3, 2), options: new ViMUNetOptions { NumClasses = 2 });
        var image = Pattern(3, 32, 32);
        Assert.Equal(model.Predict(image).ToArray(), model.GetProbabilityMap(image).ToArray());
        model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 2));
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 2, 2.0)));
    }

    // ---- SwinUNETR's construction-time settings ----

    [Fact]
    public void SwinUNETR_KeepsItsSpatialDimensions_AndReportsSliceSupport()
    {
        var options = new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 };
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2), options: options);
        options.SpatialDimensions = 3;
        Assert.True(model.Supports2D);
        Assert.Equal(new[] { 2, 32, 32 }, model.Predict(Pattern(1, 32, 32)).Shape.ToArray());
        var volumeModel = new SwinUNETR<double>(Architecture(32, 32, 1, 2), options: options);
        Assert.False(volumeModel.Supports2D);
    }

    [Fact]
    public void SwinUNETR_ParametersAreAllThereBeforeTheFirstForward()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        long before = model.GetParameters().Length;
        model.Predict(Pattern(1, 1, 32, 32));
        Assert.Equal(model.GetParameters().Length, before);
        Assert.True(model.Layers.OfType<DenseLayer<double>>().All(d => d.GetWeights().Length > 0));
    }

    [Fact]
    public void SwinUNETR_KeepsOnlyTheCurrentSizesMasks()
    {
        var model = new SwinUNETR<double>(Architecture(64, 64, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        model.Predict(Pattern(1, 1, 64, 64));
        int alone = model.Network.CachedMaskCount;
        model.Predict(Pattern(1, 1, 32, 32));
        model.Predict(Pattern(1, 1, 64, 64));
        Assert.Equal(alone, model.Network.CachedMaskCount);
    }

    [Fact]
    public void SwinUNETR_SegmentVolumeTakesOneVolume()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 3 });
        var result = model.SegmentVolume(Pattern(1, 1, 32, 32, 32));
        Assert.Equal(new[] { 32, 32, 32 }, result.Labels.Shape.ToArray());
        Assert.Equal(new[] { 2, 32, 32, 32 }, result.Probabilities.Shape.ToArray());
        Assert.Throws<ArgumentException>(() => model.SegmentVolume(Pattern(2, 1, 32, 32, 32)));
    }

    // ---- restores ----

    [Fact]
    public void TransUNet_RestoreRunsTheRestoredWeights_AndRejectsAnotherDepth()
    {
        TransUNet<double> Build(int depth, int seed) => new(Architecture(32, 32, 1, 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = depth, AttentionHeads = 4, MlpSize = 64, Seed = seed });
        var input = Pattern(1, 1, 32, 32);
        var source = Build(2, 1);
        var expected = source.Predict(input).ToArray();
        var saved = source.Serialize();

        var target = Build(2, 2);
        Assert.NotEqual(expected, target.Predict(input).ToArray());
        target.Deserialize(saved);
        Assert.Equal(expected, target.Predict(input).ToArray());

        Assert.Throws<InvalidDataException>(() => Build(1, 3).Deserialize(saved));
    }

    // ---- numerical guards ----

    [Fact]
    public void UniverSegDice_IsFiniteForAnEmptySuppressedChannel()
    {
        var logits = new Tensor<float>(Enumerable.Repeat(-100f, 2 * 8 * 8).ToArray(), new[] { 1, 2, 8, 8 });
        var target = new Tensor<float>(new[] { 1, 2, 8, 8 });
        for (int i = 0; i < 64; i++) target[i] = 1f;
        float loss = new UniverSegSoftDiceLoss<float>().ComputeTapeLoss(logits, target).ToArray()[0];
        Assert.False(float.IsNaN(loss) || float.IsInfinity(loss), $"The loss is {loss}.");
        // Channel 0 misses its whole foreground (Dice ~0); channel 1 is empty and suppressed (Dice 0 under the floor).
        Assert.InRange(loss, 0.99f, 1.0f);
    }

    [Fact]
    public void SpatialConvolution_InitializesLikePyTorch()
    {
        var layer = new SpatialConvolutionLayer<double>(2, 2, 4, 3);
        double bound = 1.0 / Math.Sqrt(2 * 3 * 3);
        var parameters = layer.GetTrainableParameters().ToList();
        var weights = parameters[0].ToArray();
        var biases = parameters[1].ToArray();
        Assert.Equal(4 * 2 * 9, weights.Length);
        Assert.Equal(4, biases.Length);
        Assert.All(weights.Concat(biases), v => Assert.InRange(v, -bound, bound));
        Assert.Contains(biases, v => v != 0);
        // Uniform on [-b, b]: the mean square is b^2 / 3, far from a Xavier normal's 2 / (fan_in + fan_out).
        double meanSquare = weights.Average(v => v * v);
        Assert.InRange(meanSquare, bound * bound / 6, bound * bound / 2);
    }
}
